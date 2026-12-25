from __future__ import annotations

import logging
import os
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoProcessor
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import (
    Qwen3VLModel,
    Qwen3VLPreTrainedModel,
)
from qwen_vl_utils.vision_process import process_vision_info

logger = logging.getLogger(__name__)

DEFAULT_MODEL_ID = "Qwen/Qwen3-VL-Embedding-2B"
DEFAULT_MODEL_REVISION = "9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda"
DEFAULT_INSTRUCTION = "Represent the user's input."
EMBEDDING_DIM = 2048


class Qwen3VLForEmbedding(Qwen3VLPreTrainedModel):
    config_class = Qwen3VLConfig

    def __init__(self, config: Qwen3VLConfig):
        super().__init__(config)
        self.model = Qwen3VLModel(config)
        self.post_init()

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        pixel_values: Optional[torch.FloatTensor] = None,
        pixel_values_videos: Optional[torch.FloatTensor] = None,
        image_grid_thw: Optional[torch.LongTensor] = None,
        video_grid_thw: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> Dict[str, torch.Tensor]:
        outputs = self.model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            attention_mask=attention_mask,
            **kwargs,
        )
        return {
            "last_hidden_state": outputs.last_hidden_state,
            "attention_mask": attention_mask,
        }


@dataclass(frozen=True)
class QwenEmbedderMetadata:
    model_id: str
    model_revision: str
    embedding_dim: int
    dtype: str
    license: str
    device: str
    local_files_only: bool


class Qwen3VLMultimodalEmbedder:
    def __init__(
        self,
        model_name_or_path: str = DEFAULT_MODEL_ID,
        device: Optional[str] = None,
        dtype: Optional[torch.dtype] = None,
        local_files_only: bool = False,
        default_instruction: str = DEFAULT_INSTRUCTION,
    ):
        self.model_name_or_path = model_name_or_path
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = dtype or (torch.bfloat16 if self.device.startswith("cuda") else torch.float32)
        self.local_files_only = local_files_only
        self.default_instruction = default_instruction

        logger.info("Loading Qwen3-VL processor from %s", model_name_or_path)
        self.processor = AutoProcessor.from_pretrained(
            model_name_or_path,
            local_files_only=local_files_only,
            padding_side="right",
        )

        logger.info("Loading Qwen3-VL embedding model on device %s", self.device)
        self.model = Qwen3VLForEmbedding.from_pretrained(
            model_name_or_path,
            local_files_only=local_files_only,
            torch_dtype=self.dtype,
        )
        self.model.eval()
        self.model.to(self.device)

    @property
    def metadata(self) -> QwenEmbedderMetadata:
        return QwenEmbedderMetadata(
            model_id=self.model_name_or_path,
            model_revision=DEFAULT_MODEL_REVISION,
            embedding_dim=EMBEDDING_DIM,
            dtype=str(self.dtype),
            license="Apache-2.0",
            device=self.device,
            local_files_only=self.local_files_only,
        )

    def get_metadata(self) -> Dict[str, Any]:
        return dict(self.metadata.__dict__)

    def _format_input(
        self,
        text: Optional[str] = None,
        image: Optional[Union[str, Image.Image]] = None,
        video: Optional[Union[str, List[Union[str, Image.Image]]]] = None,
        instruction: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        instr = (instruction or self.default_instruction).strip()
        if instr and not unicodedata.category(instr[-1]).startswith("P"):
            instr = instr + "."

        content: List[Dict[str, Any]] = []
        if not text and not image and not video:
            content.append({"type": "text", "text": "NULL"})
        else:
            if video:
                if isinstance(video, list):
                    video_items = [
                        ("file://" + str(Path(v).resolve()) if isinstance(v, (str, Path)) else v)
                        for v in video
                    ]
                    content.append({"type": "video", "video": video_items})
                elif isinstance(video, (str, Path)):
                    v_str = str(video)
                    if not v_str.startswith(("http://", "https://")):
                        v_str = "file://" + str(Path(v_str).resolve())
                    content.append({"type": "video", "video": v_str})
            if image:
                if isinstance(image, Image.Image):
                    content.append({"type": "image", "image": image})
                elif isinstance(image, (str, Path)):
                    img_str = str(image)
                    if not img_str.startswith(("http://", "https://")):
                        img_str = "file://" + str(Path(img_str).resolve())
                    content.append({"type": "image", "image": img_str})
            if text and text.strip():
                content.append({"type": "text", "text": text.strip()})

        return [
            {"role": "system", "content": [{"type": "text", "text": instr}]},
            {"role": "user", "content": content},
        ]

    @staticmethod
    def _pool_last_token(hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        # In causal LM with right-padding, last active token is at attention_mask sum - 1
        flipped = attention_mask.flip(dims=[1])
        last_positions = flipped.argmax(dim=1)
        col = attention_mask.shape[1] - last_positions - 1
        row = torch.arange(hidden_state.shape[0], device=hidden_state.device)
        return hidden_state[row, col]

    def encode_inputs(
        self,
        inputs: List[Dict[str, Any]],
        batch_size: int = 4,
        normalize: bool = True,
    ) -> np.ndarray:
        """Batch encode multimodal inputs into 2048-dim normalized vectors."""
        if not inputs:
            return np.empty((0, EMBEDDING_DIM), dtype=np.float32)

        all_embeddings: List[np.ndarray] = []
        current_bs = max(1, batch_size)

        idx = 0
        while idx < len(inputs):
            batch_slice = inputs[idx : idx + current_bs]
            try:
                conversations = [
                    self._format_input(
                        text=item.get("text"),
                        image=item.get("image"),
                        video=item.get("video"),
                        instruction=item.get("instruction"),
                    )
                    for item in batch_slice
                ]

                # Process vision info via official qwen_vl_utils
                images, video_inputs, video_kwargs = process_vision_info(
                    conversations,
                    image_patch_size=16,
                    return_video_metadata=True,
                    return_video_kwargs=True,
                )
                text_prompts = self.processor.apply_chat_template(
                    conversations, add_generation_prompt=True, tokenize=False
                )

                if video_inputs:
                    v_raw, m_raw = zip(*video_inputs)
                    videos = list(v_raw)
                    video_meta = [list(m) if isinstance(m, (list, tuple)) else m for m in m_raw]
                else:
                    videos = None
                    video_meta = None

                batch_tensors = self.processor(
                    text=text_prompts,
                    images=images,
                    videos=videos,
                    video_metadata=video_meta,
                    truncation=True,
                    padding=True,
                    return_tensors="pt",
                    **video_kwargs,
                )

                batch_tensors = {k: v.to(self.device) for k, v in batch_tensors.items()}

                with torch.inference_mode():
                    outputs = self.model(**batch_tensors)
                    pooled = self._pool_last_token(
                        outputs["last_hidden_state"], batch_tensors["attention_mask"]
                    )
                    if normalize:
                        pooled = F.normalize(pooled, p=2, dim=-1)
                    embs = pooled.detach().cpu().to(torch.float32).numpy()

                all_embeddings.append(embs)
                idx += len(batch_slice)
            except torch.cuda.OutOfMemoryError:
                if current_bs > 1:
                    logger.warning("CUDA OOM detected! Halving batch size from %d to %d", current_bs, current_bs // 2)
                    torch.cuda.empty_cache()
                    current_bs = max(1, current_bs // 2)
                else:
                    raise

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return np.concatenate(all_embeddings, axis=0)

    def encode_text(self, text: str, instruction: Optional[str] = None) -> np.ndarray:
        arr = self.encode_inputs([{"text": text, "instruction": instruction}], batch_size=1)
        return arr[0]

    def encode_image(self, image: Union[str, Image.Image, Path]) -> np.ndarray:
        arr = self.encode_inputs([{"image": image}], batch_size=1)
        return arr[0]

    def encode_video_segment(
        self,
        frames: List[Union[str, Image.Image, Path]],
        text_context: Optional[str] = None,
    ) -> np.ndarray:
        payload = {"video": frames}
        if text_context:
            payload["text"] = text_context
        arr = self.encode_inputs([payload], batch_size=1)
        return arr[0]
