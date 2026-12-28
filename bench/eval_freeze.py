"""The frozen candidate pipeline for the held-out evaluation: what exactly it is, and a check that nothing has drifted.

    python -m bench.eval_freeze write   # (re)write config/eval_candidate_1.json from the tree: only when a NEW candidate is being declared
    python -m bench.eval_freeze check   # exit 1 and list what differs from the frozen manifest
    python -m bench.eval_freeze check --candidate 2      # the Qwen3.5 candidate (config/eval_candidate_2_qwen35.json) against the tree
    python -m bench.eval_freeze snapshot                 # candidate 1 against ITS OWN committed snapshot (a temporary checkout of SNAPSHOT_1); the tree may have moved on

The manifest lists the sha256 of every file the lecture pipeline and its service are made of, every numeric default that shapes an answer (packing budgets, retrieval floors, clip rules, reader limits,
sampling), the model identities, and the environment knobs with their defaults.  Prompts live in the hashed files (reader.py, visual_first.py, avsync.py).  The corpus, the reviewed exclusions and the
approved audio-video windows belong to each evaluation corpus and are hashed by that evaluation, not here.  It makes no request and loads no model.
"""

from __future__ import annotations

import dataclasses
import hashlib
import importlib.metadata
import inspect
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "config" / "eval_candidate_1.json"
NAME = "omni-eval-candidate-1"
SNAPSHOT_1 = "6fd802a"                          # the commit the M6 evaluation ran at: candidate 1 verifies there, whatever the tree has become since
MANIFEST_2 = ROOT / "config" / "eval_candidate_2_qwen35.json"
NAME_2 = "omni-eval-candidate-2-qwen35"
SNAPSHOT_2 = "omni-candidate-2-qwen35"            # tag of the commit that declared candidate 2
MANIFEST_3 = ROOT / "config" / "eval_candidate_3_m9.json"
NAME_3 = "omni-eval-candidate-3-m9"
SNAPSHOT_3 = "omni-candidate-3-m9"
MANIFEST_4 = ROOT / "config" / "eval_candidate_4_m10.json"
NAME_4 = "omni-eval-candidate-4-m10"

FILE_GLOBS = ["src/lectures/*.py", "src/gateway/*.py", "api/routes/lecture.py", "api/main.py", "api/outbound_guard.py", "bench/lecturebench/staging.py", "bench/e1_embed.py", "config/model_services.yaml"]

FILE_GLOBS_2 = FILE_GLOBS + ["src/omni/*.py", "api/routes/omni.py"]

# every environment variable the lecture path reads, with the default it has when unset ("required" / "off" are stated, not guessed)
ENVIRONMENT = {
    "MMR_LECTURE_ENABLED": "0 (the route is not mounted)", "MMR_LECTURE_ROOT": "required", "MMR_LECTURE_IDS": "every individually cleared lecture", "MMR_LECTURE_E1": "<root>/_e1",
    "MMR_LECTURE_AV": "1", "MMR_LECTURE_AV_ENDPOINT": "first of MMR_MINICPMO_BASE_URL", "MMR_LECTURE_TMP": "system temp dir", "MMR_LECTURE_WARM_AUDIO": "background",
    "MMR_LECTURE_AUDIT_DIR": "<root>/_audit (mode 0700; 'off' disables)", "MMR_LECTURE_TEXT_ONLY": "0 (1: the text-only evaluation arm)", "EMBEDDING_SERVICE_URL": "http://127.0.0.1:8001", "GENERATION_SERVICE_URL": "http://127.0.0.1:8003",
    "MMR_MINICPMO_BASE_URL": "none", "MMR_MEDIA_ROOTS": "none", "MAX_ACTIVE_REQUESTS": "8", "MAX_QUEUED_REQUESTS": "16", "REQUEST_DEADLINE_SECONDS": "60",
}


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _files(globs: List[str] = FILE_GLOBS) -> Dict[str, str]:
    out = {}
    for g in globs:
        for p in sorted(ROOT.glob(g)):
            if p.is_file():
                out[str(p.relative_to(ROOT))] = _sha(p)
    return out


def _defaults(fn: Any, names: List[str]) -> Dict[str, Any]:
    sig = inspect.signature(fn)
    return {n: sig.parameters[n].default for n in names}


def _versions() -> Dict[str, str]:
    out = {"python": sys.version.split()[0]}
    for pkg in ("numpy", "qdrant-client", "opencv-python-headless", "opencv-python", "fastapi", "pydantic", "requests"):
        try:
            out[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            pass
    return out


def _models() -> Dict[str, Any]:
    text = (ROOT / "config/model_services.yaml").read_text()
    got, cur = {}, None
    for line in text.splitlines():                                     # model_id / model_revision per service, without a YAML dependency
        m = re.match(r"^  (\w+):\s*$", line)
        if m:
            cur = m.group(1)
        m = re.match(r'^    (model_id|model_revision):\s*"([^"]+)"', line)
        if m and cur:
            got.setdefault(cur, {})[m.group(1)] = m.group(2)
    return got


def build() -> Dict[str, Any]:
    sys.path.insert(0, str(ROOT))
    from src.gateway.vllm_provider import VLLMProvider
    from src.lectures import av_select, avsync, mvp, reader, retriever
    from src.lectures import http_service as hs
    from src.lectures.moments import AssembleConfig
    from src.lectures.packer import PackConfig

    consts = {"mvp": {k: getattr(mvp, k) for k in ("MIN_CLIP_S", "AV_LEAD_S", "AV_MAX_CLIP_S", "EXCLUSION_MARGIN_S")},
              "av_select": {"MIN_MOMENT_OVERLAP_S": av_select.MIN_MOMENT_OVERLAP_S, "ANCHOR_TOLERANCE_S": av_select.ANCHOR_TOLERANCE_S},
              "avsync": {k: getattr(avsync, k) for k in ("CONTEXT", "FRAME_TOKENS", "AUDIO_TOKENS_PER_S", "STEP_TOKEN_OVERHEAD", "SCAFFOLD_TOKENS", "ANSWER_TOKENS", "SR", "FRAME_MAX_SIDE")},
              "reader": {"READER_MAX_TOKENS": reader.READER_MAX_TOKENS, "SUPPORT_MIN": reader.SUPPORT_MIN},
              "http_service": {"USER_IMAGE_MAX_SIDE": hs.USER_IMAGE_MAX_SIDE, "QUERY_INSTRUCTION": hs.QUERY_INSTRUCTION, "outcomes": list(hs.OUTCOMES)}}
    settings = {f.name: (None if f.default is dataclasses.MISSING else f.default) for f in dataclasses.fields(hs.LectureSettings) if f.name in ("floor", "verifier", "av_timeout_s")}
    return {
        "name": NAME,
        "purpose": "candidate pipeline for the held-out multimodal grounding evaluation; supersedes 740bf43 (kept as the historical integration baseline). Declared AFTER the M3 evidence-consistency correction.",
        "policy": "provisional (unvalidated) modality-aware reader policy; clip must contain its verified event; citations only name evidence the model was shown",
        "files_sha256": _files(),
        "defaults": {
            "pack_config": dataclasses.asdict(PackConfig()),
            "assemble_config": dataclasses.asdict(AssembleConfig()),
            "retriever": _defaults(retriever.MomentRetriever.__init__, ["floor", "depth", "frame_top", "link_s", "link_frames", "text_anchored", "standalone_notes", "standalone_top", "max_standalone"]),
            "retriever_profile": retriever.REAL_OMNI,
            "lecture_settings": settings,
            "service_provider": {**_defaults(VLLMProvider.__init__, ["embedding_model", "generation_model", "timeout_sec"]), "max_retries": 0, "resend_on_500": False, "temperature": 0.0,
                                 "note": "the lecture service builds its provider with max_retries=0, resend_on_500=False; every logical call is one HTTP request"},
            "constants": consts,
        },
        "models": _models(),
        "environment": ENVIRONMENT,
        "versions": _versions(),
    }


def build_2() -> Dict[str, Any]:
    """Candidate 2: candidate 1's pipeline plus the Omni sources, on the Qwen3.5 service, with the experimental options' defaults recorded (all off)."""
    import dataclasses as dc

    from src.omni import grounding, multichannel
    from src.omni.av_channel import AVChannel
    from src.omni.qwen_reader import deployment_from_config

    b = build()
    b["name"], b["derived_from"] = NAME_2, NAME
    b["files_sha256"] = _files(FILE_GLOBS_2)
    mc = dc.asdict(multichannel.MultiConfig())
    b["omni"] = {"multi_config": {k: mc[k] for k in sorted(mc) if not isinstance(mc[k], (list, dict))},
                 "experimental_options_defaults": {"derived_figure_guard (ground_answer derived=)": inspect.signature(grounding.ground_answer).parameters["derived"].default,
                                                   "degenerate_space_range (AVChannel)": inspect.signature(AVChannel.__init__).parameters["degenerate_space_range"].default,
                                                   "support_gate": mc.get("support_gate")},
                 "deployment": deployment_from_config()}
    return b


def snapshot_check(cand: str = "1") -> int:
    """A candidate against the commit it was frozen for: a throw-away checkout, the checkout's OWN freeze tool and manifest, nothing of the current tree."""
    import subprocess
    import tempfile

    ref = {"1": SNAPSHOT_1, "2": SNAPSHOT_2, "3": SNAPSHOT_3}[cand]
    with tempfile.TemporaryDirectory() as t:
        wt = Path(t) / "wt"
        subprocess.run(["git", "worktree", "add", "-q", "--detach", str(wt), ref], cwd=ROOT, check=True)
        try:
            r = subprocess.run([sys.executable, "-m", "bench.eval_freeze", "check"] + (["--candidate", cand] if cand != "1" else []), cwd=wt, env={**__import__("os").environ, "PYTHONPATH": str(wt)}, capture_output=True, text=True)
            print(f"snapshot {ref}: {r.stdout.strip() or r.stderr.strip()[-300:]}")
            return r.returncode
        finally:
            subprocess.run(["git", "worktree", "remove", "--force", str(wt)], cwd=ROOT)


def build_3() -> Dict[str, Any]:
    """Candidate 3 (M9): candidate 2's files and defaults plus the M9 profile - the options below are what the validation runs; everything not listed keeps candidate 2's value."""
    b = build_2()
    b["name"], b["derived_from"] = NAME_3, NAME_2
    b["files_sha256"] = {**b["files_sha256"], **_files(["research/experiments/omni_m9_v1.py", "research/experiments/omni_m9_validation.py"])}          # the validation harness and the sealed-selection code are part of the frozen pipeline
    from src.omni.m9_profile import profile

    b["omni"]["m9_profile"] = profile()
    return b


def build_4() -> Dict[str, Any]:
    """Candidate 4 (M10): candidate 3 plus the document-only reader wording, the separate arithmetic/operand layers, grader 3 and the pure-acoustic caption-retrieval harness.  Defaults of every experimental option are unchanged."""
    b = build_3()
    b["name"], b["derived_from"] = NAME_4, NAME_3
    b["files_sha256"] = {**b["files_sha256"], **_files(["research/experiments/omni_m10_caption_run.py", "research/experiments/omni_m9_caption_retrieval.py", "research/experiments/omni_m9_grade.py", "research/experiments/omni_m9_v2a.py"])}
    b["omni"]["m10_changes"] = ["document-only requests use document wording in the final-reader rules (media 'document'); lecture and recording wordings unchanged",
                                "claims carry support_layers.arithmetic_consistency and operand_selection separately for derived figures",
                                "grader 3: a bare 'one' counts only where it clearly answers a how-many question"]
    return b


def drift(frozen: Dict[str, Any], now: Dict[str, Any]) -> List[str]:
    diffs = []
    for k in ("files_sha256", "defaults", "models", "environment", "omni"):
        a, b = frozen.get(k), now.get(k)
        if a == b:
            continue
        if isinstance(a, dict) and isinstance(b, dict):
            for name in sorted(set(a) | set(b)):
                if a.get(name) != b.get(name):
                    diffs.append(f"{k}.{name}")
        else:
            diffs.append(k)
    return diffs


def main(argv: List[str] | None = None) -> int:
    args = list(argv if argv is not None else sys.argv[1:]) or ["check"]
    cmd = args[0]
    cand = args[args.index("--candidate") + 1] if "--candidate" in args else "1"
    if cmd == "snapshot":
        return snapshot_check(cand)
    now = {"1": build, "2": build_2, "3": build_3, "4": build_4}[cand]()
    path, name = {"1": (MANIFEST, NAME), "2": (MANIFEST_2, NAME_2), "3": (MANIFEST_3, NAME_3), "4": (MANIFEST_4, NAME_4)}[cand]
    if cmd == "write":
        keep = json.loads(path.read_text()) if path.exists() and cand != "1" else {}
        now = {**{k: v for k, v in keep.items() if k in ("declaration",)}, **now}
        path.write_text(json.dumps(now, indent=1, sort_keys=True, default=str) + "\n")
        print(f"wrote {path.relative_to(ROOT)}: {len(now['files_sha256'])} files")
        return 0
    frozen = json.loads(path.read_text())
    d = drift(frozen, json.loads(json.dumps(now, sort_keys=True, default=str)))
    if d:
        print(f"DRIFT from the frozen candidate {name}:", ", ".join(d))
        return 1
    print(f"{name}: no drift ({len(now['files_sha256'])} files)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
