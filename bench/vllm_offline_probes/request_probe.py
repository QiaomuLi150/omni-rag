"""Offline probe, run with the serving venv (vLLM 0.28): does the chat endpoint declare cache_salt, and what happens to a misspelled field?  No server, no request."""
import json, os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
body = {"model": "m", "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}, {"type": "text", "text": "hi"}]}], "max_tokens": 8, "temperature": 0.0}
ok = ChatCompletionRequest.model_validate({**body, "cache_salt": "S1"})
typo = ChatCompletionRequest.model_validate({**body, "cache_salts": "S1"})
empty = None
try:
    ChatCompletionRequest.model_validate({**body, "cache_salt": ""}); empty = "accepted"
except Exception as e:
    empty = "rejected: " + str(e).splitlines()[0][:60]
print(json.dumps({"declared_field_parsed": ok.cache_salt == "S1", "misspelled_field_silently_ignored": typo.cache_salt is None, "extra_kept_as_unknown": "cache_salts" in (typo.model_extra or {}), "empty_salt": empty}))
