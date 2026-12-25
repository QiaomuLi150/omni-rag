"""Offline probe, run with the serving venv (vLLM 0.28): does cache_salt change every KV block hash?  No server, no GPU, no request."""
import json, os, sys
os.environ["CUDA_VISIBLE_DEVICES"] = ""
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.request import Request
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.utils.hashing import sha256 as _s
init_none_hash(_s)
tokens = list(range(1000, 1000 + 16 * 10 + 5))     # 10 full blocks and a partial one
hasher = get_request_block_hasher(16, sha256)
def hashes(salt):
    r = Request("r", tokens, SamplingParams(max_tokens=4), None, cache_salt=salt, block_hasher=hasher)
    return [h.hex() if hasattr(h, "hex") else bytes(h).hex() for h in r.block_hashes]
a, a2, b, none, none2 = hashes("X"), hashes("X"), hashes("Y"), hashes(None), hashes(None)
print(json.dumps({
  "blocks": len(a),
  "same_salt_identical": a == a2,
  "different_salt_every_block_differs": all(x != y for x, y in zip(a, b)),
  "salt_vs_none_every_block_differs": all(x != y for x, y in zip(a, none)),
  "no_salt_identical_across_requests": none == none2,

}))
