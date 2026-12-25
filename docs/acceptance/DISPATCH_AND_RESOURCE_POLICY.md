# Dispatch budget and resource policy (proposed, needs approval)

## Call ceilings

Measured by rehearsing the release gateway against fake providers. The ceiling is the exact number
of calls each case made; the proxy refuses anything beyond it.

| Provider | Phase A | Phase B | Total |
|---|---|---|---|
| MiniCPM-o | 2 | 0 | 2 |
| Embedding | 0 | 1 | 1 |
| Reranker | 0 | 1 | 1 |
| Reader | 0 | 4 | 4 |
| **All model calls** | **2** | **6** | **8** |

Database reads are not model calls: at most 400 GET and 200 query requests. Health probes: 60 per
provider. Writes to Qdrant are refused by path.

## Fencing rules, enforced by the proxy

- One listener per provider; only the listed method and path; the model named in the request must
  match (MiniCPM-o requests name none).
- An intent is written and synced before any byte is sent. If that fails, nothing is sent.
- No retry, no resend of an identical request, no fallback endpoint.
- The first refusal or non-success outcome halts all further model calls.
- A journal is never reused. Restarting with one keeps its spent ceilings and halts.

Also set on the gateway: provider retries 0, resend-on-500 off, one reader generation per request,
one MiniCPM-o call per request, one active request, and outbound connections allowed to the proxy
ports only.

A lost response is recorded as `OUTCOME_UNKNOWN` and counts as spent. This is at-most-once
dispatch by the proxy, not exactly-once execution by the provider.

## Resource policy

The launch floors in `config/model_services.yaml` (12,000 MiB embedding and reranker, 24,000 MiB
reader) and MiniCPM-o's deploy floor (28,672 MiB) are conditions for **starting** a service. The
service manager applies them only at launch, and the gateway makes no memory check per request. The
23 November preflight applied them to GPUs already holding the models, so it could never pass.

| Situation | Proposed rule |
|---|---|
| A running vLLM service | Health and identity. Its memory was reserved at start |
| MiniCPM-o per request | At least 8 GiB free on its GPU (the value an earlier evaluation used). The driver checks it |
| Starting the reader | The launch floor, unchanged, plus room for the configured reservation |

## The reader

It is not running, and starting it is a deployment that needs your approval. At the configured
`gpu_memory_utilization: 0.65` it reserves about 53 GiB of an 80 GiB card. At the last check only
GPU 2 had that much free, while another job held it at 100% utilisation. GPU 6 has about 27 GiB
free: enough for the 24,000 MiB floor, not for the reservation. Running it there would mean a lower
memory fraction, which changes the configured profile and is not proposed silently here.

Do not stop or move anyone else's work to make room.
