# Third-party material distributed in this repository

Written 2026-12-25.

One file is known to be copied from another project. Dependencies, model weights, container images and datasets are
not distributed; see [the licence and data-rights inventory](DATA_RIGHTS_INVENTORY.md).

| File | Copied from | Licence | Changes |
|---|---|---|---|
| `config/qwen3_vl_reranker_template.jinja` | `Qwen/Qwen3-VL-Reranker-2B`, revision `4bd860ac4f15ad1897a214615cccc700f8f71818`, file `additional_chat_templates/reranker.jinja` | Apache-2.0, as declared on the model card. The snapshot examined has no separate licence or notice file. | None: byte for byte |

A copy of the licence is in [licenses/Apache-2.0.txt](licenses/Apache-2.0.txt). It applies to the file listed above
only. The project's own code is under the same licence; see [LICENSE](../../LICENSE).

How this was checked: the code was compared with the vendor sources at hand (the `MiniCPM-o` demo and model code, the
reranker's model repository and vLLM's server entry points) for shared runs of eight code lines, and this file was the
only match. That is not a repository-wide provenance scan.
