# Figures

Every figure in the README, the article and its companions is drawn by [`make_figures.py`](make_figures.py); the
system figure's layout is in [`system_diagram.py`](system_diagram.py), whose header names the code behind each box:

```bash
python docs/article/figures/make_figures.py
```

The charts read their numbers from [`../data/exhibits.json`](../data/exhibits.json), so a corrected number is fixed
there and the figures are drawn again. Each figure is written as SVG (used by the Markdown pages) and PDF (for
print or a paper); the system figure also as a 300 dpi PNG for slides. `tests/test_article_figures.py` checks that the committed files match what the script draws.

| Figure | Shows | Used in |
|---|---|---|
| `system_overview` | Ingestion and the corpus-retrieval request path, top to bottom | README |
| `evidence_loss_chain` | The four places an evidence item can be lost | Article §2 |
| `reranking_representation` | Reranking with page images not sent and sent | Article §4, evaluation summary |
| `same_reader_tradeoff` | Attaching the page image to the text reader | Article §6, evaluation summary |
| `answers_vs_support` | Correct answers against correct answers with support delivered | Article §7, evaluation summary, evaluating beyond accuracy |
| `held_back_run` | Earlier against final build on the held-back cases | README, article §7, evaluation summary |
| `latency_gpu_load` | The same questions with the shared GPU busy and free | Article §7, performance and caching |

Style: 7 in wide, 8 pt DejaVu Sans drawn as outlines, Okabe and Ito's colour-blind-safe blue and vermilion for the
two conditions (the same pair as the banner and social preview in `docs/assets/`), GitHub's greys for text and rules,
95% Wilson intervals on every share, a grey arrow from the first condition to the second, and each panel's unit
under its heading instead of on a rotated axis label. Titles are left to the captions in the Markdown. The figures
must be drawn with the matplotlib that `requirements-cpu.lock` pins, or the test above finds them changed.
