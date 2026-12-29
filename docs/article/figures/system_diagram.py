"""The system figure of the README: the original top-down flow, from sources and the question to a cited answer.

Drawn by make_figures.py (python docs/article/figures/make_figures.py), which writes system_overview.svg, .pdf and
.png.  It keeps the nodes and reading order of the README's first diagram.  Each box is a part of the code:

- sources, segment and embed: scripts/ingest_corpus.py, src/prototype/ingestion.py, src/prototype/av_ingestion.py
- Qdrant indexes: src/search/engine.py, one collection per corpus in config/corpus_registry.json
- question: api/main.py (/v1/search), api/security.py, api/admission.py
- route and retrieve: src/gateway/hierarchical_router.py, src/search/engine.py (prefetch fused by RRF)
- authorize, rerank and select: src/gateway/production_controller.py (media-root checks, relevance floor),
  src/gateway/evidence_selectors.py
- delivery plan: src/gateway/reader_delivery.py
- readers: src/gateway/vllm_provider.py (Qwen3.8-27B), src/minicpmo_client.py (MiniCPM-o 4.5)
- citation validation: src/gateway/citation_handles.py, src/gateway/citations.py
"""

from __future__ import annotations

from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch, Rectangle

WIDTH, HEIGHT, FLOOR = 5.6, 7.95, 0.3

INK, MUTED, RULE = "#1f2328", "#59636e", "#d0d7de"
BLUE = "#0072B2"
PLAIN, OURS, BAND = "#f4f4f4", "#e3eef7", "#fafafa"

LEFT, RIGHT = 1.27, 4.02            # the ingestion column and the request column
LW, RW, H = 2.05, 2.44, 0.6         # box widths and height


def _band(ax, x0, x1, y0, y1, label):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=0.08",
                                facecolor=BAND, edgecolor=RULE, linewidth=0.6, zorder=0))
    ax.text(x0 + 0.1, y1 - 0.1, label, fontsize=7, color=MUTED, fontstyle="italic", va="center", zorder=1)


def _box(ax, x, y, w, title, detail, ours=False, h=H, size=8):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.06",
                                facecolor=OURS if ours else PLAIN, edgecolor=BLUE if ours else INK,
                                linewidth=0.9 if ours else 0.7, zorder=2))
    ax.text(x, y + h * 0.2, title, ha="center", va="center", fontsize=size, fontweight="bold", color=INK, zorder=3)
    ax.text(x, y - h * 0.17, detail, ha="center", va="center", fontsize=6.5, color=MUTED, linespacing=1.2,
            zorder=3)


def _store(ax, x, y, w, title, detail, h=H):
    """A cylinder: the conventional mark of a data store."""
    lip = 0.09
    body = Rectangle((x - w / 2, y - h / 2 + lip), w, h - 2 * lip, facecolor="white", edgecolor="none", zorder=2)
    ax.add_patch(body)
    ax.plot([x - w / 2, x - w / 2], [y - h / 2 + lip, y + h / 2 - lip], color=INK, linewidth=0.7, zorder=3)
    ax.plot([x + w / 2, x + w / 2], [y - h / 2 + lip, y + h / 2 - lip], color=INK, linewidth=0.7, zorder=3)
    ax.add_patch(Ellipse((x, y - h / 2 + lip), w, 2 * lip, facecolor="white", edgecolor=INK, linewidth=0.7,
                         zorder=2))
    ax.add_patch(Rectangle((x - w / 2 + 0.004, y - h / 2 + lip), w - 0.008, h - 2 * lip, facecolor="white",
                           edgecolor="none", zorder=2.5))
    ax.add_patch(Ellipse((x, y + h / 2 - lip), w, 2 * lip, facecolor="white", edgecolor=INK, linewidth=0.7,
                         zorder=3))
    ax.text(x, y + 0.02, title, ha="center", va="center", fontsize=8, fontweight="bold", color=INK, zorder=4)
    ax.text(x, y - h * 0.27, detail, ha="center", va="center", fontsize=6.5, color=MUTED, zorder=4)


def _arrow(ax, start, end, label=None, side="right", offset=0.06):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=8, linewidth=0.8, color=INK,
                                 shrinkA=0, shrinkB=0, zorder=2))
    if label:
        mx, my = (start[0] + end[0]) / 2, (start[1] + end[1]) / 2
        if start[1] == end[1]:                                   # horizontal: the label sits above the line
            ax.text(mx, my + offset, label, ha="center", va="bottom", fontsize=6.3, color=MUTED, fontstyle="italic",
                    zorder=3)
        else:
            ha = "left" if side == "right" else "right"
            ax.text(mx + (offset if side == "right" else -offset), my, label, ha=ha, va="center", fontsize=6.3,
                    color=MUTED, fontstyle="italic", zorder=3)


def draw(fig):
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, WIDTH)
    ax.set_ylim(FLOOR, HEIGHT)
    ax.axis("off")

    rows = [7.32 - 0.92 * i for i in range(8)]                # top to bottom, one step apart
    _band(ax, 0.12, 2.42, rows[2] - H / 2 - 0.18, 7.85, "Ingestion")
    _band(ax, 2.56, 5.48, 0.38, 7.85, "Request: one pass per question")

    # ingestion column
    _box(ax, LEFT, rows[0], LW, "Sources", "text, tables, page images,\nimages, audio, video")
    _box(ax, LEFT, rows[1], LW, "Ingest, segment, embed", "passages, pages, timed media,\nspeech; Qwen3-VL and CLAP")
    _store(ax, LEFT, rows[2], LW, "Qdrant indexes", "dense, BM25 and media vectors")
    _arrow(ax, (LEFT, rows[0] - H / 2), (LEFT, rows[1] + H / 2))
    _arrow(ax, (LEFT, rows[1] - H / 2), (LEFT, rows[2] + H / 2 + 0.005), "vectors", side="right")

    # request column
    _box(ax, RIGHT, rows[0], RW, "Question", "and an optional attachment")
    _box(ax, RIGHT, rows[2], RW, "Route and retrieve", "by attachment and corpus kind;\ndense, BM25, sound and frames, RRF")
    _box(ax, RIGHT, rows[3], RW, "Authorize, rerank and select",
         "media-root checks, Qwen3-VL reranker;\ntop 5, a bounded place per modality", ours=True)
    _box(ax, RIGHT, rows[4], RW, "Evidence delivery plan", "each item delivered, in part,\nor withheld with a reason",
         ours=True)
    tx, ox, rw = RIGHT - 0.63, RIGHT + 0.63, 1.18
    _box(ax, tx, rows[5], rw, "Text reader", "Qwen3.8-27B", size=7.4)
    _box(ax, ox, rows[5], rw, "Multimodal reader", "MiniCPM-o 4.5", size=7.4)
    _box(ax, RIGHT, rows[6], RW, "Strict citation validation",
         "only delivered items may be cited;\nuncited replies withheld, refusals abstain", ours=True)

    _arrow(ax, (RIGHT, rows[0] - H / 2), (RIGHT, rows[2] + H / 2), "query", side="right")
    _arrow(ax, (LEFT + LW / 2, rows[2]), (RIGHT - RW / 2, rows[2]), "search")
    _arrow(ax, (RIGHT, rows[2] - H / 2), (RIGHT, rows[3] + H / 2), "candidates", side="right")
    _arrow(ax, (RIGHT, rows[3] - H / 2), (RIGHT, rows[4] + H / 2), "selected", side="right")
    _arrow(ax, (RIGHT - 0.3, rows[4] - H / 2), (tx, rows[5] + H / 2), "text", side="left", offset=0.12)
    _arrow(ax, (RIGHT + 0.3, rows[4] - H / 2), (ox, rows[5] + H / 2), "images, audio,\nvideo", side="right",
           offset=0.12)
    _arrow(ax, (tx, rows[5] - H / 2), (RIGHT - 0.3, rows[6] + H / 2))
    _arrow(ax, (ox, rows[5] - H / 2), (RIGHT + 0.3, rows[6] + H / 2))
    ax.text(RIGHT + 0.68, (rows[5] + rows[6]) / 2 - 0.02, "reply", fontsize=6.3, color=MUTED, fontstyle="italic",
            ha="left", va="center")

    _box(ax, RIGHT, rows[7], RW, "Cited answer or refusal", "with its delivery record and telemetry")
    _arrow(ax, (RIGHT, rows[6] - H / 2), (RIGHT, rows[7] + H / 2))

    # legend, just under the ingestion band
    ly = rows[2] - H / 2 - 0.42
    ax.add_patch(FancyBboxPatch((0.26, ly - 0.06), 0.2, 0.12, boxstyle="round,pad=0,rounding_size=0.02",
                                facecolor=OURS, edgecolor=BLUE, linewidth=0.9))
    ax.text(0.54, ly, "the evidence path\nthis project adds", fontsize=6.4, color=MUTED, va="center",
            linespacing=1.2)
    return ax
