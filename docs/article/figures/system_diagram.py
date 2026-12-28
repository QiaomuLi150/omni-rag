"""The system figure of the README: ingestion, the one-pass request path and the model services.

Drawn by make_figures.py (python docs/article/figures/make_figures.py), which writes system_overview.svg, .pdf and
.png.  Every box is a part of the code, and the comments name where it lives, so a change to the request path can be
checked against this file:

- gateway: api/main.py, api/security.py, api/admission.py, src/gateway/request_media.py
- route: src/gateway/hierarchical_router.py (rules, a retrieval probe, or one MiniCPM-o call)
- hybrid retrieval: src/search/engine.py (Qdrant prefetch with RRF), src/gateway/native_audio.py (CLAP, in process)
- authorize and rerank: src/gateway/production_controller.py (media-root checks, relevance floor), reranker service
- select and plan: src/gateway/evidence_selectors.py, src/gateway/reader_delivery.py
- read: src/gateway/vllm_provider.py (Qwen3.8-27B), src/minicpmo_client.py (MiniCPM-o 4.5)
- verify: src/gateway/citation_handles.py, src/gateway/citations.py
- ingestion: scripts/ingest_corpus.py and src/prototype/ingestion.py, into collections named by the corpus registry
"""

from __future__ import annotations

from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

WIDTH, HEIGHT = 7.0, 4.32

INK, MUTED, RULE = "#1a1a1a", "#5f5f5f", "#bdbdbd"
BLUE, VERMILION, GREEN = "#0072B2", "#D55E00", "#009E73"
STAGE, STORE, SERVICE = "#f4f4f4", "#ffffff", "#ffffff"
OURS = "#e3eef7"                         # stages that carry the project's evidence-path mechanisms
REGION = "#fbfbfb"


def _region(ax, y0, y1, label, right=False):
    ax.add_patch(FancyBboxPatch((0.04, y0), WIDTH - 0.08, y1 - y0, boxstyle="round,pad=0,rounding_size=0.06",
                                facecolor=REGION, edgecolor=RULE, linewidth=0.6, zorder=0))
    x, ha = (WIDTH - 0.12, "right") if right else (0.12, "left")
    ax.text(x, y1 - 0.075, label, fontsize=6.4, color=MUTED, fontstyle="italic", va="center", ha=ha, zorder=1)


def _box(ax, x, y, w, h, title, lines, face=STAGE, edge=INK, tags=(), store=False, lock=False, size=6.7):
    rounding = 0.14 if store else 0.04
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle=f"round,pad=0,rounding_size={rounding}",
                                facecolor=face, edgecolor=edge, linewidth=0.7, zorder=2))
    top = y + h / 2
    ax.text(x, top - 0.1, title, ha="center", va="center", fontsize=size, fontweight="bold", color=INK, zorder=3)
    ax.text(x, top - 0.19, lines, ha="center", va="top", fontsize=5.7, color=MUTED, linespacing=1.2, zorder=3)
    for i, tag in enumerate(tags):
        tx = x + w / 2 - 0.05 - 0.2 * (len(tags) - 1 - i)
        ax.text(tx, y - h / 2 + 0.075, tag, ha="right", va="center", fontsize=5.4, color=BLUE, fontweight="bold",
                zorder=3)
    if lock:
        _lock(ax, x - w / 2 + 0.1, y - h / 2 + 0.07)


def _lock(ax, x, y):
    """The marker of a stage that checks every media reference against the approved folders."""
    ax.add_patch(Rectangle((x - 0.04, y - 0.035), 0.08, 0.06, facecolor=GREEN, edgecolor="none", zorder=4))
    ax.add_patch(FancyBboxPatch((x - 0.025, y + 0.018), 0.05, 0.045, boxstyle="round,pad=0,rounding_size=0.022",
                                facecolor="none", edgecolor=GREEN, linewidth=0.8, zorder=4))


def _arrow(ax, start, end, style="-", colour=INK, width=0.7):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=6.5, linewidth=width, color=colour,
                                 linestyle=style, shrinkA=0, shrinkB=0, zorder=2))


def _path(ax, points, style="-", colour=INK):
    xs, ys = zip(*points[:-1])
    ax.plot(xs, ys, color=colour, linewidth=0.7, linestyle=style, zorder=2, solid_capstyle="butt")
    _arrow(ax, points[-2], points[-1], style, colour)


def draw(fig):
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, WIDTH)
    ax.set_ylim(0, HEIGHT)
    ax.axis("off")
    dashed, dotted = (0, (3, 2)), (0, (1, 1.6))

    # ---- regions --------------------------------------------------------------------------------------------
    _region(ax, 3.14, 4.22, "Offline: ingestion (scripts/ingest_corpus.py, or upload through the prototype API)")
    _region(ax, 1.2, 3.04, "Online: one pass per question (api.main, /v1/search)", right=True)
    _region(ax, 0.3, 1.1, "Model services: separate processes, called over HTTP")

    # ---- ingestion ------------------------------------------------------------------------------------------
    iy, ih, iw = 3.6, 0.66, 1.52
    ix = [0.9, 2.62, 4.34, 6.06]
    _box(ax, ix[0], iy, iw, ih, "Sources", "text, HTML, PDF, tables,\nscans, images, audio, video")
    _box(ax, ix[1], iy, iw, ih, "Parse and segment",
         "passages, table rows, pages\n(OCR at ingestion only),\n8 s sound, 10 s video windows")
    _box(ax, ix[2], iy, iw, ih, "Transcribe and embed",
         "speech passages (MiniCPM-o),\nQwen3-VL vectors (service),\nCLAP sound vectors (local)")
    _box(ax, ix[3], iy, iw, ih, "Qdrant", "dense, BM25 and media\nvectors; one collection\nper registered corpus",
         face=STORE, store=True)
    for a, b in zip(ix, ix[1:]):
        _arrow(ax, (a + iw / 2, iy), (b - iw / 2, iy))

    # ---- request path ---------------------------------------------------------------------------------------
    ry, rh, rw, gap = 2.36, 0.9, 0.88, 0.1
    rx = [0.12 + rw / 2 + (rw + gap) * i for i in range(7)]
    stages = [
        ("1 Gateway", "Streamlit or HTTP\nclients; key or\nloopback, limits,\nqueue, deadline", (), False, False),
        ("2 Route", "by attachment and\ncorpus kind; rules,\nor one MiniCPM-o call", ("C4",), False, False),
        ("3 Retrieve", "dense, BM25, sound\nand frame channels,\nRRF (k = 60)", ("C5",), False, False),
        ("4 Rerank", "Qwen3-VL scores\ntext or image;\nrelevance floor", ("C1", "C5"), True, True),
        ("5 Plan", "top 5, a bounded\nplace per modality;\nwhole, part, withheld", ("C1", "C2"), True, True),
        ("6 Read", "text: Qwen3.8-27B\nmedia: MiniCPM-o\n≤ 4 reader calls", ("C4",), False, True),
        ("7 Verify", "[E1] → item ID;\nuncited: withheld;\nrefusal: abstain", ("C3",), True, False),
    ]
    for x, (title, lines, tags, ours, lock) in zip(rx, stages):
        _box(ax, x, ry, rw, rh, title, lines, face=OURS if ours else STAGE, edge=BLUE if ours else INK, tags=tags,
             lock=lock)
    for a, b in zip(rx, rx[1:]):
        _arrow(ax, (a + rw / 2, ry + 0.2), (b - rw / 2, ry + 0.2))

    # index into retrieval
    knee = 3.09
    _path(ax, [(ix[3], iy - ih / 2), (ix[3], knee), (rx[2], knee), (rx[2], ry + rh / 2)])
    ax.text(rx[2] + 0.06, knee - 0.06, "search by channel", fontsize=5.6, color=MUTED, ha="left", va="top", zorder=3)

    # exits: the answer, and the paths that never reach a reader
    exit_y, bottom = 1.62, ry - rh / 2
    exits = [(rx[1], "transcription:\ntranscript only", VERMILION, dotted),
             (rx[3], "below floor:\nabstain", VERMILION, dotted),
             (rx[4], "retrieval_only:\nevidence only", VERMILION, dotted),
             (rx[6], "answer + citations\nor typed abstention", INK, "-")]
    for x, label, colour, style in exits:
        sx = x - rw / 2 + 0.12
        _arrow(ax, (sx, bottom), (sx, exit_y), style, colour)
        ax.text(sx - 0.06, exit_y - 0.05, label, fontsize=5.6, color=colour, ha="left", va="top", linespacing=1.15,
                zorder=3)

    # ---- model services ---------------------------------------------------------------------------------------
    sy, sh, sw = 0.66, 0.54, 1.26
    services = [(2.02, "Embedding  :8001", "Qwen3-VL-Embedding-2B\non vLLM"),
                (3.36, "Reranker  :8002", "Qwen3-VL-Reranker-2B\non vLLM"),
                (4.96, "Text reader  :8003", "Qwen3.8-27B on vLLM,\ntext only"),
                (6.29, "MiniCPM-o 4.5  :8004", "images, audio, video,\nspeech; routing for 2")]
    for x, title, lines in services:
        _box(ax, x, sy, sw, sh, title, lines, face=SERVICE, size=6.4)
    # each call drops from the stage's lower right corner to a channel just above the services, then across
    channel = 1.27
    calls = [(2, 0), (3, 1), (5, 2), (5, 3)]
    for stage, service in calls:
        x0, x1 = rx[stage] + rw / 2 - 0.1, services[service][0]
        _path(ax, [(x0, bottom), (x0, channel), (x1, channel), (x1, sy + sh / 2)], dashed, MUTED)

    # ---- legend -------------------------------------------------------------------------------------------------
    ly = 0.14
    ax.add_patch(FancyBboxPatch((0.12, ly - 0.045), 0.15, 0.09, boxstyle="round,pad=0,rounding_size=0.02",
                                facecolor=OURS, edgecolor=BLUE, linewidth=0.7))
    ax.text(0.32, ly, "evidence-path mechanisms; C1–C5: contributions listed in the README", fontsize=5.8,
            color=MUTED, va="center")
    _lock(ax, 3.62, ly - 0.005)
    ax.text(3.71, ly, "media checked against MMR_MEDIA_ROOTS", fontsize=5.8, color=MUTED, va="center")
    _arrow(ax, (5.55, ly), (5.8, ly), dashed, MUTED)
    ax.text(5.85, ly, "model call", fontsize=5.8, color=MUTED, va="center")
    _arrow(ax, (6.3, ly), (6.5, ly), dotted, VERMILION)
    ax.text(6.54, ly, "exit", fontsize=5.8, color=MUTED, va="center")
    return ax
