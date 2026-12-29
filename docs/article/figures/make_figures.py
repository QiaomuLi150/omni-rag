"""Draw every figure of the README, the article and its companions.

    python docs/article/figures/make_figures.py            # writes SVG and PDF next to this file
    python docs/article/figures/make_figures.py --out DIR  # somewhere else

The charts read their numbers from ../data/exhibits.json; nothing measured is typed here, so change that file
and run this again.  The two diagrams describe the request path.  Needs matplotlib, which requirements-cpu.lock
pins; text is drawn as outlines in matplotlib's bundled DejaVu Sans, so a figure looks the same in every viewer.

Conventions shared by every figure:
- one width (7.0 in, a two-column page) and one type size (8 pt, 7 pt for annotations);
- two series at most, always in the same order and colours: blue for the earlier or "without" condition,
  vermilion for the later or "with" condition (Okabe and Ito's colour-blind-safe pair);
- shares carry 95% Wilson intervals computed from the counts in exhibits.json; medians and single runs carry none,
  because the records give no spread for them;
- no title inside a figure: the caption beside each figure in the Markdown says what to look at.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

HERE = Path(__file__).resolve().parent
EXHIBITS = json.loads((HERE.parent / "data" / "exhibits.json").read_text(encoding="utf-8"))

BEFORE, AFTER = "#0072B2", "#D55E00"          # Okabe-Ito blue and vermilion
INK, MUTED, RULE, FILL = "#1f2328", "#59636e", "#d8dee4", "#f2f2f2"
CONNECT = "#afb8c1"                             # the change between two conditions
ACCENT_FILL = "#e6f0f7"                         # the stages whose evidence handling the project records
WIDTH = 7.0

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.labelsize": 8,
    "axes.labelcolor": INK,
    "axes.edgecolor": INK,
    "axes.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 0,
    "legend.fontsize": 7.5,
    "legend.frameon": False,
    "svg.fonttype": "path",
    "svg.hashsalt": "omni-rag-figures",
    "pdf.fonttype": 42,
})


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """95% Wilson score interval for k successes in n trials."""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def pct(share: float) -> str:
    """A share as a percentage: whole numbers, one decimal below 10% or where it is exact to one."""
    value = 100 * share
    if abs(value - round(value)) < 1e-9:
        return f"{value:.0f}%"
    if value < 10 or abs(value * 10 - round(value * 10)) < 1e-9:
        return f"{value:.1f}%"
    return f"{value:.0f}%"


def percent_axis(ax, limit=1.0):
    ax.set_xlim(0, limit)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
    ax.xaxis.grid(True, color=RULE, linewidth=0.5)
    ax.spines["bottom"].set_bounds(0, 1.0)
    ax.set_axisbelow(True)


def top_legend(ax, x=0.45):
    ax.legend(loc="lower center", bbox_to_anchor=(x, 1.0), ncol=2, handlelength=1.0, handletextpad=0.4,
              columnspacing=1.6)


def save(fig, name, out, png=False, tight=True):
    out.mkdir(parents=True, exist_ok=True)
    formats = [(".svg", {"Date": None, "Creator": None}),
               (".pdf", {"CreationDate": None, "ModDate": None, "Creator": None, "Producer": None})]
    if png:
        formats.append((".png", {"Software": None}))
    extra = {"bbox_inches": "tight", "pad_inches": 0.05} if tight else {}
    for suffix, metadata in formats:
        fig.savefig(out / f"{name}{suffix}", metadata=metadata, dpi=300 if suffix == ".png" else None, **extra)
    plt.close(fig)
    return [f"{name}{suffix}" for suffix, _ in formats]


# --------------------------------------------------------------------------------------------------- charts

def reranking(out):
    data = EXHIBITS["reranking_comparison"]
    off, on = data["images_not_sent_A1_A2"], data["images_sent_B1_B2"]
    questions = data["questions"]
    rows = questions * data["candidates_per_question"]
    share_of = lambda total: (lambda v: v / total)                                     # noqa: E731
    panels = [
        ("a", "Score ties", off["candidates_in_score_ties"], on["candidates_in_score_ties"],
         share_of(rows), "share of candidates", pct),
        ("b", "Same top 5 twice", [off["same_top5_between_runs"]], [on["same_top5_between_runs"]],
         share_of(questions), "share of questions", pct),
        ("c", "Support in top 5", off["top5_holds_all_support"], on["top5_holds_all_support"],
         share_of(questions), "share of questions", pct),
        ("d", "P95 latency", off["reranker_p95_ms"], on["reranker_p95_ms"],
         None, "milliseconds", lambda v: f"{v:.0f}"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(WIDTH, 2.15), gridspec_kw={"wspace": 0.32})
    for ax, (letter, title, a, b, scale, ylabel, fmt) in zip(axes, panels):
        if scale:
            a, b = [scale(v) for v in a], [scale(v) for v in b]
        for x, values, colour in ((0, a, BEFORE), (1, b, AFTER)):
            ax.bar(x, sum(values) / len(values), width=0.62, color=colour, linewidth=0)
            if len(values) > 1:
                ax.scatter([x - 0.13, x + 0.13], values, s=9, color="white", edgecolor=INK, linewidth=0.6,
                           zorder=3)
                labels = [fmt(v) for v in values]
                shown = labels[0] if len(set(labels)) == 1 else " / ".join(labels)
            else:
                shown = fmt(values[0])
            mean = sum(values) / len(values)
            if letter == "c" and mean > 0.2:          # above the bar the label would cross the ceiling line
                ax.annotate(shown, (x, min(values)), xytext=(0, -5), textcoords="offset points", ha="center",
                            va="top", fontsize=6.5, color="white", fontweight="bold")
            else:
                ax.annotate(shown, (x, max(values)), xytext=(0, 5), textcoords="offset points", ha="center",
                            va="bottom", fontsize=6.5, color=INK)
        ax.set_ylim(0, (1.0 if scale else max(a + b)) * 1.18)
        if scale:
            ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
        ax.set_xticks([0, 1], ["not sent", "sent"])
        ax.tick_params(axis="x", length=0)
        ax.tick_params(axis="y", length=2.5)
        ax.set_xlim(-0.6, 1.6)
        ax.yaxis.grid(True, color=RULE, linewidth=0.5)
        ax.set_axisbelow(True)
        ax.set_title(f"({letter}) {title}", loc="left", pad=15, fontweight="bold")
        ax.text(0, 1.03, ylabel, transform=ax.transAxes, fontsize=6.8, color=MUTED, va="bottom")
        if letter == "c":
            ceiling = data["questions_with_all_support_among_candidates"] / questions
            ax.axhline(ceiling, color=MUTED, linewidth=0.8, linestyle=(0, (3, 2)))
            ax.annotate(f"ceiling {pct(ceiling)}", (-0.6, ceiling), xytext=(2, 2), textcoords="offset points",
                        ha="left", va="bottom", fontsize=6.5, color=MUTED)
    fig.text(0.5, -0.06, "Page images given to the reranker   (bars: mean of two runs; dots: each run)",
             ha="center", fontsize=7.5, color=INK)
    return save(fig, "reranking_representation", out)


def same_reader(out):
    data = EXHIBITS["same_reader_comparison"]
    groups = [("Answered only by the image", data["image_only"]),
              ("Answered by the text", data["text_answer"]),
              ("Unanswerable, rightly declined", data["unanswerable_abstained"])]
    fig, ax = plt.subplots(figsize=(WIDTH, 1.8))
    height = 0.34
    series = ((-height / 2, "withheld", BEFORE, "Image withheld (released default)"),
              (height / 2, "attached", AFTER, "Image attached (rejected change)"))
    for i, (_, group) in enumerate(groups):
        n = group["cases"]
        for offset, key, colour, label in series:
            k = group[key]
            low, high = wilson(k, n)
            y = i + offset
            ax.barh(y, k / n, height=height * 0.86, color=colour, linewidth=0, label=label if i == 0 else None)
            ax.errorbar(k / n, y, xerr=[[k / n - low], [high - k / n]], fmt="none", ecolor=INK, elinewidth=0.6,
                        capsize=1.8, capthick=0.6)
            ax.annotate(pct(k / n), (high, y), xytext=(4, 0), textcoords="offset points", va="center",
                        fontsize=6.8, color=INK)
    ax.set_yticks(range(len(groups)), [name for name, _ in groups])
    ax.invert_yaxis()
    percent_axis(ax, 1.1)
    ax.set_xlabel("share of cases, with 95% Wilson interval")
    top_legend(ax)
    return save(fig, "same_reader_tradeoff", out)


def answers_vs_support(out):
    rows = EXHIBITS["public_datasets"]["rows"]
    fig, ax = plt.subplots(figsize=(WIDTH, 0.36 * len(rows) + 0.75))
    missing_labelled = False
    for i, row in enumerate(rows):
        n, correct, supported = row["n"], row["correct"], row["correct_and_supported"]
        ax.barh(i, supported / n, height=0.58, color=BEFORE, linewidth=0,
                label="Correct, all support delivered" if i == 0 else None)
        if correct > supported:
            ax.barh(i, (correct - supported) / n, left=supported / n, height=0.58, color=AFTER,
                    edgecolor="white", linewidth=1.0,
                    label=None if missing_labelled else "Correct, support missing")
            missing_labelled = True
        low, high = wilson(correct, n)
        ax.errorbar(correct / n, i, xerr=[[correct / n - low], [high - correct / n]], fmt="none", ecolor=INK,
                    elinewidth=0.6, capsize=1.8, capthick=0.6)
        note = f"{pct(correct / n)} correct, " + ("all supported" if supported == correct
                                                 else f"{pct(supported / n)} supported")
        ax.annotate(note, (high, i), xytext=(4, 0), textcoords="offset points", va="center", fontsize=6.8)
    ax.set_yticks(range(len(rows)), [r["name"] for r in rows])
    ax.invert_yaxis()
    percent_axis(ax, 1.32)
    ax.set_xlabel("share of questions; whisker: 95% Wilson interval on all correct answers")
    top_legend(ax, 0.4)
    return save(fig, "answers_vs_support", out)


def dumbbell(ax, rows, first, second, value, interval=None):
    for i, row in enumerate(rows):
        a, b = value(row, first), value(row, second)
        if abs(b - a) > 0.05 * max(abs(a), abs(b)):
            ax.annotate("", xy=(b, i), xytext=(a, i), zorder=1,
                        arrowprops={"arrowstyle": "-|>,head_length=0.35,head_width=0.18", "color": CONNECT,
                                    "linewidth": 1.1, "shrinkA": 2.5, "shrinkB": 2.5})
        for key, colour, offset in ((first, BEFORE, -0.12), (second, AFTER, 0.12)):
            v = value(row, key)
            if interval:
                low, high = interval(row, key)
                ax.plot([low, high], [i + offset, i + offset], color=colour, linewidth=0.8, zorder=2)
            ax.scatter([v], [i + offset], s=20, color=colour, edgecolor="white", linewidth=0.5, zorder=3)


def held_back_run(out):
    data = EXHIBITS["held_back_run"]
    rows = data["rows"]
    fig, ax = plt.subplots(figsize=(WIDTH, 0.36 * len(rows) + 0.8))
    dumbbell(ax, rows, "baseline", "final", lambda r, k: r[k] / r["n"], lambda r, k: wilson(r[k], r["n"]))
    for i, row in enumerate(rows):
        before, after = row["baseline"] / row["n"], row["final"] / row["n"]
        gain = round(100 * (after - before))
        ax.annotate(f"{pct(before)} → {pct(after)}", (1.0, i), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=6.8, annotation_clip=False)
        ax.annotate(f"+{gain} pts" if gain > 0 else f"{gain} pts", (1.0, i), xytext=(58, 0),
                    textcoords="offset points", va="center", fontsize=6.8, fontweight="bold",
                    color=AFTER if gain > 0 else MUTED, annotation_clip=False)
    ax.set_yticks(range(len(rows)), [r["name"] for r in rows])
    ax.invert_yaxis()
    percent_axis(ax)
    ax.set_xlabel("share of the cases each measure applies to, with 95% Wilson interval")
    ax.scatter([], [], s=20, color=BEFORE, label="Earlier build")
    ax.scatter([], [], s=20, color=AFTER, label="Final build")
    top_legend(ax)
    return save(fig, "held_back_run", out)


def latency_gpu_load(out):
    rows = EXHIBITS["latency_gpu_load"]["rows"]
    fig, ax = plt.subplots(figsize=(WIDTH, 0.3 * len(rows) + 0.8))
    dumbbell(ax, rows, "busy_ms", "free_ms", lambda r, k: r[k] / 1000)
    for i, row in enumerate(rows):
        ax.annotate(f"{row['busy_ms'] / 1000:.1f} s → {row['free_ms'] / 1000:.1f} s", (50, i), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=6.8, annotation_clip=False)
    ax.set_xscale("log")
    ax.set_xlim(0.8, 50)
    ax.set_xticks([1, 2, 5, 10, 20, 50], ["1", "2", "5", "10", "20", "50"])
    ax.minorticks_off()
    ax.xaxis.grid(True, color=RULE, linewidth=0.5)
    ax.set_axisbelow(True)
    ax.set_yticks(range(len(rows)), [r["name"] for r in rows])
    ax.invert_yaxis()
    ax.set_xlabel("median seconds per request (log scale)")
    ax.scatter([], [], s=20, color=BEFORE, label="Another job on the GPU")
    ax.scatter([], [], s=20, color=AFTER, label="GPU free")
    top_legend(ax)
    return save(fig, "latency_gpu_load", out)


# ------------------------------------------------------------------------------------------------- diagrams

def box(ax, x, y, w, h, title, detail="", accent=False, store=False):
    face = ACCENT_FILL if accent else ("white" if store else FILL)
    rounding = 0.16 if store else 0.05
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle=f"round,pad=0,rounding_size={rounding}",
                                facecolor=face, edgecolor=BEFORE if accent else INK,
                                linewidth=1.0 if accent else 0.7))
    if detail:
        ax.text(x, y + h * 0.18, title, ha="center", va="center", fontsize=7.3, fontweight="bold", color=INK)
        ax.text(x, y - h * 0.19, detail, ha="center", va="center", fontsize=6.3, color=MUTED, linespacing=1.1)
    else:
        ax.text(x, y, title, ha="center", va="center", fontsize=7.3, fontweight="bold", color=INK,
                linespacing=1.1)


def arrow(ax, start, end, dashed=False, colour=INK):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=7, linewidth=0.7, color=colour,
                                 linestyle=(0, (3, 2)) if dashed else "-", shrinkA=0, shrinkB=0))


def canvas(height):
    fig = plt.figure(figsize=(WIDTH, height))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, WIDTH)
    ax.set_ylim(0, height)
    ax.axis("off")
    return fig, ax


def system_overview(out):
    import system_diagram

    fig = plt.figure(figsize=(system_diagram.WIDTH, system_diagram.HEIGHT - system_diagram.FLOOR))
    system_diagram.draw(fig)
    return save(fig, "system_overview", out, png=True, tight=False)


def evidence_loss_chain(out):
    fig, ax = canvas(1.25)
    stages = ["Item in the\ncorpus", "Candidate", "Selected", "In the reader's\nrequest", "Answer"]
    losses = ["retrieval\nfailure", "selection\nloss", "physical delivery\nfailure", "reader\nfailure"]
    w, h, y = 1.04, 0.46, 0.92
    xs = [0.62 + (WIDTH - 1.24) / 4 * i for i in range(len(stages))]
    for i, (x, name) in enumerate(zip(xs, stages)):
        box(ax, x, y, w, h, name)
        if i < len(stages) - 1:
            arrow(ax, (x + w / 2, y), (xs[i + 1] - w / 2, y))
            mid = (x + xs[i + 1]) / 2
            arrow(ax, (mid, y - 0.02), (mid, 0.38), dashed=True, colour=AFTER)
            ax.text(mid, 0.2, losses[i], ha="center", va="center", fontsize=6.6, color=AFTER, linespacing=1.1)
    return save(fig, "evidence_loss_chain", out)


FIGURES = (reranking, same_reader, answers_vs_support, held_back_run, latency_gpu_load, system_overview,
           evidence_loss_chain)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Draw the repository's figures.")
    parser.add_argument("--out", type=Path, default=HERE, help="folder to write the figures to")
    args = parser.parse_args(argv)
    for draw in FIGURES:
        for name in draw(args.out):
            print("wrote", args.out / name)


if __name__ == "__main__":
    main()
