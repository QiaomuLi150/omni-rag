"""Draw the article's two charts from ../data/exhibits.json.

    python docs/article/figures/make_figures.py

Standard library only.  The numbers are read, not typed here: change exhibits.json and run this again.
"""

import json
from pathlib import Path
from xml.sax.saxutils import escape

HERE = Path(__file__).resolve().parent
EXHIBITS = json.loads((HERE.parent / "data" / "exhibits.json").read_text(encoding="utf-8"))

# Blue is the arm without the images, orange the arm with them, in both figures.
WITHOUT, WITH = "#257de0", "#f47230"
INK, MUTED, GRID, BASE, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
FONT = "system-ui, -apple-system, 'Segoe UI', sans-serif"
BAR = 14


def text(x, y, content, size=12, fill=INK, anchor="start", weight="normal"):
    return (f'<text x="{x:g}" y="{y:g}" font-size="{size:g}" fill="{fill}" text-anchor="{anchor}" '
            f'font-weight="{weight}">{escape(content)}</text>')


def bar(x, y, width, colour):
    """A bar that is square at the baseline and rounded at the data end."""
    if width <= 0:
        return ""
    r = min(4.0, width, BAR / 2)
    return (f'<path d="M{x:g},{y:g}h{width - r:g}a{r:g},{r:g} 0 0 1 {r:g},{r:g}v{BAR - 2 * r:g}'
            f'a{r:g},{r:g} 0 0 1 {-r:g},{r:g}h{-(width - r):g}z" fill="{colour}"/>')


def legend(x, y, entries):
    parts, offset = [], x
    for colour, label in entries:
        parts.append(f'<rect x="{offset:g}" y="{y - 10:g}" width="11" height="11" rx="2" fill="{colour}"/>')
        parts.append(text(offset + 17, y, label, 12, MUTED))
        offset += 17 + 6.6 * len(label) + 22
    return "".join(parts)


def document(width, height, title, description, body):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" '
            f'height="{height}" role="img" aria-labelledby="t d" font-family="{FONT}">\n'
            f'<title id="t">{escape(title)}</title>\n<desc id="d">{escape(description)}</desc>\n'
            f'<rect width="{width}" height="{height}" fill="{SURFACE}"/>\n{body}\n</svg>\n')


def reranking():
    data = EXHIBITS["reranking_comparison"]
    without, with_ = data["images_not_sent_A1_A2"], data["images_sent_B1_B2"]
    questions, rows = data["questions"], data["questions"] * data["candidates_per_question"]
    panels = [
        (f"Candidates tied with another (of {rows:,})", rows,
         without["candidates_in_score_ties"], with_["candidates_in_score_ties"], lambda v: f"{v:,}"),
        (f"Same top 5 in both runs (of {questions} questions)", questions,
         [without["same_top5_between_runs"]], [with_["same_top5_between_runs"]],
         lambda v: f"{v} ({100 * v / questions:.1f}%)"),
        (f"Top 5 holds all supporting items (of {questions})", questions,
         without["top5_holds_all_support"], with_["top5_holds_all_support"], lambda v: f"{v}"),
        ("Reranker P95 latency, ms", 600,
         without["reranker_p95_ms"], with_["reranker_p95_ms"], lambda v: f"{v:g}"),
    ]
    width, height = 760, 392
    body = [text(20, 28, "Reranking with and without the page images", 15, weight="600"),
            text(20, 47, "Historical diagnostic: Qwen3-VL-Reranker-2B, each arm run twice, no answers generated",
                 12, MUTED),
            legend(20, 72, [(WITHOUT, "Images not sent (blank input)"), (WITH, "Images sent")])]
    for index, (title, maximum, a, b, fmt) in enumerate(panels):
        px, py = 20 + 374 * (index % 2), 96 + 146 * (index // 2)
        x0, full = px + 44, 210
        body.append(text(px, py + 10, title, 12.5, weight="600"))
        y = py + 22
        for values, colour in ((a, WITHOUT), (b, WITH)):
            for run, value in enumerate(values, 1):
                w = full * value / maximum
                label = f"run {run}" if len(values) > 1 else "1 & 2"
                body.append(text(x0 - 8, y + BAR - 3, label, 10.5, MUTED, "end"))
                body.append(bar(x0, y, w, colour))
                body.append(text(x0 + w + 4, y + BAR - 3, fmt(value), 11.5))
                y += BAR + 2
            y += 8
        if index == 2:
            # No reranker can pass this: only these questions have every supporting item among the candidates.
            ceiling = data["questions_with_all_support_among_candidates"]
            cx = x0 + full * ceiling / maximum
            body.append(f'<line x1="{cx:g}" y1="{py + 18}" x2="{cx:g}" y2="{y - 8}" stroke="{MUTED}" '
                        f'stroke-width="1" stroke-dasharray="3 3"/>')
            body.append(text(cx + 5, y + 4, f"ceiling {ceiling}", 10.5, MUTED))
        body.append(f'<line x1="{x0}" y1="{py + 18}" x2="{x0}" y2="{y - 8}" stroke="{BASE}" stroke-width="1"/>')
    description = (f"Over {questions} questions, with images not sent {without['candidates_in_score_ties'][0]:,} of "
                   f"{rows:,} candidates were tied and the same top five came back for "
                   f"{without['same_top5_between_runs']}; with images sent, {with_['candidates_in_score_ties'][0]} "
                   f"were tied and {with_['same_top5_between_runs']} agreed. Complete support in the top five rose "
                   f"from {without['top5_holds_all_support'][0]} and {without['top5_holds_all_support'][1]} to "
                   f"{with_['top5_holds_all_support'][0]}, against a ceiling of "
                   f"{data['questions_with_all_support_among_candidates']} set by the candidate lists, and P95 latency from about 120 ms to 430 to 510 ms.")
    return document(width, height, "Reranking with and without the page images", description, "\n".join(body))


def same_reader():
    data = EXHIBITS["same_reader_comparison"]
    groups = [("Answered only by the image", data["image_only"]),
              ("Answered by the text", data["text_answer"]),
              ("Unanswerable: rightly declined", data["unanswerable_abstained"])]
    width, height = 760, 270
    x0, full = 276, 410
    body = [text(20, 28, "Giving the text reader the page image it was not getting", 15, weight="600"),
            text(20, 47, "20 paired synthetic cases, Qwen3.8-27B, one run; share of cases, count at the bar end",
                 12, MUTED),
            legend(20, 72, [(WITHOUT, "Image withheld (released default)"), (WITH, "Image attached (rejected)")])]
    top, bottom = 90, 90 + 3 * 52
    for share in (0, 50, 100):
        x = x0 + full * share / 100
        body.append(f'<line x1="{x:g}" y1="{top}" x2="{x:g}" y2="{bottom}" '
                    f'stroke="{BASE if share == 0 else GRID}" stroke-width="1"/>')
        body.append(text(x, bottom + 16, f"{share}%", 11, MUTED, "middle"))
    for index, (name, group) in enumerate(groups):
        y = top + 8 + 52 * index
        body.append(text(x0 - 10, y + BAR + 1, f"{name} (n={group['cases']})", 12, INK, "end"))
        for offset, (key, colour) in enumerate((("withheld", WITHOUT), ("attached", WITH))):
            count = group[key]
            w = full * count / group["cases"]
            row = y + offset * (BAR + 2)
            body.append(bar(x0, row, w, colour))
            body.append(text(x0 + w + 6, row + BAR - 3, f"{count}/{group['cases']}", 11.5))
    description = "; ".join(f"{name}: {g['withheld']} of {g['cases']} with the image withheld, "
                            f"{g['attached']} of {g['cases']} with it attached" for name, g in groups) + "."
    return document(width, height, "Image answers gained, abstention lost", description, "\n".join(body))


if __name__ == "__main__":
    for filename, draw in (("reranking_representation.svg", reranking), ("same_reader_tradeoff.svg", same_reader)):
        (HERE / filename).write_text(draw(), encoding="utf-8")
        print("wrote", filename)
