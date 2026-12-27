"""Draw the charts of the article and its companions from ../data/exhibits.json.

    python docs/article/figures/make_figures.py

Standard library only.  The numbers are read, not typed here: change exhibits.json and run this again.
"""

import json
from pathlib import Path
from xml.sax.saxutils import escape

HERE = Path(__file__).resolve().parent
EXHIBITS = json.loads((HERE.parent / "data" / "exhibits.json").read_text(encoding="utf-8"))

# Two series in every figure, always in this order: blue the first, orange the second.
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


def answers_vs_support():
    rows = EXHIBITS["public_datasets"]["rows"]
    width, height = 760, 120 + 34 * len(rows)
    x0, full, top = 200, 400, 92
    bottom = top + 34 * len(rows)
    body = [text(20, 28, "A correct answer is not always a supported one", 15, weight="600"),
            text(20, 47, "Public datasets, earlier build, reranked configuration, judged by an AI and not by people",
                 12, MUTED),
            legend(20, 72, [(WITHOUT, "Correct, all support delivered"), (WITH, "Correct, support missing")])]
    for share in (0, 50, 100):
        x = x0 + full * share / 100
        body.append(f'<line x1="{x:g}" y1="{top}" x2="{x:g}" y2="{bottom}" '
                    f'stroke="{BASE if share == 0 else GRID}" stroke-width="1"/>')
        body.append(text(x, bottom + 16, f"{share}%", 11, MUTED, "middle"))
    for index, row in enumerate(rows):
        y = top + 10 + 34 * index
        supported, missing = row["correct_and_supported"], row["correct"] - row["correct_and_supported"]
        body.append(text(x0 - 10, y + BAR - 3, f"{row['name']}, n={row['n']}", 12, INK, "end"))
        first = full * supported / row["n"]
        second = full * missing / row["n"]
        if missing:
            body.append(f'<rect x="{x0}" y="{y}" width="{first:g}" height="{BAR}" fill="{WITHOUT}"/>')
            body.append(bar(x0 + first + 2, y, second - 2, WITH))
        else:
            body.append(bar(x0, y, first, WITHOUT))
        note = f"{row['correct']} correct" + (f", {supported} supported" if missing else "")
        body.append(text(x0 + first + second + 6, y + BAR - 3, note, 11.5))
    description = "; ".join(f"{r['name']}: {r['correct']} of {r['n']} correct, {r['correct_and_supported']} of them "
                            f"with all support delivered" for r in rows) + "."
    return document(width, height, "Correct answers and delivered support, by dataset", description, "\n".join(body))


def paired(rows, title, note, names, keys, scale, ticks, label, describe):
    """Two bars to a row, blue first and orange second, on one shared axis."""
    step = 2 * BAR + 20
    width, height = 760, 122 + step * len(rows)
    x0, full, top = 236, 420, 90
    bottom = top + step * len(rows)
    body = [text(20, 28, title, 15, weight="600"), text(20, 47, note, 12, MUTED),
            legend(20, 72, [(WITHOUT, names[0]), (WITH, names[1])])]
    for value, shown in ticks:
        x = x0 + full * value / scale
        body.append(f'<line x1="{x:g}" y1="{top}" x2="{x:g}" y2="{bottom}" '
                    f'stroke="{BASE if value == 0 else GRID}" stroke-width="1"/>')
        body.append(text(x, bottom + 16, shown, 11, MUTED, "middle"))
    for index, row in enumerate(rows):
        y = top + 8 + step * index
        body.append(text(x0 - 10, y + BAR + 4, f"{row['name']}, n={row['n']}", 12, INK, "end"))
        for offset, (key, colour) in enumerate(zip(keys, (WITHOUT, WITH))):
            value, at = label(row, key)
            length = full * at / scale
            line = y + offset * (BAR + 2)
            body.append(bar(x0, line, length, colour))
            body.append(text(x0 + length + 6, line + BAR - 3, value, 11.5))
    return document(width, height, title, "; ".join(describe(row) for row in rows) + ".", "\n".join(body))


def held_back_run():
    data = EXHIBITS["held_back_run"]
    return paired(
        data["rows"], "Held-back cases: evidence delivery rose, plain correctness barely moved",
        f"{data['cases_per_build']} cases in each build, one reply each; the final build still failed its "
        f"qualification ({data['thresholds']['passed']} of {data['thresholds']['of']} thresholds)",
        ("Earlier build", "Final build"), ("baseline", "final"), 1.0, ((0, "0%"), (0.5, "50%"), (1.0, "100%")),
        lambda row, key: (f"{row[key]}/{row['n']}", row[key] / row["n"]),
        lambda row: f"{row['name']}: {row['baseline']} then {row['final']} of {row['n']}")


def latency_gpu_load():
    data = EXHIBITS["latency_gpu_load"]
    return paired(
        data["rows"], "The same questions with the shared GPU busy and free",
        "Median seconds, final build, caches off, one request at a time; not a planned comparison",
        ("Another job on the GPU", "GPU free"), ("busy_ms", "free_ms"), 32000,
        ((0, "0 s"), (10000, "10 s"), (20000, "20 s"), (30000, "30 s")),
        lambda row, key: (f"{row[key] / 1000:.1f} s", row[key]),
        lambda row: f"{row['name']}: {row['busy_ms'] / 1000:.1f} s busy, {row['free_ms'] / 1000:.1f} s free")


if __name__ == "__main__":
    for filename, draw in (("reranking_representation.svg", reranking), ("same_reader_tradeoff.svg", same_reader),
                           ("answers_vs_support.svg", answers_vs_support), ("held_back_run.svg", held_back_run),
                           ("latency_gpu_load.svg", latency_gpu_load)):
        (HERE / filename).write_text(draw(), encoding="utf-8")
        print("wrote", filename)
