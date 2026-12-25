"""Build the independent review package for the 62 "relevant page delivered" cases (schema v2).

Frozen case list: docs/sdd/review/right_page_wrong_answer.csv.  Answers come from
two v0.4.9 page_qa runs and are reviewed separately (23 of the 62 differ).
The package omits the automatic grader's verdict, the model-assisted adjudication
and any preliminary AI labels, so a reviewer is not anchored by them.  Page text
is rebuilt from the ViDoRe corpus (first PAGE_CHARS characters, as the reader
sees it; the serving path may shorten it further to fit the reasoner's context).

These 62 are selected because a gold page was delivered: a reader-diagnosis set,
not a sample for retrieval recall or population accuracy.

    python -m bench.review_package --runs long_reply_1 long_reply_2
"""

from __future__ import annotations

import argparse
import csv
import glob
import html
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import bench.page_qa as pq  # noqa: E402

OUT = ROOT / "docs" / "sdd" / "review" / "package"
FROZEN = ROOT / "docs" / "sdd" / "review" / "right_page_wrong_answer.csv"
PAGE_CHARS = 2400

# Reviewer fields.  Values are validated by bench/review_labels.py.
ANSWER_FIELDS = {  # one row per (case, run)
    "answer_verdict": ["correct", "partly", "wrong", "not-assessable"],
    "numbers_correct": ["yes", "no", "n.a."],
    "row_period_identified": ["yes", "wrong-row", "wrong-year-or-period", "n.a."],
    "claims_supported": ["yes", "partly", "no"],
    "error_type": ["none", "misread-figure", "wrong-row", "wrong-year-or-period", "decimal-or-thousands-separator",
                   "unit-or-scale", "arithmetic", "comparison-logic", "incomplete", "needs-another-page",
                   "unsupported-claim", "other"],
    "answer_notes": None,
}
CASE_FIELDS = {  # one row per case
    "question_answerable": ["yes", "ambiguous", "not-answerable-from-gold", "needs-more-than-one-gold-page"],
    "reference_validity": ["valid", "wrong", "ambiguous", "incomplete"],
    "text_available": ["complete", "partial", "garbled", "absent"],  # is what is needed present in the extracted text the reader got
    "number_format": ["us-1,234.5", "eu-1.234,5", "mixed-or-unclear", "n.a."],  # separators as printed on the page image
    "unit_scale": None,  # e.g. "millions of USD", as stated on the page
    "expected_answer": None,  # one line with unit and period, written from the page image, not from the reference
    "expected_value": None,  # the main figure as plain digits with '.' as decimal point (e.g. -3215), blank if none
    "oracle_cells": None,  # lines 'row label | column/period | printed value | normalised value | unit', minimal facts to answer
    "reviewer_id": None,
    "reviewer_confidence": ["high", "medium", "low"],
    "case_notes": None,
}


def build(runs: list) -> None:
    frozen = list(csv.DictReader(open(FROZEN)))
    ids = [r["case_id"] for r in frozen]
    qs = {q["case_id"]: q for q in pq.questions()}
    results = [{json.loads(l)["case_id"]: json.loads(l) for l in open(ROOT / "bench" / "results" / run / "per_query.jsonl")} for run in runs]
    pages = {}
    for path in glob.glob(str(pq.VIDORE / "corpus/*/*/*.arrow")):
        t = pq._arrow(path).select(["corpus_id", "doc_id", "markdown", "page_number_in_doc"])
        for cid, doc, md, n in zip(*[t.column(c).to_pylist() for c in ("corpus_id", "doc_id", "markdown", "page_number_in_doc")]):
            pages[str(cid)] = {"doc": str(doc), "page": int(n), "text": md or ""}
    images = ROOT / "data" / "vidore_cache" / "images"
    if (OUT / "images").exists():
        shutil.rmtree(OUT / "images")
    (OUT / "images").mkdir(parents=True, exist_ok=True)
    for stale in ("review_sheet.csv",):
        (OUT / stale).unlink(missing_ok=True)

    answer_rows, case_rows, cards = [], [], []
    for case_id in ids:
        q = qs[case_id]
        per_run = [r[case_id] for r in results]
        gold = set(q["gold"])
        shown = list(dict.fromkeys(p for r in per_run for p in r["delivered"]))
        for g in gold & set(shown):
            src = images / f"vidore_{g}.jpg"
            if src.exists():
                shutil.copyfile(src, OUT / "images" / src.name)
        answers = [r["answer"] or f"(withheld: {r['status']})" for r in per_run]
        for i, run in enumerate(runs):
            same = i > 0 and answers[i] == answers[0]
            answer_rows.append({"case_id": case_id, "run_id": f"run_{i + 1}", "same_answer_as_run_1": "yes" if same else "",
                                **{f: "" for f in ANSWER_FIELDS}})
        facts = {"case_id": case_id, "gold_page_ids": " ".join(sorted(gold))}
        for i, r in enumerate(per_run):
            d = r["delivered"]
            facts[f"run_{i + 1}_delivered_top5"] = " ".join(d)
            facts[f"run_{i + 1}_gold_in_top5"] = "yes" if gold & set(d) else "no"
            facts[f"run_{i + 1}_gold_count_in_top5"] = len(gold & set(d))
            # the reader receives at most ONE page image: the first delivered page that has one
            facts[f"run_{i + 1}_image_given_to_reader"] = d[0] if d else ""
            facts[f"run_{i + 1}_gold_image_given_to_reader"] = "yes" if d and d[0] in gold else "no"
        facts["gold_page_over_2400_chars"] = "yes" if any(len(pages.get(g, {"text": ""})["text"]) > PAGE_CHARS for g in gold) else "no"
        case_rows.append({**facts, **{f: "" for f in CASE_FIELDS}})

        page_html = []
        for pid in shown:
            p = pages.get(pid, {"doc": "?", "page": 0, "text": ""})
            is_gold = pid in gold
            ranks = ", ".join(f"run {i + 1}: #{r['delivered'].index(pid) + 1}" for i, r in enumerate(per_run) if pid in r["delivered"])
            sent_image = [f"run {i + 1}" for i, r in enumerate(per_run) if r["delivered"] and r["delivered"][0] == pid]
            tag = (" · <b>GOLD</b> (answer page per ViDoRe)" if is_gold else "") + (f" · <b>page image sent to the reader in {', '.join(sent_image)}</b>" if sent_image else "")
            img = f'<img src="images/vidore_{pid}.jpg" loading="lazy">' if is_gold else ""
            cut = " …[cut here for the reader]" if len(p["text"]) > PAGE_CHARS else ""
            page_html.append(
                f'<details {"open" if is_gold else ""}><summary>vidore_{pid} · {html.escape(p["doc"])} · p.{p["page"]} · delivered {ranks}{tag}</summary>'
                f'<pre>{html.escape(p["text"][:PAGE_CHARS])}{cut}</pre>{img}</details>'
            )
        ans_html = "".join(
            f'<p><b>run_{i + 1}{" (identical to run_1)" if i > 0 and answers[i] == answers[0] else ""}:</b> {html.escape(a)}</p>'
            for i, a in enumerate(answers)
        )
        cards.append(
            f'<section id="{case_id}"><h2>{case_id} <small>{html.escape(" ".join(q["query_types"]))} · {html.escape(" ".join(q["content_types"]))}</small></h2>'
            f'<p class="q"><b>Question:</b> {html.escape(q["query"])}</p>'
            f'<p><b>Benchmark reference answer (may itself be wrong or incomplete):</b> {html.escape(q["reference"])}</p>'
            f'<div class="ans">{ans_html}</div>'
            f'<h3>Pages delivered to the reader ({len(shown)} distinct across the runs)</h3>{"".join(page_html)}</section>'
        )

    def write(name, rows, fields):
        with open(OUT / name, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)

    write("review_answers.csv", answer_rows, ["case_id", "run_id", "same_answer_as_run_1"] + list(ANSWER_FIELDS))
    write("review_cases.csv", case_rows, list(case_rows[0].keys()))
    (OUT / "schema.json").write_text(json.dumps({"answer_fields": ANSWER_FIELDS, "case_fields": CASE_FIELDS}, indent=1))

    def legend(fields):
        return "".join(f"<li><code>{f}</code>: {html.escape(' | '.join(v)) if v else 'free text'}</li>" for f, v in fields.items())

    (OUT / "review_cases.html").write_text(
        "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">"
        "<title>Review cases</title><style>body{font:15px/1.5 system-ui;max-width:980px;margin:2rem auto;padding:0 1rem}"
        "section{border-top:3px solid #888;margin-top:2rem;padding-top:.5rem}pre{white-space:pre-wrap;background:#f4f4f4;padding:.6rem;font-size:13px}"
        "img{max-width:100%;border:1px solid #ccc}.ans{background:#fff8e1;padding:.2rem .8rem}.q{font-size:1.05em}small{color:#666;font-weight:400}"
        "summary{cursor:pointer;margin:.4rem 0}@media(prefers-color-scheme:dark){body{background:#181818;color:#ddd}pre{background:#262626}.ans{background:#2b2616}}</style></head><body>"
        f"<h1>Independent review: {len(ids)} cases</h1>"
        "<p>Fill <code>review_answers.csv</code> (one row per case and run; where <code>same_answer_as_run_1</code> is <code>yes</code> only the run_1 row is needed) "
        "and <code>review_cases.csv</code> (one row per case).</p>"
        f"<h3>Per answer</h3><ul>{legend(ANSWER_FIELDS)}</ul><h3>Per case</h3><ul>{legend(CASE_FIELDS)}</ul>"
        "<p>The automatic grader's verdict, earlier adjudications and AI labels are not shown. Page text is what the reader saw (first 2,400 characters of each page). "
        "Gold page images are the ground truth; the reader itself got <b>one</b> page image, marked on the page that carried it.</p>"
        + "".join(cards) + "</body></html>"
    )
    (OUT / "REVIEWER_INSTRUCTIONS.md").write_text(
        "# Reviewer instructions (schema v2)\n\n"
        f"{len(ids)} questions from the ViDoRe finance set (mostly German and Italian questions about English annual reports). "
        "Open `review_cases.html`; for each case read the question, the system's two answers, and the pages. Fill `review_answers.csv` and `review_cases.csv` "
        "(allowed values in `schema.json` and in the HTML).\n\n"
        "- Judge each answer against the **gold page image**. The benchmark reference answer can be wrong, partial or ambiguous: record that in `reference_validity`; "
        "it does not decide the answer's verdict.\n"
        "- The two runs answer the same question with the same system; 23 of the 62 answers differ. Judge each separately.\n"
        "- The reader got the **extracted text** of the five pages and only the **one page image** marked in the HTML. `text_available` is about that text.\n"
        "- Do not force a result: use `not-answerable-from-gold`, `ambiguous` or `needs-more-than-one-gold-page` when that is the truth, and leave `oracle_cells` empty then.\n"
        "- `oracle_cells`: one fact per line, `row label | column or period | printed value | normalised value | unit or scale`. Copy the printed value exactly (with its separators and brackets), "
        "then the normalised number (plain digits, '.' as decimal point, minus for brackets). Only the cells needed, no neighbours.\n"
        "- Work blind: do not open `MODEL_ADJUDICATION.md`, `*_model_adjudicated.csv`, grader outputs or any AI-prepared labels before finishing. "
        "Put your id in `reviewer_id` on every case row. If a second reviewer adjudicates, they work from a fresh copy.\n"
        "- The sheets are validated and frozen (sha256 recorded) before any experiment arm is run.\n"
    )
    print(f"{len(ids)} cases, {len(answer_rows)} answer rows -> {OUT}; {len(list((OUT / 'images').glob('*.jpg')))} images")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    build(ap.parse_args().runs)
