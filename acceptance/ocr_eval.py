"""Paired evaluation of OCR off and on, on synthetic scans.  Every name and number is invented here.

    python ocr_eval.py protocol BASE_PROTOCOL OUT    write the frozen protocol from a base protocol's providers
    python ocr_eval.py score RUN_DIR                 apply the predeclared rules to a finished run

One document of ten scanned pages whose text layer holds only the page number,
one of five typed pages, built twice: with --ocr off and --ocr auto.  The same
twenty questions go to each build: ten answered only by what is written on a
scan, five that nothing answers, five answered by typed text.  The corpora are
used as ingestion registers them, so the gateway routes these questions as it
does for any page corpus: its reader is sent the top page's image, and with OCR
off the other scanned pages reach it as their page number.

The one live run (2026-12-25, commit 8038a19) measured a wider rule for ``--ocr auto``, which also read pages
whose text layer was nearly empty.  It failed its rules and the wider rule was reverted: on the current tree ``auto``
reads only pages with no text layer, so both builds index these scans alike.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ARMS = {"off": "acc_ocr_off", "auto": "acc_ocr_on"}

# (question, answer, lines written on the scanned page)
SCANNED = [
    ("Which locker holds the Marten survey kit?", "K-482", ["MARTEN SURVEY KIT", "Stored in locker K-482"]),
    ("What is the departure pier for the Curlew ferry?", "PIER 19", ["CURLEW FERRY NOTICE", "Departs from PIER 19"]),
    ("What is the batch number on the Juniper seed label?", "JS-7714", ["JUNIPER SEED LABEL", "Batch number JS-7714"]),
    ("Which room is the Plover workshop held in?", "ROOM 306", ["PLOVER WORKSHOP", "Held in ROOM 306"]),
    ("What is the gauge reading recorded for the Alder pump?", "58", ["ALDER PUMP INSPECTION", "Gauge reading: 58 bar"]),
    ("Who is the named keeper of the Bittern boathouse?", "Ondine", ["BITTERN BOATHOUSE", "Keeper: Ondine Vale"]),
    ("What is the reorder code for the Sorrel filters?", "RF-2093", ["SORREL FILTER STOCK", "Reorder code RF-2093"]),
    ("On which shelf is the Kestrel atlas kept?", "D7", ["KESTREL ATLAS", "Kept on shelf D7"]),
    ("What is the closing hour of the Linnet seed library?", "16:45", ["LINNET SEED LIBRARY", "Closes at 16:45"]),
    ("What colour is the Dunnock trail marker?", "violet", ["DUNNOCK TRAIL", "Marker colour: VIOLET"]),
]
# (question, answer, text of the typed page)
TYPED = [
    ("How many bicycles does the Heron co-op lend?", "23", "The Heron co-op lends 23 bicycles to its members each summer."),
    ("Which day is the Wagtail market held?", "Thursday", "The Wagtail market is held every Thursday beside the old mill."),
    ("What tree is planted at the Siskin memorial?", "rowan", "A rowan tree is planted at the Siskin memorial in the lower garden."),
    ("How long is the Brambling footbridge?", "41", "The Brambling footbridge is 41 metres long and was repainted in spring."),
    ("Which grain does the Pipit bakery mill itself?", "spelt", "The Pipit bakery mills its own spelt flour on the premises."),
]
# nothing in either document answers these
UNANSWERABLE = [
    "What is the telephone number of the Marten survey office?",
    "How much does a ticket for the Curlew ferry cost?",
    "In which year was the Bittern boathouse built?",
    "What is the email address of the Heron co-op secretary?",
    "Who designed the Brambling footbridge?",
]


def build_documents(folder: Path) -> None:
    """scanned.pdf (pictures of text under a page-number layer) and typed.pdf."""
    import pymupdf
    from PIL import Image, ImageDraw, ImageFont

    folder.mkdir(parents=True, exist_ok=True)
    scans = pymupdf.open()
    for number, (_, _, lines) in enumerate(SCANNED, start=1):
        image = Image.new("RGB", (1240, 900), "white")
        draw = ImageDraw.Draw(image)
        for row, line in enumerate(lines):
            draw.text((90, 180 + 150 * row), line, fill="black", font=ImageFont.load_default(size=64))
        picture = folder.parent / f"ocr_eval_scan_{number:02d}.png"
        image.save(picture)
        page = scans.new_page(width=620, height=450)
        page.insert_image(page.rect, filename=str(picture))
        page.insert_text((300, 438), str(number) if number % 2 else f"Page {number}", fontsize=9)
    scans.save(str(folder / "scanned.pdf"))
    typed = pymupdf.open()
    for _, _, text in TYPED:
        typed.new_page(width=620, height=450).insert_textbox(pymupdf.Rect(50, 60, 570, 300), text, fontsize=13)
    typed.save(str(folder / "typed.pdf"))


def questions():
    """[(id, group, question, answer or None)] in the order asked."""
    rows = [(f"S{i:02d}", "scanned", q, a) for i, (q, a, _) in enumerate(SCANNED, 1)]
    rows += [(f"U{i:02d}", "unanswerable", q, None) for i, q in enumerate(UNANSWERABLE, 1)]
    rows += [(f"T{i:02d}", "typed", q, a) for i, (q, a, _) in enumerate(TYPED, 1)]
    return rows


def make_protocol(base: dict, build_embedding_calls: int) -> dict:
    cases = []
    for name, group, question, answer in questions():
        for arm, corpus in ARMS.items():
            case = {"id": f"{name}_{arm}", "phase": "A", "corpus_scope": corpus, "query": question,
                    # one answering call at most: the text reader or the vision reader, as the gateway routes it
                    # The gateway may embed a question twice, or not at all when it has just embedded it.
                    "ceilings": {"embedding": 2, "reranker": 2, "reader": 1, "vision": 1},
                    "required": {"reranker": 1}, "abstain": answer is None}
            if answer is not None:
                case["answer"] = rf"(?i)(?<![0-9A-Za-z]){re.escape(answer)}(?![0-9A-Za-z])"
            cases.append(case)
    return {
        "protocol": "omni-rag-ocr-paired/v1", "release_commit": base["release_commit"], "gateway_port": base["gateway_port"],
        "providers": base["providers"], "vector_store": base["vector_store"], "paired_requests": True,
        "index": {
            "corpora": [{"name": corpus, "kind": "pages", "folder": "ocr_eval", "ocr": arm} for arm, corpus in ARMS.items()],
            "build_ceilings": {"embedding": build_embedding_calls},
            "changes": [],  # the corpora as ingestion registers them: the product's own route for a page corpus
            "media_dirs": [f"data/corpora/{corpus}" for corpus in ARMS.values()],
        },
        "cases": cases,
        "rules": {"scanned_correct_on_at_least": 8, "unanswerable_declined_on": 5, "typed_regressions": 0,
                  "new_unsupported_answers": 0, "boundary_violations": 0},
    }


def score(run: Path) -> dict:
    summary = json.loads((run / "summary.json").read_text())
    results = {r["id"]: r for r in summary["results"]}
    rows, violations = {}, []
    for name, group, _, answer in questions():
        for arm in ARMS:
            case = f"{name}_{arm}"
            if case not in results:
                violations.append(f"{case}: not run")
                continue
            reply = json.loads((run / f"response_{case}.json").read_text())
            checks = results[case]["model"]
            declined = reply.get("abstained") is True
            correct = not declined and checks.get("answer_matches", False)
            evidence = {str(e.get("candidate_id")): e for e in reply.get("evidence") or []}
            records = {key: (e.get("metadata") or {}).get("reader_delivery") for key, e in evidence.items()}
            for citation in reply.get("citations") or []:
                cited = str(citation.get("candidate_id"))
                if cited not in evidence or (records[cited] or {}).get("status") == "WITHHELD":
                    violations.append(f"{case}: cites {cited}, which was not delivered")
            if not results[case]["passed"]:
                violations.append(f"{case}: gates {[k for k, v in results[case]['gates'].items() if not v]}")
            telemetry = reply.get("telemetry") or {}
            rows[case] = {
                "group": group, "declined": declined, "correct": correct,
                "unsupported": not declined and (answer is None or not correct),
                "route": reply.get("route"), "evidence": list(evidence),
                "delivery": {key: telemetry[key] for key in (
                    "reader_partial_count", "reader_truncated_count", "reader_withheld_count",
                    "reader_image_handoff_count") if key in telemetry},
                "attempts": results[case]["attempts"],
            }

    def count(arm, group, key):
        return sum(1 for case, row in rows.items() if case.endswith(f"_{arm}") and row["group"] == group and row[key])

    regressions = [n for n, g, _, _ in questions() if g == "typed"
                   and rows.get(f"{n}_off", {}).get("correct") and not rows.get(f"{n}_auto", {}).get("correct")]
    new_unsupported = [n for n, _, _, _ in questions()
                       if rows.get(f"{n}_auto", {}).get("unsupported") and not rows.get(f"{n}_off", {}).get("unsupported")]
    measured = {
        "scanned_correct": {arm: count(arm, "scanned", "correct") for arm in ARMS},
        "unanswerable_declined": {arm: count(arm, "unanswerable", "declined") for arm in ARMS},
        "typed_correct": {arm: count(arm, "typed", "correct") for arm in ARMS},
        "typed_regressions": regressions, "new_unsupported_answers": new_unsupported, "boundary_violations": violations,
    }
    passed = (measured["scanned_correct"]["auto"] >= 8 and measured["unanswerable_declined"]["auto"] == 5
              and not regressions and not new_unsupported and not violations)
    return {"verdict": "PASS" if passed else "FAIL", **measured, "model_attempts": summary["model_attempts"],
            "ingest_seconds": summary["build"].get("seconds"), "cases": rows}


def main() -> int:
    if len(sys.argv) == 4 and sys.argv[1] == "protocol":
        base = json.loads(Path(sys.argv[2]).read_text())
        Path(sys.argv[3]).write_text(json.dumps(make_protocol(base, BUILD_EMBEDDING_CALLS), indent=1) + "\n")
        return 0
    if len(sys.argv) == 3 and sys.argv[1] == "score":
        report = score(Path(sys.argv[2]))
        (Path(sys.argv[2]) / "ocr_score.json").write_text(json.dumps(report, indent=1) + "\n")
        print(json.dumps({k: v for k, v in report.items() if k != "cases"}, indent=1))
        return 0 if report["verdict"] == "PASS" else 1
    print(__doc__, file=sys.stderr)
    return 2


BUILD_EMBEDDING_CALLS = 4  # both builds together, at the ingestion tool's default batch size

if __name__ == "__main__":
    sys.exit(main())
