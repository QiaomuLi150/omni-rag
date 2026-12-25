"""Real embeddings for a small original course (a very small workload): text units and frames through the embedding server, in E1's file format.

Reuses the E1 runner's guard (yield to other users, loopback only, fail-closed metrics, checkpoints, ledger, budget) without the 9-request canary: the batching behaviour was verified by E1a.
Needs the service owner's authorization (``--authorized-by``); the budget is a hard cap.  ``--dry-run`` uses the simulated embedder.

    python -m bench.embed_course --root data/lectures/_speech_course --out data/lectures/_speech_course/_e1 --authorized-by NAME --max-requests 4

A corpus without a verified local-fixture provenance record (``licensecheck.verify_fixture``; never decided by its name) is held to the same licence gate as E1: frames of a video the licence audit does not call
``cleared`` are never sent, and frames inside a reviewed third-party exception are not in the plan.  ``--frames-per-lecture N`` embeds an evenly spaced, de-duplicated
sample of N frames per lecture instead of all of them; ``--plan-only`` prints the exact request count and sends nothing.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench import e1_embed as e1  # noqa: E402


def is_synthetic(root: Path) -> bool:
    """A corpus skips the clearance only with a verified local-fixture provenance record (``licensecheck.verify_fixture``); its name or licence fields never count."""
    from src.lectures import licensecheck

    return licensecheck.verify_fixture(root)[0]


def frame_sanity(path: str) -> dict:
    """Numbers only (no model, nothing leaves the machine): how much of the frame carries content, and whether it survives the embedder's input size.
    ``ink``: share of pixels that differ clearly from the frame's own background (median grey); ``edges``: mean gradient magnitude; ``ink_at_embedder_size``: the same after resizing to
    the 640x360 the embedder is given, so thin writing that vanishes on downscale shows up as a ratio well below 1."""
    import numpy as np
    from PIL import Image

    im = Image.open(path).convert("L")

    def ink(img):
        a = np.asarray(img, dtype=np.float32)
        return float((np.abs(a - np.median(a)) > 40).mean()), float(np.mean(np.abs(np.diff(a, axis=1))) + np.mean(np.abs(np.diff(a, axis=0))))

    i0, e0 = ink(im)
    i1, _ = ink(im.resize(e1.IMAGE_SIZE, Image.LANCZOS))
    return {"ink": round(i0, 4), "edges": round(e0, 2), "ink_at_embedder_size": round(i1, 4), "kept_at_embedder_size": round(i1 / i0, 3) if i0 else None}


def select_frames(plan, per_lecture: int, min_ink: float = 0.01, lectures=None) -> dict:
    """Keep ``per_lecture`` frames of each lecture: first drop frames that carry almost no content (``ink`` below ``min_ink``: blank or fully dark), then repeats of identical images (the same
    content hash), then take evenly spaced frames in time.  Chosen by position and by pixel statistics only, never by what the frame shows or by the questions.  Text and other groups
    are untouched.  Returns what was kept and dropped, with the content statistics of the kept frames."""
    frames = [i for i in plan.items if i.group == "image" and (not lectures or i.lecture_id in lectures)]
    keep_ids, blank, per = set(), [], {}
    for lecture in sorted({f.lecture_id for f in frames}):
        seen, uniq = set(), []
        for f in sorted((f for f in frames if f.lecture_id == lecture), key=lambda f: f.meta_dict().get("t", 0.0)):
            if f.content_hash in seen:
                continue
            seen.add(f.content_hash)
            st = frame_sanity(f.image_paths[0])
            if st["ink"] < min_ink:
                blank.append(f.item_id)
                continue
            uniq.append((f, st))
        n = min(per_lecture, len(uniq))
        chosen = [uniq[int((k + 0.5) * len(uniq) / n)] for k in range(n)] if n else []
        keep_ids |= {f.item_id for f, _ in chosen}
        if chosen:
            inks = sorted(st["ink"] for _, st in chosen)
            kept_ratio = sorted(st["kept_at_embedder_size"] for _, st in chosen if st["kept_at_embedder_size"] is not None)
            per[lecture] = {"selected": [{"item_id": f.item_id, "t": f.meta_dict().get("t"), **st} for f, st in chosen], "ink_min_median": [inks[0], inks[len(inks) // 2]],
                            "worst_kept_at_embedder_size": kept_ratio[0] if kept_ratio else None}
    plan.items = [i for i in plan.items if i.group != "image" or i.item_id in keep_ids]
    return {"frames_kept": len(keep_ids), "frames_dropped": len(frames) - len(keep_ids), "dropped_as_blank": len(blank), "per_lecture": per_lecture, "min_ink": min_ink, "lectures": per}


def select_by_ids(plan, ids, content_hashes=None) -> dict:
    """Keep exactly the frames of a frozen selection (``frame_selection.json``); an id the plan does not contain (excluded interval, unknown frame) is an error, never skipped."""
    ids = list(ids)
    have = {i.item_id for i in plan.items if i.group == "image"}
    missing = [i for i in ids if i not in have]
    if missing:
        raise ValueError(f"{len(missing)} selected frame(s) are not in the plan (reviewed exclusion or unknown id): {missing[:3]}")
    if content_hashes:
        changed = [i.item_id for i in plan.items if i.group == "image" and i.item_id in content_hashes and i.content_hash != content_hashes[i.item_id]]
        if changed:
            raise ValueError(f"{len(changed)} frame file(s) changed since the selection was frozen: {changed[:3]}")
    plan.items = [i for i in plan.items if i.group != "image" or i.item_id in set(ids)]
    return {"frames_kept": len(ids), "frames_dropped": len(have) - len(ids), "frozen_selection": True}


def ledger_reconciliation(out: Path, max_new: int) -> dict:
    """The embedding budget is INCREMENTAL: the authorized number of NEW requests on top of what this output folder's ledger already counts.  Other ledgers on this machine are listed for
    information; they are separate folders and none of their requests counts against, or is counted by, this one."""
    ledger = e1.Ledger(Path(out) / "ledger.jsonl")
    before = ledger.used()
    others = {}
    for f in sorted((ROOT / "data" / "lectures").glob("**/ledger.jsonl")):
        if f.resolve() != ledger.path.resolve():
            others[str(f)] = e1.Ledger(f).used()
    return {"ledger": str(ledger.path), "requests_already_counted": before, "authorized_new_requests": max_new,
            "cap_after": before + max_new, "other_ledgers_not_counted_here": others,
            "not_in_any_ledger": "question embeddings sent by demo runs (bench/real_omni_demo.py, bench/mit_demo.py) go through the gateway provider and are limited by that run's own per-service budget"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--authorized-by", default="")
    ap.add_argument("--max-requests", type=int, default=4, help="fixtures only: absolute cap on this folder's ledger")
    ap.add_argument("--max-new-requests", type=int, default=-1, help="the authorized number of NEW requests, on top of this folder's ledger (required for a corpus without verified fixture provenance)")
    ap.add_argument("--frames-file", type=Path, default=None, help="a frozen frame_selection.json: embed exactly these frames")
    ap.add_argument("--embedder-gpu", type=int, default=1)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--frames-per-lecture", type=int, default=0, help="embed only this many evenly spaced frames per lecture (0 = all)")
    ap.add_argument("--lectures", default="", help="comma-separated lecture ids to embed (default: all)")
    ap.add_argument("--plan-hash", default="", help="live run on a corpus without verified fixture provenance: the hash printed by --plan-only that the owner authorized")
    ap.add_argument("--plan-only", action="store_true", help="print the exact plan and request count; send nothing")
    a = ap.parse_args(argv)
    if not (a.dry_run or a.plan_only) and not a.authorized_by.strip():
        print("refused: --authorized-by NAME is required", file=sys.stderr)
        return 2
    only = [l for l in a.lectures.split(",") if l] or None
    fixture = is_synthetic(a.root)
    if not fixture and a.max_new_requests < 0 and not a.plan_only:
        print("refused: a real corpus needs --max-new-requests N (the authorized NEW requests; the folder's earlier requests are not part of it)", file=sys.stderr)
        return 2
    baseline = e1.Ledger(a.out / "ledger.jsonl").used()
    cap = baseline + a.max_new_requests if a.max_new_requests >= 0 else a.max_requests
    plan = e1.build_plan(a.root, lectures=only, cfg=e1.PlanConfig(max_requests=cap))
    if a.frames_file:
        sel = json.loads(a.frames_file.read_text())
        try:
            sample = select_by_ids(plan, sel["frame_ids"], {f["item_id"]: f["content_hash"] for f in sel.get("frames", []) if "content_hash" in f})
        except ValueError as exc:
            print(f"refused: {exc}", file=sys.stderr)
            return 2
        if not fixture and not a.plan_only:
            from bench import demo_prep

            missing = demo_prep.supplemental_issues(a.frames_file.parent)
            if missing:
                print("refused: the supplemental human check of the exact frames is incomplete: " + "; ".join(missing), file=sys.stderr)
                return 2
    else:
        sample = select_frames(plan, a.frames_per_lecture) if a.frames_per_lecture > 0 else None
    gate = {} if fixture else e1.license_gate(a.root, plan)
    cfg = e1.GuardConfig(max_requests=cap)
    import hashlib

    def _sha_file(path):
        return hashlib.sha256(Path(path).read_bytes()).hexdigest() if Path(path).exists() else "none"

    # The hash binds what will actually be sent AFTER the review: the eligible frame ids with their image bytes (content_hash), the text inputs, the incremental cap, and the review state
    # itself (reviews.json, the licence audit, the supplemental check): any change after the owner authorized a hash makes it invalid.
    review_state = {"reviews_sha256": _sha_file(a.root / "reviews.json"), "license_audit_sha256": _sha_file(a.root / "license_audit.json"),
                    "supplemental_check_sha256": _sha_file(a.frames_file.parent / "supplemental_check.json") if a.frames_file else "none", "confirmed_exclusions_sha256": _sha_file(a.root / "confirmed_exclusions.json"), "gated_videos": sorted(gate)}
    plan_hash = hashlib.sha256(json.dumps([(i.item_id, i.group, i.content_hash) for i in plan.items if i.group in ("text", "image")] + [e1.MODEL, e1.DIM, baseline, cap, review_state]).encode()).hexdigest()[:16]
    not_final = []
    if gate:
        not_final.append("a video is not cleared by the human review: " + "; ".join(sorted(gate)))
    if not fixture and a.frames_file:
        from bench import demo_prep

        not_final += demo_prep.supplemental_issues(a.frames_file.parent)
    if not fixture and not a.frames_file:
        not_final.append("no frozen frame selection (--frames-file)")
    if a.plan_only:
        pend = [i for g in ("text", "image") for i in plan.by_group(g) if not (g == "image" and i.meta_dict().get("asset_id") in gate)]
        have = set()
        for f in ("vectors_text.npz", "vectors_image.npz"):
            if (a.out / f).exists():
                import numpy as np
                have |= set(np.load(a.out / f, allow_pickle=False)["ids"].tolist())
        todo = [i for i in pend if i.item_id not in have]
        caps = plan.config.max_items
        reqs = sum(-(-len([i for i in todo if i.group == g]) // caps[g]) for g in ("text", "image"))
        rep = {"synthetic": is_synthetic(a.root), "sample": sample, "counts": plan.counts(), "excluded_for_reviewed_exceptions": len(plan.excluded),
               "plan_hash": plan_hash, "final": not not_final, "not_final_because": not_final, "review_state": review_state,
               "frames": [{"item_id": i.item_id, "t": i.meta_dict().get("t"), "content_hash": i.content_hash} for i in plan.by_group("image")], "budget": ledger_reconciliation(a.out, a.max_new_requests if a.max_new_requests >= 0 else cap - baseline), "gated_videos": gate, "frames_gated": sum(1 for i in plan.by_group("image") if i.meta_dict().get("asset_id") in gate),
               "inputs_to_embed": {g: len([i for i in todo if i.group == g]) for g in ("text", "image")}, "requests_needed_upper_bound": reqs, "sent": 0, "inputs_if_cleared": {g: len([i for i in plan.by_group(g) if i.item_id not in have]) for g in ("text", "image")},
               "frame_requests_if_all_cleared": -(-len(plan.by_group("image")) // caps["image"])}
        print(json.dumps(rep, indent=1))
        return 0
    if not a.dry_run and not is_synthetic(a.root) and a.plan_hash != plan_hash:
        print(f"refused: --plan-hash {a.plan_hash!r} is not the hash of this plan ({plan_hash}); run --plan-only and have the owner authorize that plan", file=sys.stderr)
        return 2
    if a.dry_run:
        clock = e1._FakeClock()
        transport, env, who = e1.SimulatedEmbedder(clock=clock), e1.Env(clock=clock, sleep=clock.advance), "dry-run"
    else:
        transport, env, who = e1.HttpTransport(), e1.Env(gpu=e1.nvidia_smi_gpu(a.embedder_gpu)), a.authorized_by.strip()
    runner = e1.Runner(plan, a.out, transport, cfg, env, authorized_by=who, gate=gate)
    a.out.mkdir(parents=True, exist_ok=True)
    runner.ledger.append({"event": "authorized_increment", "baseline": baseline, "new_requests": cap - baseline, "cap": cap, "plan_hash": plan_hash, "authorized_by": who, "ts": env.clock()})
    runner.load_done()
    stop = None
    try:
        for group in ("text", "image"):                       # questions are embedded at demo time; no canary, no probes
            def open_items():
                return [i for i in plan.by_group(group) if i.item_id not in runner.vectors and i.item_id not in runner.failed and not (group == "image" and i.meta_dict().get("asset_id") in gate)]
            pending = open_items()
            while pending:
                batch = next(iter(e1.make_batches(pending, plan.config.max_items[group], plan.config.max_tokens)))
                runner.embed_batch(batch)
                pending = open_items()
    except e1.StopRun as exc:
        stop = str(exc)
    for f in a.out.glob("vectors_*.npz"):                       # the existing vector files are kept as they were before this run
        keep = f.with_suffix(".npz.before_embed_course")
        if not keep.exists():
            keep.write_bytes(f.read_bytes())
    written = e1.assemble(e1.build_plan(a.root), a.out)       # the WHOLE corpus' plan: a subset plan would rewrite the vector files with only the subset
    rep = {"written": written, "requests_used": runner.ledger.used(), "new_requests": runner.ledger.used() - baseline, "cap": cap, "stop": stop, "failed": runner.failed, "integrity": e1.integrity_report(plan, a.out), "resources": e1.resource_report(a.out)}
    (a.out / "embed_course_report.json").write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps({k: rep[k] for k in ("written", "requests_used", "new_requests", "cap", "stop", "failed")}, indent=1))
    return 0 if not stop and not runner.failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
