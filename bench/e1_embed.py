"""E1 runner: embed the units of the lecture corpus through the embedding service, with every safeguard testable offline.

**Two phases inside one request budget (110, one ledger).**

* **E1a, the compatibility canary** (``canary``, about 9 requests): a text batch at the cap (real units from cleared assets, the heaviest the plan would send), the
  same batch shuffled, one item alone, and a mid-size subset; the same for images (synthetic 640 x 360 boards, so no video frame is needed); one multi-image input.
  It verifies independent vectors, order consistency, exact id mapping, 2,048 dimensions and that the cap size is accepted, and it stops at the first failure.
  Its result (``e1a_result.json``) names the verified caps and carries the sentinels E1b uses.
* **E1b, bulk embedding** (``bulk``): refuses to start without a passing E1a for *this* plan and the sha256 of that result (the owner has seen it).  Every text
  batch (and every third image batch, and always the last) carries one **sentinel**, an input whose vector E1a measured: a cosine below 0.99 stops the run and
  quarantines every batch stored since the last passing sentinel, so a fault that appears after the canary cannot hide.  Frames derived from a video are embedded
  only when the licence audit says that video is ``cleared`` by a human review (``reviews.json``); frames inside a reviewed third-party exception are removed
  from the plan.

Nothing here runs unless ``canary``, ``bulk`` or ``smoke`` is given ``--authorized-by NAME`` *and* the hash of the plan the owner approved.  The default
transport talks to the embedding server on loopback; tests and ``dry-run`` use :class:`SimulatedEmbedder`, which needs no server and no GPU.

What the run guarantees (each point is a unit test):

* **One request budget, cumulative.**  Every HTTP attempt (batch, retry, canary, probe, live smoke test) is one line of ``ledger.jsonl``;
  the cap (110) counts the ledger, so a smoke test, a resumed run and retries all draw on the same budget and a request that would exceed it
  is never sent.
* **Exact source-id mapping.**  A batch carries item ids; the response is accepted only if it holds exactly one entry per item with unique
  ``index`` values 0..n-1 and each embedding is 2,048 finite floats; vectors are matched to ids by ``index``.  A *canary* then re-sends one
  middle item of the canary text batch and of the canary image batch alone and compares: a server that reorders silently or lets batch mates
  influence a vector fails the canary and the run stops.
* **Adaptive batch limits.**  Items per request and estimated tokens per request start at the configured caps; a rejected or slow batch is
  split (halved), a long run of fast successes lets the limit grow back, never past the caps; a split that the remaining budget cannot
  pay for stops the run instead of exceeding it.
* **Checkpointing.**  Each accepted batch is written (``batches/<id>.npz`` with its sha256 in the ledger) before the next request; a rerun
  skips ids already stored and verified.
* **Retry accounting.**  Transient failures (timeout, connection, HTTP 5xx) are retried at most ``max_attempts`` per batch with backoff, each
  attempt a ledger line; HTTP 4xx and integrity failures split the batch instead; a single item that fails is recorded in ``failed.jsonl``.
* **No contention.**  One request in flight (a file lock keeps two runners out); before each request the embedder's queue is read
  (running and waiting requests: the same server answers the production gateway's queries) and the run *yields* while it is busy, stopping
  if it stays busy; host load and GPU memory are checked; at least half of the wall time is idle; unreadable metrics stop the run
  (fail closed) unless explicitly allowed.  Stops: two consecutive errors, two consecutive slow requests, budget, window.

Writes only under ``--out``; never touches Qdrant, the gateway, other model services, or any file outside the output folder.

    python -m bench.e1_embed plan    --root data/lectures/ocw_6006_s2020 --out data/lectures/ocw_6006_s2020/_e1
    python -m bench.e1_embed dry-run --root ... --out /tmp/e1_dry          # both phases against the simulated embedder
    python -m bench.e1_embed canary  --root ... --out ... --authorized-by NAME --e1a-hash <hash>                        # E1a
    python -m bench.e1_embed bulk    --root ... --out ... --authorized-by NAME --plan-hash <hash> --e1a-result <sha256>  # E1b
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import dataclasses
import hashlib
import json
import math
import os
import random
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):      # these tools run on a shared host: no numpy thread storm (set before numpy is imported)
    os.environ.setdefault(_var, os.environ.get("MMR_CV_THREADS", "2"))

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench import vllm_probe  # noqa: E402
from src.lectures import licensecheck  # noqa: E402
from src.lectures.schema import Kind, Unit  # noqa: E402

DIM = 2048
MODEL = "Qwen/Qwen3-VL-Embedding-2B"
ENDPOINT = "http://127.0.0.1:8001"
DOC_INSTRUCTION = "Represent the user's input."                      # what the ingester uses for documents (scripts/ingest_corpus.py)
QUERY_INSTRUCTION = "Find a lecture segment, board image or notes section that answers the given question."
MAX_TOTAL_REQUESTS = 110
EQUATION_MARKS = ("=", "≤", "≥", "O(", "Θ", "←", "→", "∈", "∑", "Σ")
IMAGE_TOKENS = 230                                                   # 640 x 360 at 32 px patches plus special tokens (SDD 9.3)
TEXT_OVERHEAD_TOKENS = 30
IMAGE_SIZE = (640, 360)
VISUAL_GROUPS = ("image", "probe2", "probe4")                        # derived from a video: gated on the human licence review
E1A_REQUESTS = 9                                                     # text 4 (batch, single, shuffled, subset) + image 4 + one multi-image input
E1A_MAX_REQUESTS = 14                                                # E1a's own ceiling (a refused cap size and a retry may add a few); the 110 is the real cap
SENTINEL_EVERY = {"text": 1, "query": 1, "image": 3}                 # a sentinel rides in every Nth batch of the group (and always in the last)
E1A_SEED = "e1a-v1"


class StopRun(RuntimeError):
    """A stop rule fired; the reason is the message.  Everything stored so far stays valid and a later run resumes."""


# ---------------------------------------------------------------------------
# items and plan
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Item:
    item_id: str
    group: str                      # text | image | query | probe2 | probe4
    lecture_id: str
    text: Optional[str] = None
    image_paths: Tuple[str, ...] = ()   # absolute paths
    instruction: str = DOC_INSTRUCTION
    est_tokens: int = 0
    content_hash: str = ""
    meta: Tuple[Tuple[str, Any], ...] = ()

    def meta_dict(self) -> Dict[str, Any]:
        return dict(self.meta)


def _tokens_text(text: str) -> int:
    return int(math.ceil(len(text) / 2.8)) + TEXT_OVERHEAD_TOKENS


def _file_sha(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _hash(*parts: Any) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()


@dataclass
class PlanConfig:
    max_items: Dict[str, int] = field(default_factory=lambda: {"text": 32, "image": 16, "query": 16, "probe2": 8, "probe4": 8})
    max_tokens: int = 6000
    probe_inputs: int = 6
    probe_lecture_suffix: str = "_l15"
    max_requests: int = MAX_TOTAL_REQUESTS
    canary_items: Dict[str, int] = field(default_factory=lambda: {"text": 32, "image": 16})      # the cap-size canary batches
    canary_subset: Dict[str, int] = field(default_factory=lambda: {"text": 8, "image": 4})       # the mid-size resend
    sentinel_every: Dict[str, int] = field(default_factory=lambda: dict(SENTINEL_EVERY))


@dataclass
class Plan:
    items: List[Item]
    config: PlanConfig
    root: str
    plan_hash: str = ""
    e1a_hash: str = ""                                          # what E1a verifies (the canary inputs and settings): it does not change when frames leave the plan
    canary_text: List[str] = field(default_factory=list)      # ids of the plan's own text units that E1a sends as its cap-size batch (their vectors are reused)
    excluded: List[Dict[str, Any]] = field(default_factory=list)   # frames removed for a reviewed third-party exception (id, reason)

    def by_group(self, group: str) -> List[Item]:
        return [i for i in self.items if i.group == group]

    def counts(self) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for i in self.items:
            out[i.group] = out.get(i.group, 0) + 1
        return out

    def bulk_items(self, group: str) -> List[Item]:
        """The group's items E1b still has to send: E1a's text canary batch is already embedded."""
        skip = set(self.canary_text) if group == "text" else set()
        return [i for i in self.by_group(group) if i.item_id not in skip]

    def effective_cap(self, group: str) -> int:
        """Items per request E1b will use if E1a is accepted at its planned size: a size E1a verified is the largest the bulk run sends (text and queries share the text
        canary's size, which the token cap can make smaller than the item cap)."""
        cap = self.config.max_items[group]
        if group in ("text", "query") and self.canary_text:
            return min(cap, len(self.canary_text))
        if group == "image":
            return min(cap, self.config.canary_items["image"])
        return cap

    def projected_requests(self) -> Dict[str, Any]:
        """Requests at the configured caps, sentinels included: E1a, then each E1b group; retries are extra and come out of the spare budget."""
        per = {g: len(simulate_batches(self.bulk_items(g), self.effective_cap(g), self.config.max_tokens, self.config.sentinel_every.get(g, 0))) for g in self.counts()}
        total = E1A_REQUESTS + sum(per.values())
        return {"e1a": E1A_REQUESTS, "e1b_per_group": per, "e1b": sum(per.values()), "total": total, "cap": self.config.max_requests,
                "spare_for_retries_and_smoke": self.config.max_requests - total}


def make_batches(items: Sequence[Item], max_items: int, max_tokens: int) -> Iterable[List[Item]]:
    batch: List[Item] = []
    tokens = 0
    for it in items:
        if batch and (len(batch) >= max_items or tokens + it.est_tokens > max_tokens):
            yield batch
            batch, tokens = [], 0
        batch.append(it)
        tokens += it.est_tokens
    if batch:
        yield batch


SENTINEL_TOKENS = {"text": 60, "image": IMAGE_TOKENS + TEXT_OVERHEAD_TOKENS}


def next_batch(pending: Sequence[Item], limit: int, max_tokens: int, counter: int, every: int) -> Tuple[List[Item], bool]:
    """The next batch and whether it carries a sentinel: every ``every``-th batch of a group, and always the last one (so no stretch of batches ends unverified).
    A sentinel takes one slot and its tokens, so a sentinel batch holds one item fewer."""
    if not pending:
        return [], False
    kind = "image" if pending[0].group == "image" else "text"
    use = bool(every) and limit >= 3 and (counter % every == 0 or len(pending) <= limit)       # scheduled, or this would be the group's last batch
    if use:
        return next(iter(make_batches(pending, max(1, limit - 1), max_tokens - SENTINEL_TOKENS[kind]))), True
    return next(iter(make_batches(pending, limit, max_tokens))), False


def simulate_batches(items: Sequence[Item], limit: int, max_tokens: int, every: int, counter: int = 0) -> List[Tuple[List[Item], bool]]:
    out: List[Tuple[List[Item], bool]] = []
    rest = list(items)
    while rest:
        batch, use = next_batch(rest, limit, max_tokens, counter, every)
        if not batch:
            break
        out.append((batch, use))
        rest = rest[len(batch):]
        counter += 1
    return out


def _query_texts(notes: Unit) -> List[Tuple[str, str]]:
    """(kind, text) queries written from one notes section: its title, and its first line that looks like something written on a board."""
    out = [("title", notes.section_title or "")]
    for line in (notes.text or "").splitlines():
        line = line.strip().lstrip("•–-").strip()
        if 6 <= len(line) <= 120 and any(m in line for m in EQUATION_MARKS):
            out.append(("board", line))
            break
    return [(k, t) for k, t in out if t.strip()]


def pick_canary_text(items: Sequence[Item], n: int, max_tokens: int) -> List[str]:
    """The text canary batch: the plan's longest unit plus units taken in hash order (a stable mix of transcript windows and notes sections from every lecture),
    up to ``n`` items and ``max_tokens`` estimated tokens: the heaviest request E1b would send, so the cap size is tested on realistic content."""
    ordered = sorted(items, key=lambda i: hashlib.sha256(f"{E1A_SEED}:{i.item_id}".encode()).hexdigest())
    longest = max(items, key=lambda i: (i.est_tokens, i.item_id), default=None)
    if longest is None:
        return []
    chosen, tokens = [longest], longest.est_tokens
    for it in ordered:
        if len(chosen) >= n:
            break
        if it is not longest and tokens + it.est_tokens <= max_tokens:
            chosen.append(it)
            tokens += it.est_tokens
    return [i.item_id for i in sorted(chosen, key=lambda i: hashlib.sha256(f"{E1A_SEED}:order:{i.item_id}".encode()).hexdigest())]


def build_plan(root: Path, lectures: Optional[Sequence[str]] = None, cfg: Optional[PlanConfig] = None, reviews: Optional[Dict[str, Dict[str, Any]]] = None) -> Plan:
    """The exact list of inputs, read from the CPU ingestion output (``_derived/<lecture>/units.jsonl``); nothing is read from a server.

    ``reviews`` (default: ``<root>/reviews.json``) are the human video reviews: a keyframe inside a time range a reviewer marked as a third-party exception is left
    out of the plan (and listed in ``plan.excluded``), so such frames are never embedded."""
    cfg = cfg or PlanConfig()
    root = Path(root)
    reviews = licensecheck.load_reviews(root / "reviews.json") if reviews is None else reviews
    confirmed = licensecheck.load_confirmed_exclusions(root)
    items: List[Item] = []
    excluded: List[Dict[str, Any]] = []
    frames_by_lecture: Dict[str, List[Item]] = {}
    for units_file in sorted((root / "_derived").glob("*/units.jsonl")):
        lecture = units_file.parent.name
        if lectures and lecture not in lectures:
            continue
        units = [Unit.from_payload(json.loads(l)) for l in units_file.read_text().splitlines() if l.strip()]
        for u in units:
            if u.kind in (Kind.TRANSCRIPT_WINDOW, Kind.NOTES_SECTION):
                text = u.searchable_text
                items.append(Item(u.item_id, "text", lecture, text=text, est_tokens=_tokens_text(text), content_hash=_hash("text", DOC_INSTRUCTION, text),
                                  meta=(("kind", u.kind.value),)))
            elif u.kind == Kind.KEYFRAME:
                asset = next((a for a in u.asset_ids if a.endswith(":video")), u.asset_ids[0] if u.asset_ids else "")
                hit = licensecheck.in_exception(reviews, asset, u.start_timestamp, u.end_timestamp)
                if not hit:
                    hit = next((why + " (confirmed exclusion)" for a0, b0, why in confirmed.get(asset, []) if u.start_timestamp < b0 and u.end_timestamp > a0), None)
                if hit:
                    excluded.append({"item_id": u.item_id, "asset_id": asset, "t0": u.start_timestamp, "t1": u.end_timestamp, "reason": hit})
                    continue
                path = str((root / u.image_path).resolve())
                it = Item(u.item_id, "image", lecture, image_paths=(path,), est_tokens=IMAGE_TOKENS + TEXT_OVERHEAD_TOKENS, content_hash=_hash("image", DOC_INSTRUCTION, _file_sha(path)),
                          meta=(("t", u.start_timestamp), ("asset_id", asset)))
                items.append(it)
                frames_by_lecture.setdefault(lecture, []).append(it)
        for u in units:
            if u.kind == Kind.NOTES_SECTION and u.covered_spans:      # an anchor the alignment never placed has no weak label: no query
                for qkind, qtext in _query_texts(u):
                    items.append(Item(f"q:{qkind}:{u.item_id}", "query", lecture, text=qtext, instruction=QUERY_INSTRUCTION, est_tokens=_tokens_text(qtext) + 12,
                                      content_hash=_hash("query", QUERY_INSTRUCTION, qtext),
                                      meta=(("notes_id", u.item_id), ("qkind", qkind), ("spans", [list(map(float, s)) for s in u.covered_spans]))))
    # multi-image probes: several frames of one lecture in one input (does the server accept it; is the vector near the mean of the single-image vectors?)
    probe_lecture = next((l for l in sorted(frames_by_lecture) if l.endswith(cfg.probe_lecture_suffix)), next(iter(sorted(frames_by_lecture)), None))
    if probe_lecture:
        frames = sorted(frames_by_lecture[probe_lecture], key=lambda f: f.item_id)
        for k, group in ((2, "probe2"), (4, "probe4")):
            need = k * cfg.probe_inputs
            if len(frames) >= need:
                step = len(frames) // need
                chosen = [frames[i * step] for i in range(need)]
                for n in range(cfg.probe_inputs):
                    part = chosen[n * k:(n + 1) * k]
                    items.append(Item(f"probe{k}:{probe_lecture}:{n:02d}", group, probe_lecture, image_paths=tuple(p.image_paths[0] for p in part),
                                      est_tokens=k * IMAGE_TOKENS + TEXT_OVERHEAD_TOKENS, content_hash=_hash(group, *[p.content_hash for p in part]),
                                      meta=(("frames", [p.item_id for p in part]), ("asset_id", part[0].meta_dict().get("asset_id", "")))))
    order = {"text": 0, "image": 1, "query": 2, "probe2": 3, "probe4": 4}
    items.sort(key=lambda i: (order[i.group], i.lecture_id, i.item_id))
    ids = [i.item_id for i in items]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate item ids in the plan")
    plan = Plan(items, cfg, str(root), excluded=excluded)
    plan.canary_text = pick_canary_text(plan.by_group("text"), cfg.canary_items["text"], cfg.max_tokens)
    plan.plan_hash = _hash([(i.item_id, i.group, i.content_hash, i.instruction) for i in items], asdict(cfg), DIM, MODEL, plan.canary_text, E1A_SEED, [e["item_id"] for e in excluded])[:16]
    by_id = {i.item_id: i for i in items}
    plan.e1a_hash = _hash("e1a", [(i, by_id[i].content_hash) for i in plan.canary_text], cfg.canary_items, cfg.canary_subset, cfg.max_tokens, E1A_SEED, DIM, MODEL, IMAGE_SIZE, E1A_REQUESTS)[:16]
    return plan


# ---------------------------------------------------------------------------
# the synthetic boards of the image canary: no video frame is needed to test the server's batching
# ---------------------------------------------------------------------------

def synthetic_board(seed: str, index: int, size: Tuple[int, int] = IMAGE_SIZE) -> bytes:
    """A deterministic JPEG that looks like a small chalkboard (dark slate, white strokes, a few typed equations).  Every index is a different picture, so a server that
    returns the same vector for two of them (or lets neighbours leak into each other) shows it.  Rights-free: drawn here, not taken from any recording."""
    import io

    from PIL import Image, ImageDraw, ImageFont

    rng = random.Random(f"{seed}:{index}")
    w, h = size
    arr = np.random.RandomState(rng.randrange(2 ** 31)).normal(0, 6, (h, w, 3))
    base = np.array([32, 48, 42], dtype=np.float64)
    img = Image.fromarray(np.clip(base + arr, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=26)
    lines = [f"T(n) = {rng.randint(1, 4)}T(n/{rng.randint(2, 5)}) + O(n^{rng.randint(1, 3)})", f"h(k) = (a*k + b) mod {rng.choice([7, 11, 13, 17, 19, 23])}",
             f"f({rng.randint(2, 9)}) = {rng.randint(10, 99)} + f({rng.randint(1, 8)})", f"case {index:02d}: step {rng.randint(1, 20)}"]
    for n, text in enumerate(rng.sample(lines, rng.randint(2, 4))):
        draw.text((rng.randint(10, 80), 20 + n * rng.randint(70, 85)), text, fill=(235, 235, 225), font=font)
    for _ in range(rng.randint(3, 6)):
        pts = [(rng.randint(0, w), rng.randint(0, h)) for _ in range(rng.randint(2, 4))]
        draw.line(pts, fill=(230, 230, 220), width=rng.randint(2, 4))
    for _ in range(rng.randint(1, 3)):
        x, y = rng.randint(30, w - 120), rng.randint(30, h - 80)
        draw.rectangle([x, y, x + rng.randint(40, 110), y + rng.randint(25, 70)], outline=(220, 220, 150), width=2)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def synthetic_items(out: Path, n: int, seed: str = E1A_SEED) -> List[Item]:
    folder = Path(out) / "e1a_images"
    folder.mkdir(parents=True, exist_ok=True)
    items = []
    for i in range(n):
        f = folder / f"board_{i:02d}.jpg"
        data = synthetic_board(seed, i)
        if not f.exists() or f.read_bytes() != data:
            f.write_bytes(data)
        items.append(Item(f"e1a:board:{i:02d}", "image", "e1a", image_paths=(str(f.resolve()),), est_tokens=IMAGE_TOKENS + TEXT_OVERHEAD_TOKENS,
                          content_hash=_hash("image", DOC_INSTRUCTION, hashlib.sha256(data).hexdigest())))
    return items


# ---------------------------------------------------------------------------
# payloads (identical in shape to src/gateway/vllm_provider.py; tested for parity)
# ---------------------------------------------------------------------------

def _data_uri(path: str) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(Path(path).read_bytes()).decode("ascii")


def format_text_input(text: str, instruction: str) -> str:
    instr = instruction.strip()
    if instr and not instr.endswith((".", "!", "?")):
        instr += "."
    return f"<|im_start|>system\n{instr}<|im_end|>\n<|im_start|>user\n{text.strip()}<|im_end|>\n<|im_start|>assistant\n"


def format_image_input(paths: Sequence[str], instruction: str) -> List[Dict[str, Any]]:
    instr = instruction.strip()
    if instr and not instr.endswith((".", "!", "?")):
        instr += "."
    parts = [{"type": "image_url", "image_url": {"url": _data_uri(p)}} for p in paths]
    messages: List[Dict[str, Any]] = [{"role": "system", "content": instr}] if instr else []
    messages.append({"role": "user", "content": parts})
    return messages


def build_payload(batch: Sequence[Item]) -> Dict[str, Any]:
    group = batch[0].group
    if any(i.group != group for i in batch):
        raise ValueError("a request holds one group only")
    if group in ("text", "query"):
        inputs: List[Any] = [format_text_input(i.text or "", i.instruction) for i in batch]
    else:
        inputs = [format_image_input(i.image_paths, i.instruction) for i in batch]
    return {"model": MODEL, "input": inputs}


# ---------------------------------------------------------------------------
# transport (HTTP on loopback, or the simulated server)
# ---------------------------------------------------------------------------

@dataclass
class TransportResult:
    status: Optional[int]                       # None: no HTTP response (timeout / connection)
    body: Optional[Dict[str, Any]] = None
    error: Optional[str] = None                 # "timeout" | "connection" | text
    seconds: float = 0.0


class HttpTransport:
    def __init__(self, endpoint: str = ENDPOINT, timeout: float = 60.0):
        host = endpoint.split("//", 1)[-1].split(":")[0].split("/")[0]
        if host not in ("127.0.0.1", "localhost"):
            raise ValueError("the E1 runner talks to a loopback embedding server only")
        self.endpoint, self.timeout = endpoint.rstrip("/"), timeout

    def embed(self, payload: Dict[str, Any]) -> TransportResult:
        import requests

        t0 = time.time()
        try:
            resp = requests.post(f"{self.endpoint}/v1/embeddings", json=payload, headers={"Content-Type": "application/json", "X-Request-ID": f"e1-{os.getpid()}-{int(t0 * 1000)}"},
                                 timeout=self.timeout)
        except requests.exceptions.Timeout:
            return TransportResult(None, error="timeout", seconds=time.time() - t0)
        except requests.exceptions.RequestException as exc:
            return TransportResult(None, error=f"connection: {exc}"[:200], seconds=time.time() - t0)
        try:
            body = resp.json()
        except ValueError:
            body = None
        return TransportResult(resp.status_code, body, None if resp.status_code == 200 else (resp.text or "")[:300], time.time() - t0)

    def metrics(self) -> Optional[str]:
        try:
            return vllm_probe.fetch(f"{self.endpoint}/metrics", timeout=3.0)
        except Exception:
            return None


class SimulatedEmbedder:
    """A stand-in for the embedding server: deterministic unit vectors from the input content, configurable misbehaviour, latency and a queue.

    ``mode``: ``ok`` | ``shuffle`` (out-of-order entries with correct ``index`` values: legal) | ``wrong_index`` (entries swapped but the
    indexes left alone: silent mis-mapping) | ``crosstalk`` (a vector depends on its batch mates) | ``short`` (one entry missing) |
    ``bad_dim`` | ``nan`` | ``constant`` (every input gets the same vector).  ``max_items`` / ``max_tokens`` make larger requests fail with HTTP 400; ``fail`` is a list of outcomes
    (``timeout``, ``500``, ``400``, ``ok``) consumed one per request; ``reject_multi`` makes a multi-image input a 400."""

    def __init__(self, mode: str = "ok", dim: int = DIM, max_items: Optional[int] = None, max_tokens: Optional[int] = None, fail: Sequence[str] = (),
                 latency_s: float = 0.4, per_item_s: float = 0.02, reject_multi: bool = False, running: float = 0.0, waiting: float = 0.0,
                 metrics_ok: bool = True, norm: float = 1.0, clock: Any = None):
        self.clock = clock
        self.mode, self.dim, self.max_items, self.max_tokens = mode, dim, max_items, max_tokens
        self.fail = list(fail)
        self.latency_s, self.per_item_s, self.reject_multi = latency_s, per_item_s, reject_multi
        self.running, self.waiting, self.metrics_ok, self.norm = running, waiting, metrics_ok, norm
        self.requests: List[Dict[str, Any]] = []
        self.finished = 0

    @staticmethod
    def _vec(key: str, dim: int) -> np.ndarray:
        seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "little")
        v = np.random.RandomState(seed % (2 ** 32)).randn(dim).astype(np.float64)
        return v / np.linalg.norm(v)

    @classmethod
    def input_key(cls, one: Any) -> str:
        return hashlib.sha256(json.dumps(one, sort_keys=True).encode()).hexdigest()

    def _embedding(self, one: Any, mates: Sequence[str]) -> np.ndarray:
        if isinstance(one, list):                                      # chat messages; a multi-image input is the mean of its images
            user = next(m for m in one if m["role"] == "user")["content"]
            images = [p for p in user if p.get("type") == "image_url"]
            if len(images) > 1:
                vs = [self._vec(self.input_key([m for m in one if m["role"] == "system"] + [{"role": "user", "content": [p]}]), self.dim) for p in images]
                v = np.mean(vs, axis=0) + 0.05 * self._vec(self.input_key(one), self.dim)
                return v / np.linalg.norm(v)
        v = self._vec("constant" if self.mode == "constant" else self.input_key(one), self.dim)
        if self.mode == "crosstalk" and mates:
            v = v + 0.5 * self._vec("".join(mates), self.dim)
            v = v / np.linalg.norm(v)
        return v

    def embed(self, payload: Dict[str, Any]) -> TransportResult:
        result = self._embed(payload)
        if self.clock is not None:
            self.clock.advance(result.seconds)
        return result

    def _embed(self, payload: Dict[str, Any]) -> TransportResult:
        inputs = payload["input"]
        self.requests.append({"n": len(inputs)})
        outcome = self.fail.pop(0) if self.fail else "ok"
        seconds = self.latency_s + self.per_item_s * len(inputs)
        if outcome == "timeout":
            return TransportResult(None, error="timeout", seconds=60.0)
        if outcome == "500":
            return TransportResult(500, None, "internal error", seconds=seconds)
        approx_tokens = sum(len(json.dumps(i)) // 4 if not isinstance(i, list) else 260 * max(1, sum(1 for p in i[-1]["content"] if p.get("type") == "image_url")) for i in inputs)
        if outcome == "400" or (self.max_items and len(inputs) > self.max_items) or (self.max_tokens and approx_tokens > self.max_tokens):
            return TransportResult(400, None, "too many items or tokens", seconds=0.05)
        if self.reject_multi and any(isinstance(i, list) and sum(1 for p in i[-1]["content"] if p.get("type") == "image_url") > 1 for i in inputs):
            return TransportResult(400, None, "at most one image per input", seconds=0.05)
        keys = [self.input_key(i) for i in inputs]
        vecs = [self._embedding(i, [k for j, k in enumerate(keys) if j != n]) * self.norm for n, i in enumerate(inputs)]
        data = [{"object": "embedding", "index": n, "embedding": v.tolist()} for n, v in enumerate(vecs)]
        if self.mode == "wrong_index" and len(data) >= 2:
            data[0]["embedding"], data[-1]["embedding"] = data[-1]["embedding"], data[0]["embedding"]
        if self.mode == "shuffle":
            random.Random(len(inputs)).shuffle(data)
        if self.mode == "short" and len(data) > 1:
            data = data[:-1]
        if self.mode == "bad_dim":
            data[0]["embedding"] = data[0]["embedding"][:-1]
        if self.mode == "nan":
            data[0]["embedding"][3] = float("nan")
        self.finished += 1
        return TransportResult(200, {"model": MODEL, "data": data, "usage": {"prompt_tokens": approx_tokens, "total_tokens": approx_tokens}}, None, seconds)

    def metrics(self) -> Optional[str]:
        if not self.metrics_ok:
            return None
        return (f"vllm:num_requests_running{{engine=\"0\"}} {self.running}\nvllm:num_requests_waiting{{engine=\"0\"}} {self.waiting}\n"
                f"vllm:request_success_total{{finished_reason=\"stop\"}} {self.finished}\nvllm:kv_cache_usage_perc{{engine=\"0\"}} 0.01\n")


# ---------------------------------------------------------------------------
# ledger, store, guard
# ---------------------------------------------------------------------------

def _atomic_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(data, indent=1, sort_keys=True))
    tmp.replace(path)


class Ledger:
    """Every embedding request attempt, one JSON line each; the budget is the number of lines."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def rows(self) -> List[Dict[str, Any]]:
        if not self.path.exists():
            return []
        return [json.loads(l) for l in self.path.read_text().splitlines() if l.strip()]

    def used(self) -> int:
        return sum(1 for r in self.rows() if r.get("event") == "request")

    def append(self, row: Dict[str, Any]) -> None:
        with open(self.path, "a") as handle:
            handle.write(json.dumps(row, sort_keys=True, default=str) + "\n")
            handle.flush()
            os.fsync(handle.fileno())


@dataclass
class GuardConfig:
    max_requests: int = MAX_TOTAL_REQUESTS
    window_s: float = 20 * 60.0
    min_pause_s: float = 0.5
    duty: float = 0.5                  # idle at least this share of every request's duration after it
    busy_running: float = 2.0          # running requests at the embedder above which we yield
    busy_waiting: float = 1.0
    yield_s: float = 2.0
    max_consecutive_yields: int = 15
    max_loadavg: float = 400.0
    max_gpu_mem_fraction: float = 0.97
    slow_s: float = 20.0
    max_consecutive_errors: int = 2
    max_consecutive_rejects: int = 4   # HTTP 4xx answers in a row (a server refusing sizes, or something wrong with the inputs)
    max_consecutive_slow: int = 2
    max_attempts: int = 2              # per batch, for transient failures
    backoff_s: float = 2.0
    grow_after: int = 5
    fast_s: float = 6.0
    canary_min_cos: float = 0.99
    allow_unreadable_metrics: bool = False
    norm_outlier: float = 0.5          # a vector whose norm is further than this (relative) from the run's median is flagged and stops the run


class Env:
    """Everything the guard reads or does outside the transport; injectable so tests need no clock, no /proc and no GPU."""

    def __init__(self, clock: Callable[[], float] = time.time, sleep: Callable[[float], None] = time.sleep, loadavg: Optional[Callable[[], Optional[float]]] = None,
                 gpu: Optional[Callable[[], Optional[Dict[str, float]]]] = None):
        self.clock, self.sleep = clock, sleep
        self.loadavg = loadavg or _loadavg
        self.gpu = gpu or (lambda: None)


def _loadavg() -> Optional[float]:
    try:
        return float(open("/proc/loadavg").read().split()[0])
    except OSError:
        return None


def nvidia_smi_gpu(index: int) -> Callable[[], Optional[Dict[str, float]]]:
    def read() -> Optional[Dict[str, float]]:
        import subprocess

        try:
            out = subprocess.run(["nvidia-smi", f"--id={index}", "--query-gpu=utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=5).stdout.strip().split(",")
            return {"util": float(out[0]), "mem_used_mib": float(out[1]), "mem_total_mib": float(out[2])}
        except Exception:
            return None
    return read


@contextlib.contextmanager
def single_runner_lock(out: Path):
    import fcntl

    out.mkdir(parents=True, exist_ok=True)
    with open(out / "e1.lock", "w") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise StopRun("another E1 runner holds the lock") from None
        yield


# ---------------------------------------------------------------------------
# validation of one response
# ---------------------------------------------------------------------------

class IntegrityError(ValueError):
    pass


def parse_embeddings(body: Optional[Dict[str, Any]], expected: int, dim: int = DIM) -> np.ndarray:
    """(expected, dim) float32 in request order, or IntegrityError.  The mapping rule: entries are matched to inputs by ``index``."""
    if not body or "data" not in body:
        raise IntegrityError("response has no data")
    data = body["data"]
    if len(data) != expected:
        raise IntegrityError(f"{len(data)} embeddings for {expected} inputs")
    idx = [d.get("index") for d in data]
    if sorted(idx) != list(range(expected)):
        raise IntegrityError(f"indexes {idx} are not 0..{expected - 1} exactly once")
    out = np.zeros((expected, dim), dtype=np.float32)
    for d in data:
        emb = d.get("embedding")
        if not isinstance(emb, list) or len(emb) != dim:
            raise IntegrityError(f"embedding {d.get('index')} has {len(emb) if isinstance(emb, list) else type(emb).__name__} values, expected {dim}")
        arr = np.asarray(emb, dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            raise IntegrityError(f"embedding {d.get('index')} has non-finite values")
        if float(np.linalg.norm(arr)) <= 0.0:
            raise IntegrityError(f"embedding {d.get('index')} is the zero vector")
        out[d["index"]] = arr.astype(np.float32)
    return out


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


# ---------------------------------------------------------------------------
# the run
# ---------------------------------------------------------------------------

class Runner:
    def __init__(self, plan: Plan, out: Path, transport: Any, cfg: Optional[GuardConfig] = None, env: Optional[Env] = None, authorized_by: str = "",
                 progress: Callable[[str], None] = lambda s: None, gate: Optional[Dict[str, str]] = None):
        self.plan, self.out, self.transport = plan, Path(out), transport
        self.cfg = cfg or GuardConfig(max_requests=plan.config.max_requests)
        self.env = env or Env()
        self.authorized_by = authorized_by
        self.progress = progress
        self.ledger = Ledger(self.out / "ledger.jsonl")
        self.limits = dict(plan.config.max_items)
        self.caps = dict(plan.config.max_items)
        self.max_tokens = plan.config.max_tokens
        self.successes_since_shrink = 0
        self.consec_errors = self.consec_slow = self.consec_yields = self.consec_rejects = 0
        self.started: Optional[float] = None
        self.last_request_end: Optional[float] = None
        self.stop: Optional[str] = None
        self.norms: List[float] = []
        self.vectors: Dict[str, np.ndarray] = {}
        self.batch_of: Dict[str, str] = {}
        self.last_stored: Optional[Tuple[str, List[Item]]] = None
        self.failed: Dict[str, str] = {}
        self.gate: Dict[str, str] = dict(gate or {})                 # video asset id -> why its frames must not be embedded (not cleared by a human review)
        self.gated: Dict[str, str] = {}
        self.sentinels: Dict[str, Tuple[Item, np.ndarray]] = {}      # "text" | "image" -> (an input, the vector E1a measured for it)
        self.unverified: Dict[str, List[str]] = {}                   # group -> batches stored since the last passing sentinel
        self.counter: Dict[str, int] = {}
        self.e1a_vectors: Dict[str, np.ndarray] = {}

    # -- state on disk -------------------------------------------------------
    def _batch_file(self, batch_id: str) -> Path:
        return self.out / "batches" / f"{batch_id}.npz"

    def load_done(self) -> None:
        """Adopt every stored batch whose file still matches the ledger's hash; the rest is pending again."""
        rows = self.ledger.rows()
        quarantined = {r["batch_id"] for r in rows if r.get("event") == "quarantined"}
        ok = {r["batch_id"]: r["sha256"] for r in rows if r.get("event") == "stored" and r["batch_id"] not in quarantined}
        by_id = {i.item_id: i for i in self.plan.items}
        for batch_id, digest in ok.items():
            f = self._batch_file(batch_id)
            if not f.exists() or hashlib.sha256(f.read_bytes()).hexdigest() != digest:
                continue
            z = np.load(f, allow_pickle=False)
            for item_id, vec in zip(z["ids"].tolist(), z["vectors"]):
                if item_id in by_id:
                    self.vectors[item_id] = vec
                    self.batch_of[item_id] = batch_id
        failed = self.out / "failed.jsonl"
        if failed.exists():
            for line in failed.read_text().splitlines():
                row = json.loads(line)
                self.failed[row["item_id"]] = row["reason"]

    def _store_batch(self, batch_id: str, batch: Sequence[Item], vecs: np.ndarray) -> None:
        f = self._batch_file(batch_id)
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(".tmp.npz")
        np.savez(tmp, ids=np.array([i.item_id for i in batch]), vectors=vecs.astype(np.float32))
        tmp.replace(f)
        self.ledger.append({"event": "stored", "batch_id": batch_id, "sha256": hashlib.sha256(f.read_bytes()).hexdigest(), "n": len(batch), "ts": self.env.clock()})
        for i, v in zip(batch, vecs):
            self.vectors[i.item_id] = v
            self.batch_of[i.item_id] = batch_id
        self.last_stored = (batch_id, list(batch))

    def _fail_item(self, item: Item, reason: str) -> None:
        self.failed[item.item_id] = reason
        with open(self.out / "failed.jsonl", "a") as handle:
            handle.write(json.dumps({"item_id": item.item_id, "group": item.group, "reason": reason}) + "\n")

    # -- guard ----------------------------------------------------------------
    def _snapshot(self) -> Dict[str, Any]:
        text = self.transport.metrics()
        reading = vllm_probe.reading(text) if text else None
        return {"running": None if reading is None else reading["running"], "waiting": None if reading is None else reading["waiting"], "loadavg1": self.env.loadavg(),
                "gpu": self.env.gpu(), "readable": reading is not None}

    def before_request(self, kind: str) -> Dict[str, Any]:
        cfg = self.cfg
        now = self.env.clock()
        if self.started is None:
            self.started = now
        if self.stop:
            raise StopRun(self.stop)
        if self.ledger.used() >= cfg.max_requests:
            raise StopRun(f"request budget exhausted ({cfg.max_requests})")
        if now - self.started > cfg.window_s:
            raise StopRun(f"time window of {cfg.window_s / 60:.0f} minutes used")
        while True:
            snap = self._snapshot()
            if not snap["readable"] and not cfg.allow_unreadable_metrics:
                raise StopRun("the embedder's queue cannot be read: not sending blind (fail closed)")
            if snap["loadavg1"] is not None and snap["loadavg1"] > cfg.max_loadavg:
                raise StopRun(f"host load {snap['loadavg1']:.0f} > {cfg.max_loadavg:.0f}")
            gpu = snap["gpu"]
            if gpu and gpu.get("mem_total_mib") and gpu["mem_used_mib"] / gpu["mem_total_mib"] > cfg.max_gpu_mem_fraction:
                raise StopRun(f"GPU memory {gpu['mem_used_mib']:.0f}/{gpu['mem_total_mib']:.0f} MiB above {cfg.max_gpu_mem_fraction:.0%}")
            busy = snap["readable"] and ((snap["running"] or 0) > cfg.busy_running or (snap["waiting"] or 0) > cfg.busy_waiting)
            if not busy:
                self.consec_yields = 0
                break
            self.consec_yields += 1
            if self.consec_yields > cfg.max_consecutive_yields:
                raise StopRun(f"the embedder stayed busy (running {snap['running']:g}, waiting {snap['waiting']:g}) for {cfg.max_consecutive_yields} checks: yielding to other users")
            self.env.sleep(cfg.yield_s)
            if self.env.clock() - self.started > cfg.window_s:
                raise StopRun(f"time window of {cfg.window_s / 60:.0f} minutes used while yielding")
        if self.last_request_end is not None:                     # pacing: one request at a time, at least ``duty`` of its time idle afterwards
            wait = self._pause - (self.env.clock() - self.last_request_end)
            if wait > 0:
                self.env.sleep(wait)
        return snap

    _pause = 0.0

    def _after_request(self, seconds: float, outcome: str, probe: bool) -> None:
        self.last_request_end = self.env.clock()
        self._pause = max(self.cfg.min_pause_s, self.cfg.duty * seconds)
        rejected = outcome.startswith("http_4")
        if outcome == "ok":
            self.consec_errors = self.consec_rejects = 0
        elif rejected:
            if not probe:                                           # a refused probe is an experiment's answer, not a fault
                self.consec_rejects += 1
        else:
            self.consec_errors += 1
        self.consec_slow = self.consec_slow + 1 if seconds > self.cfg.slow_s else 0
        if self.consec_errors >= self.cfg.max_consecutive_errors:
            self.stop = f"{self.consec_errors} consecutive failed requests"
        elif self.consec_rejects >= self.cfg.max_consecutive_rejects:
            self.stop = f"{self.consec_rejects} consecutive requests were rejected by the server"
        elif self.consec_slow >= self.cfg.max_consecutive_slow:
            self.stop = f"{self.consec_slow} consecutive requests slower than {self.cfg.slow_s:.0f} s"

    # -- one request ----------------------------------------------------------
    def send(self, batch: Sequence[Item], kind: str, batch_id: str, attempt: int, sentinel: Optional[Tuple[Item, np.ndarray]] = None
             ) -> Tuple[Optional[np.ndarray], str, TransportResult]:
        """One HTTP attempt (one ledger line).  With a ``sentinel`` (an input whose vector E1a measured) it rides in the request at a seeded position and its vector
        is checked on the way back: a mismatch is the outcome ``sentinel_mismatch``, nothing is returned and the run stops."""
        before = self.before_request(kind)
        sent = list(batch)
        spos: Optional[int] = None
        if sentinel is not None:
            spos = random.Random(batch_id).randrange(len(sent) + 1)
            sent.insert(spos, dataclasses.replace(sentinel[0], group=batch[0].group))
        payload = build_payload(sent)
        result = self.transport.embed(payload)
        after = self._snapshot()
        outcome, vecs, s_cos = "ok", None, None
        if result.status is None:
            outcome = result.error.split(":")[0] if result.error else "no_response"
        elif result.status != 200:
            outcome = f"http_{result.status}"
        else:
            try:
                vecs = parse_embeddings(result.body, len(sent))
            except IntegrityError as exc:
                outcome = f"integrity: {exc}"
        if vecs is not None and sentinel is not None:
            s_cos = cosine(vecs[spos], sentinel[1])
            if s_cos < self.cfg.canary_min_cos:
                outcome, vecs = "sentinel_mismatch", None
                self.stop = f"sentinel check failed (cosine {s_cos:.4f} < {self.cfg.canary_min_cos}) at position {spos} of {len(sent)}: batch independence or ordering is no longer guaranteed"
            else:
                vecs = np.delete(vecs, spos, axis=0)
        row = {"event": "request", "kind": kind, "batch_id": batch_id, "group": batch[0].group, "n_items": len(sent), "n_sentinel": int(sentinel is not None), "attempt": attempt,
               "outcome": outcome, "seconds": round(result.seconds, 3), "est_tokens": sum(i.est_tokens for i in sent), "usage": (result.body or {}).get("usage") if result.body else None,
               "sentinel_cosine": s_cos, "sentinel_position": spos,
               "before": {k: before[k] for k in ("running", "waiting", "loadavg1", "gpu")}, "after": {k: after[k] for k in ("running", "waiting", "gpu")},
               "authorized_by": self.authorized_by, "ts": self.env.clock(), "error": (result.error or "")[:200] if outcome != "ok" else None}
        self.ledger.append(row)
        self._after_request(result.seconds, "http_5xx" if outcome == "sentinel_mismatch" else outcome, batch[0].group.startswith("probe"))
        if vecs is not None:
            self.norms.extend(np.linalg.norm(vecs, axis=1).tolist())
            self._check_norms(vecs)
        return vecs, outcome, result

    def _check_norms(self, vecs: np.ndarray) -> None:
        med = float(np.median(self.norms)) if self.norms else 1.0
        norms = np.linalg.norm(vecs, axis=1)
        if med > 0 and float(np.max(np.abs(norms - med) / med)) > self.cfg.norm_outlier and len(self.norms) > 8:
            self.stop = f"a vector norm is more than {self.cfg.norm_outlier:.0%} from the run's median ({med:.3f})"

    # -- adaptive limits ------------------------------------------------------
    def _shrink(self, group: str) -> None:
        self.limits[group] = max(1, self.limits[group] // 2)
        self.successes_since_shrink = 0

    def _grow(self, group: str, seconds: float) -> None:
        self.successes_since_shrink += 1
        if self.limits[group] < self.caps[group] and self.successes_since_shrink >= self.cfg.grow_after and seconds < self.cfg.fast_s:
            self.limits[group] = min(self.caps[group], self.limits[group] + max(1, self.limits[group] // 2))
            self.successes_since_shrink = 0

    # -- what is still to send ------------------------------------------------------
    def _gate_reason(self, item: Item) -> Optional[str]:
        if item.group not in VISUAL_GROUPS:
            return None
        return self.gate.get(item.meta_dict().get("asset_id", ""))

    def _pending(self, group: str) -> List[Item]:
        out = []
        for i in self.plan.by_group(group):
            if i.item_id in self.vectors or i.item_id in self.failed:
                continue
            why = self._gate_reason(i)
            if why:
                self.gated[i.item_id] = why
                continue
            out.append(i)
        return out

    def requests_needed(self, groups: Sequence[str]) -> int:
        """Requests the pending items need at the current limits, sentinels included (the same batching the run loop uses)."""
        return sum(len(simulate_batches(self._pending(g), self.limits[g], self.max_tokens, self.plan.config.sentinel_every.get(g, 0) if self.sentinels else 0, self.counter.get(g, 0)))
                   for g in groups)

    # -- a batch with retries and splitting ----------------------------------------
    def embed_batch(self, batch: List[Item], kind: str = "batch", sentinel: Optional[Tuple[Item, np.ndarray]] = None) -> None:
        group = batch[0].group
        probe = group.startswith("probe")
        batch_id = _hash(group, [i.item_id for i in batch])[:12] + f"-{len(batch)}"
        for attempt in range(1, self.cfg.max_attempts + 1):
            vecs, outcome, result = self.send(batch, kind, batch_id, attempt, sentinel)
            if vecs is not None:
                self._store_batch(batch_id, batch, vecs)
                if sentinel is not None:
                    self.unverified[group] = []                       # everything stored before this passing sentinel is now backed by one
                else:
                    self.unverified.setdefault(group, []).append(batch_id)
                self._grow(group, result.seconds)
                if result.seconds > self.cfg.slow_s / 2 and len(batch) > 1:
                    self._shrink(group)
                return
            if outcome == "sentinel_mismatch":                         # the batches stored since the last passing sentinel cannot be trusted either
                for earlier in self.unverified.pop(group, []):
                    self.quarantine(earlier, "a later sentinel in the same group failed")
                raise StopRun(self.stop)
            transient = outcome in ("timeout", "no_response") or outcome.startswith("connection") or outcome in ("http_500", "http_502", "http_503", "http_504")
            if self.stop:
                raise StopRun(self.stop)
            if transient and attempt < self.cfg.max_attempts:
                self.env.sleep(self.cfg.backoff_s * attempt)
                continue
            break
        # not accepted.  A refused probe asks one question: does the server take several images in one input?  Its first input sent alone answers it
        # (two requests in all, no cascade); every other group splits the batch (the server may be refusing its size) or gives up on a single item.
        if probe and outcome.startswith("http_4"):
            if len(batch) > 1:
                self.limits[group] = 1
                self.embed_batch(batch[:1], kind)
            else:
                for it in batch:
                    self._fail_item(it, outcome)
            return
        if len(batch) == 1:
            for it in batch:
                self._fail_item(it, outcome)
            return
        self._shrink(group)
        half = len(batch) // 2
        need = 2
        if self.cfg.max_requests - self.ledger.used() < need:
            raise StopRun(f"splitting a failed batch needs {need} requests; {self.cfg.max_requests - self.ledger.used()} left in the budget")
        for part in (batch[:half], batch[half:]):
            self.embed_batch(part, kind)

    def quarantine(self, batch_id: str, reason: str) -> None:
        """Take a stored batch out of use (its vectors cannot be trusted): forget them, move the file aside, record why."""
        for item_id in [k for k, v in self.batch_of.items() if v == batch_id]:
            self.vectors.pop(item_id, None)
            self.batch_of.pop(item_id, None)
        f = self._batch_file(batch_id)
        if f.exists():
            f.replace(f.with_suffix(".quarantined"))
        self.ledger.append({"event": "quarantined", "batch_id": batch_id, "reason": reason, "ts": self.env.clock()})

    # -- E1a: the compatibility canary ------------------------------------------------
    @staticmethod
    def _shuffled(batch: Sequence[Item], seed: str) -> List[Item]:
        """A seeded reordering of the batch that moves the first and the last item (so an edge-position fault cannot hide)."""
        n = len(batch)
        for attempt in range(50):
            order = list(range(n))
            random.Random(f"{seed}:{attempt}").shuffle(order)
            if n < 2 or (order[0] != 0 and order[-1] != n - 1):
                break
        else:
            order = list(range(1, n)) + [0]
        return [batch[i] for i in order]

    def _transient(self, outcome: str) -> bool:
        return outcome in ("timeout", "no_response") or outcome.startswith("connection") or outcome in ("http_500", "http_502", "http_503", "http_504")

    def _e1a_send(self, batch: Sequence[Item], tag: str, e1a_started: int) -> Tuple[Optional[np.ndarray], str, TransportResult]:
        """One E1a request (one retry on a transient failure), inside E1a's own ceiling."""
        bid = _hash("e1a", tag, [i.item_id for i in batch])[:12] + f"-{len(batch)}"
        for attempt in (1, 2):
            if self.ledger.used() - e1a_started >= E1A_MAX_REQUESTS:
                raise StopRun(f"E1a used its {E1A_MAX_REQUESTS} requests")
            vecs, outcome, result = self.send(batch, "e1a", bid, attempt)
            if vecs is not None or not self._transient(outcome) or attempt == 2:
                return vecs, outcome, result
            self.env.sleep(self.cfg.backoff_s)
        raise AssertionError("unreachable")

    def _e1a_group(self, group: str, items: Sequence[Item], subset_n: int, checks: List[Dict[str, Any]], e1a_started: int) -> Dict[str, Any]:
        """The checks of one modality, on a batch at the cap (or, if the server refuses that size, at half of it): a sound response, distinct vectors, one item alone,
        the whole batch in a different order, and a mid-size subset.  Every cosine must reach ``canary_min_cos``; the first failure stops E1a."""
        min_cos = self.cfg.canary_min_cos
        add = lambda name, result, **kw: checks.append({"group": group, "name": name, "result": result, **kw})
        batch: List[Item] = []
        vecs: Optional[np.ndarray] = None
        res: Optional[TransportResult] = None
        for size in dict.fromkeys([len(items), max(2, len(items) // 2)]):
            batch = list(items[:size])
            vecs, outcome, res = self._e1a_send(batch, f"{group}-batch", e1a_started)
            if vecs is not None:
                if size != len(items):
                    add(f"batch of {len(items)} refused, {size} accepted", "adapted", detail="the bulk run is capped at the verified size")
                break
            if not outcome.startswith("http_4"):
                add(f"batch of {size} {outcome}", "fail")
                raise StopRun(f"E1a {group}: the batch of {size} failed ({outcome})")
            add(f"batch of {size} refused", "adapted" if size == len(items) else "fail", detail=outcome)
        if vecs is None or res is None:
            raise StopRun(f"E1a {group}: the server refused every batch size tried")
        n = len(batch)
        batch_id = _hash("e1a", f"{group}-batch", [i.item_id for i in batch])[:12] + f"-{n}"
        if group == "text":
            self._store_batch(batch_id, batch, vecs)                  # real units: their vectors are kept for the bulk run
        self.e1a_vectors[group] = vecs
        add(f"batch of {n}: exact index mapping, {DIM} finite values each", "pass", detail=f"{res.seconds:.2f} s, estimated {sum(i.est_tokens for i in batch)} tokens")
        unit = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)
        gram = unit @ unit.T
        hashes = [i.content_hash for i in batch]
        differ = np.array([[hashes[a] != hashes[b] for b in range(n)] for a in range(n)])        # identical inputs (a repeated caption) may share a vector
        off = float(np.max(gram[differ])) if differ.any() else 0.0
        if off >= 0.999:
            add("different inputs give distinct vectors", "fail", max_pairwise_cosine=off)
            if group == "text":
                self.quarantine(batch_id, "E1a: different inputs got the same vector")
            raise StopRun(f"E1a {group}: two different inputs got the same vector (cosine {off:.4f})")
        add("different inputs give distinct vectors", "pass", max_pairwise_cosine=round(off, 4))

        def verdict(name: str, cos: Optional[float], detail: str) -> None:
            ok = cos is not None and cos >= min_cos
            add(name, "pass" if ok else "fail", cosine=None if cos is None else round(cos, 5), detail=detail)
            if not ok:
                if group == "text":
                    self.quarantine(batch_id, f"E1a {name} failed")
                raise StopRun(f"E1a {group}: {name} failed (cosine {cos if cos is None else round(cos, 4)} < {min_cos}); {detail}")

        k = n // 2 if n > 2 else 1
        v1, o1, _ = self._e1a_send([batch[k]], f"{group}-single", e1a_started)
        verdict("one item alone equals its batched vector (independence from batch mates)", cosine(v1[0], vecs[k]) if v1 is not None else None, f"item {batch[k].item_id} at position {k}; request: {o1}")
        order = self._shuffled(batch, _hash("e1a", group, [i.item_id for i in batch])[:8])
        v2, o2, _ = self._e1a_send(order, f"{group}-shuffled", e1a_started)
        pos = {it.item_id: j for j, it in enumerate(batch)}
        verdict("the batch in a different order gives the same vector for every item (ordering and mapping at every position)",
                min(cosine(v, vecs[pos[it.item_id]]) for it, v in zip(order, v2)) if v2 is not None else None, f"first and last items moved; request: {o2}")
        spread = sorted(set(int(round(x)) for x in np.linspace(0, n - 1, min(subset_n, n))))
        sub = [batch[j] for j in reversed(spread)]
        v3, o3, _ = self._e1a_send(sub, f"{group}-subset", e1a_started)
        verdict(f"a subset of {len(sub)} (first and last included, reversed) gives the same vectors (batch-size independence)",
                min(cosine(v, vecs[pos[it.item_id]]) for it, v in zip(sub, v3)) if v3 is not None else None, f"request: {o3}")
        self.sentinels[group] = (batch[k], vecs[k].copy())
        return {"batch": n, "requested_cap": len(items), "seconds": round(res.seconds, 3), "est_tokens": sum(i.est_tokens for i in batch), "sentinel_item": batch[k].item_id,
                "sentinel_position": k}

    def _e1a_multi(self, imgs: Sequence[Item], checks: List[Dict[str, Any]], e1a_started: int) -> Dict[str, Any]:
        """One input holding two images (the question whether a moment can be one vector).  A refusal is the answer, not a failure."""
        item = Item("e1a:multi:00", "probe2", "e1a", image_paths=(imgs[0].image_paths[0], imgs[1].image_paths[0]), est_tokens=2 * IMAGE_TOKENS + TEXT_OVERHEAD_TOKENS)
        vecs, outcome, res = self._e1a_send([item], "multi", e1a_started)
        if vecs is None:
            checks.append({"group": "probe2", "name": "an input with two images", "result": "info", "detail": f"not accepted ({outcome}): a moment stays frame by frame"})
            return {"accepted": False, "outcome": outcome}
        singles = self.e1a_vectors["image"][:2]
        mean = np.mean([x / np.linalg.norm(x) for x in singles], axis=0)
        c = cosine(vecs[0], mean)
        checks.append({"group": "probe2", "name": "an input with two images", "result": "info", "cosine_to_mean_of_singles": round(c, 4), "detail": f"accepted in {res.seconds:.2f} s"})
        return {"accepted": True, "cosine_to_mean_of_singles": round(c, 4)}

    def read_e1a(self) -> Optional[Dict[str, Any]]:
        f = self.out / "e1a_result.json"
        return json.loads(f.read_text()) if f.exists() else None

    def run_e1a(self, allow_retry: bool = False) -> Dict[str, Any]:
        """E1a.  Returns the result (also written to ``e1a_result.json`` with its sha256 recorded in the ledger).  A passing result for this plan is reused without any
        request; a failed one is not retried unless ``allow_retry`` (a failed canary is a finding, and a retry spends budget)."""
        self.out.mkdir(parents=True, exist_ok=True)
        self._write_plan()
        self.load_done()
        prev = self.read_e1a()
        if prev and prev.get("e1a_hash") == self.plan.e1a_hash:
            if prev.get("passed"):
                return {**prev, "reused": True}
            if not allow_retry:
                return {**prev, "reused": True, "note": "E1a failed earlier for this plan and is not retried without --allow-e1a-retry (a retry spends budget)"}
        if self.cfg.max_requests - self.ledger.used() < E1A_REQUESTS:
            return {"passed": False, "stop": f"{self.cfg.max_requests - self.ledger.used()} requests left in the budget, E1a needs {E1A_REQUESTS}", "requests": 0}
        checks: List[Dict[str, Any]] = []
        verified: Dict[str, Any] = {}
        multi: Dict[str, Any] = {}
        started = self.ledger.used()
        stop: Optional[str] = None
        by_id = {i.item_id: i for i in self.plan.items}
        imgs: List[Item] = []
        try:
            verified["text"] = self._e1a_group("text", [by_id[i] for i in self.plan.canary_text], self.plan.config.canary_subset["text"], checks, started)
            imgs = synthetic_items(self.out, self.plan.config.canary_items["image"])
            verified["image"] = self._e1a_group("image", imgs, self.plan.config.canary_subset["image"], checks, started)
            multi = self._e1a_multi(imgs, checks, started)
        except StopRun as exc:
            stop = str(exc)
        if self.stop and not stop:
            stop = self.stop
        passed = stop is None and all(c["result"] != "fail" for c in checks) and set(verified) == {"text", "image"}
        rows = [r for r in self.ledger.rows() if r.get("event") == "request"][started:]
        result = {"plan_hash": self.plan.plan_hash, "e1a_hash": self.plan.e1a_hash, "passed": passed, "stop": stop, "verified": verified, "multi_image": multi, "checks": checks,
                  "requests": self.ledger.used() - started, "requests_used_in_total": self.ledger.used(), "cap": self.cfg.max_requests, "authorized_by": self.authorized_by,
                  "latency_s": [r["seconds"] for r in rows], "synthetic_images_sha256": [i.content_hash for i in imgs], "ts": self.env.clock()}
        if passed:
            np.savez(self.out / "e1a_sentinels.npz", text_id=np.array(self.sentinels["text"][0].item_id), text_vec=self.sentinels["text"][1],
                     image_id=np.array(self.sentinels["image"][0].item_id), image_vec=self.sentinels["image"][1])
            result["sentinels"] = {"text": self.sentinels["text"][0].item_id, "image": self.sentinels["image"][0].item_id}
        if self.e1a_vectors:
            np.savez(self.out / "e1a_vectors.npz", **{g: v.astype(np.float32) for g, v in self.e1a_vectors.items()})
        _atomic_json(self.out / "e1a_result.json", result)
        self.ledger.append({"event": "e1a_result", "passed": passed, "stop": stop, "sha256": hashlib.sha256((self.out / "e1a_result.json").read_bytes()).hexdigest(), "ts": self.env.clock()})
        return result

    def require_e1a(self, sha: Optional[str] = None) -> Dict[str, Any]:
        """E1b's precondition: a passing E1a for this plan (and, when given, the sha256 of its result file: the owner authorised E1b having seen that result).
        Loads the sentinels and caps the batch limits at the verified sizes."""
        res = self.read_e1a()
        if not res:
            raise StopRun("E1b needs a passing E1a: no e1a_result.json")
        if res.get("e1a_hash") != self.plan.e1a_hash:
            raise StopRun("the E1a result belongs to different canary inputs or settings: run E1a again")
        if not res.get("passed"):
            raise StopRun(f"E1a did not pass ({res.get('stop')}): bulk embedding is not allowed")
        if sha is not None:
            actual = hashlib.sha256((self.out / "e1a_result.json").read_bytes()).hexdigest()
            if len(sha) < 8 or not actual.startswith(sha.lower()):
                raise StopRun("--e1a-result does not match the sha256 of e1a_result.json: authorisation for E1b must name the E1a result that was reviewed")
        if not (self.out / "e1a_sentinels.npz").exists():
            raise StopRun("the E1a sentinels are missing: run E1a again")
        z = np.load(self.out / "e1a_sentinels.npz", allow_pickle=False)
        by_id = {i.item_id: i for i in self.plan.items}
        self.sentinels["text"] = (by_id[str(z["text_id"])], z["text_vec"])
        imgs = synthetic_items(self.out, self.plan.config.canary_items["image"])
        want = {i.item_id: i for i in imgs}[str(z["image_id"])]
        if want.content_hash not in res.get("synthetic_images_sha256", []):
            raise StopRun("the synthetic canary images differ from those E1a measured: not trusting the image sentinel")
        self.sentinels["image"] = (want, z["image_vec"])
        for g, cap in (("text", res["verified"]["text"]["batch"]), ("query", res["verified"]["text"]["batch"]), ("image", res["verified"]["image"]["batch"])):
            self.caps[g] = min(self.caps[g], cap)
            self.limits[g] = min(self.limits[g], cap)
        return res

    # -- E1b: the bulk run ---------------------------------------------------------------
    def _write_plan(self) -> None:
        _atomic_json(self.out / "plan.json", {"plan_hash": self.plan.plan_hash, "counts": self.plan.counts(), "projected": self.plan.projected_requests(), "canary_text": self.plan.canary_text,
                                               "excluded_frames": self.plan.excluded, "items": [{"item_id": i.item_id, "group": i.group, "lecture": i.lecture_id, "content_hash": i.content_hash,
                                                                                               "est_tokens": i.est_tokens} for i in self.plan.items]})

    def run(self, groups: Sequence[str] = ("text", "query", "image", "probe2", "probe4"), e1a_sha: Optional[str] = None) -> Dict[str, Any]:
        """E1b.  Refuses (a stop, nothing sent) without a passing E1a for this plan.  Frames of a video the licence audit has not cleared are not sent."""
        self.out.mkdir(parents=True, exist_ok=True)
        self._write_plan()
        self.load_done()
        stop_reason: Optional[str] = None
        try:
            self.require_e1a(e1a_sha)
            for group in groups:
                if group.startswith("probe") and self.cfg.max_requests - self.ledger.used() < 2:
                    self.ledger.append({"event": "skipped", "group": group, "reason": "not enough budget left", "ts": self.env.clock()})
                    continue
                every = self.plan.config.sentinel_every.get(group, 0)
                skind = "image" if group == "image" else "text"
                while True:
                    pending = self._pending(group)
                    if not pending:
                        break
                    need, left = self.requests_needed(groups), self.cfg.max_requests - self.ledger.used()
                    if need > left:
                        raise StopRun(f"{need} more requests needed at the current limits, {left} left in the budget")
                    batch, use = next_batch(pending, self.limits[group], self.max_tokens, self.counter.get(group, 0), every if self.sentinels else 0)
                    self.counter[group] = self.counter.get(group, 0) + 1
                    self.embed_batch(batch, sentinel=self.sentinels.get(skind) if use else None)
                    if group.startswith("probe") and any(self.failed.get(i.item_id, "").startswith("http_4") for i in self.plan.by_group(group)):
                        self.ledger.append({"event": "probe_rejected", "group": group, "reason": "the server refuses several images in one input", "ts": self.env.clock()})
                        for i in self.plan.by_group(group):
                            if i.item_id not in self.vectors and i.item_id not in self.failed:
                                self._fail_item(i, "skipped: the server refused a multi-image input")
                        if group == "probe2":
                            for i in self.plan.by_group("probe4"):
                                self._fail_item(i, "skipped: the 2-image probe was rejected")
                        break
        except StopRun as exc:
            stop_reason = str(exc)
        if self.stop and not stop_reason:
            stop_reason = self.stop
        gated = {}
        for g in groups:
            self._pending(g)
        for item_id, why in self.gated.items():
            gated.setdefault(why, []).append(item_id)
        if gated:
            self.ledger.append({"event": "gated", "reasons": {w: len(v) for w, v in gated.items()}, "ts": self.env.clock()})
        self.ledger.append({"event": "end", "stop": stop_reason, "ts": self.env.clock()})
        return self.summary(stop_reason)

    def smoke(self) -> Dict[str, Any]:
        """One live request with two short fixed texts: shows the server answers and the response has the expected shape.  Counts toward the budget."""
        items = [Item("smoke:a", "text", "smoke", text="hash table collision", est_tokens=40), Item("smoke:b", "text", "smoke", text="merge sort recurrence", est_tokens=40)]
        self.out.mkdir(parents=True, exist_ok=True)
        try:
            vecs, outcome, result = self.send(items, "smoke", "smoke-" + _hash("smoke", self.env.clock())[:8], 1)
        except StopRun as exc:
            return {"ok": False, "reason": str(exc), "requests_used": self.ledger.used()}
        ok = vecs is not None
        return {"ok": ok, "outcome": outcome, "seconds": round(result.seconds, 3), "shape": None if vecs is None else list(vecs.shape),
                "norms": None if vecs is None else np.linalg.norm(vecs, axis=1).round(4).tolist(), "distinct": None if vecs is None else cosine(vecs[0], vecs[1]) < 0.999,
                "requests_used": self.ledger.used(), "cap": self.cfg.max_requests}

    def summary(self, stop_reason: Optional[str]) -> Dict[str, Any]:
        per: Dict[str, Dict[str, int]] = {}
        for i in self.plan.items:
            d = per.setdefault(i.group, {"planned": 0, "embedded": 0, "failed": 0, "gated": 0})
            d["planned"] += 1
            d["embedded"] += i.item_id in self.vectors
            d["failed"] += i.item_id in self.failed
            d["gated"] += i.item_id in self.gated and i.item_id not in self.vectors
        gated = sum(d["gated"] for d in per.values())
        done = all(d["embedded"] + d["failed"] + d["gated"] == d["planned"] for d in per.values())
        return {"complete": done and not stop_reason, "fully_complete": done and not stop_reason and not gated, "stop": stop_reason, "groups": per, "gated_items": gated,
                "gated_reasons": sorted(set(self.gated.values())), "excluded_for_reviewed_exceptions": len(self.plan.excluded),
                "requests_used": self.ledger.used(), "cap": self.cfg.max_requests}


# ---------------------------------------------------------------------------
# outputs: assembled vectors and the report
# ---------------------------------------------------------------------------

def assemble(plan: Plan, out: Path) -> Dict[str, Any]:
    """Write ``vectors_<group>.npz`` (ids in plan order, float32 matrix) from the stored batches; returns what was written."""
    out = Path(out)
    ledger = Ledger(out / "ledger.jsonl")
    by_id: Dict[str, np.ndarray] = {}
    rows = ledger.rows()
    quarantined = {r["batch_id"] for r in rows if r.get("event") == "quarantined"}
    for r in rows:
        if r.get("event") != "stored" or r["batch_id"] in quarantined:
            continue
        f = out / "batches" / f"{r['batch_id']}.npz"
        if f.exists() and hashlib.sha256(f.read_bytes()).hexdigest() == r["sha256"]:
            z = np.load(f, allow_pickle=False)
            for item_id, vec in zip(z["ids"].tolist(), z["vectors"]):
                by_id[item_id] = vec
    written: Dict[str, int] = {}
    for group in sorted(plan.counts()):
        items = [i for i in plan.by_group(group) if i.item_id in by_id]
        if not items:
            continue
        np.savez(out / f"vectors_{group}.npz", ids=np.array([i.item_id for i in items]), lecture=np.array([i.lecture_id for i in items]),
                 content_hash=np.array([i.content_hash for i in items]), vectors=np.stack([by_id[i.item_id] for i in items]).astype(np.float32))
        written[group] = len(items)
    return written


def integrity_report(plan: Plan, out: Path) -> Dict[str, Any]:
    out = Path(out)
    rep: Dict[str, Any] = {"groups": {}}
    seen: Dict[str, Tuple[str, str]] = {}
    for group in sorted(plan.counts()):
        f = out / f"vectors_{group}.npz"
        planned = plan.by_group(group)
        if not f.exists():
            rep["groups"][group] = {"planned": len(planned), "embedded": 0}
            continue
        z = np.load(f, allow_pickle=False)
        v, ids = z["vectors"], z["ids"].tolist()
        norms = np.linalg.norm(v, axis=1)
        chash = {i.item_id: i.content_hash for i in planned}
        dups = same_input = 0
        stored_hash = dict(zip(ids, z["content_hash"].tolist())) if "content_hash" in z.files else {}
        for item_id, row in zip(ids, v):
            key = hashlib.sha256(row.tobytes()).hexdigest()
            if key in seen and seen[key][0] != item_id:
                if seen[key][1] == chash.get(item_id):
                    same_input += 1                      # byte-identical inputs (a static shot): identical vectors are correct
                else:
                    dups += 1                            # different inputs, identical vectors: a mapping or server fault
            seen[key] = (item_id, chash.get(item_id))
        rep["groups"][group] = {"planned": len(planned), "embedded": len(ids), "missing": sorted(set(i.item_id for i in planned) - set(ids))[:10], "dim": int(v.shape[1]),
                                "all_finite": bool(np.all(np.isfinite(v))), "norm_min": float(norms.min()), "norm_median": float(np.median(norms)), "norm_max": float(norms.max()),
                                "identical_vectors_for_different_items": dups, "identical_vectors_for_identical_inputs": same_input, "ids_unique": len(set(ids)) == len(ids), "ids_in_plan": all(i in {p.item_id for p in planned} for i in ids),
                                "content_hash_matches_plan": all(stored_hash.get(i) == chash.get(i) for i in ids)}
    return rep


def resource_report(out: Path) -> Dict[str, Any]:
    rows = [r for r in Ledger(Path(out) / "ledger.jsonl").rows() if r.get("event") == "request"]
    by_kind: Dict[str, int] = {}
    for r in rows:
        by_kind[r["kind"]] = by_kind.get(r["kind"], 0) + 1
    ok = [r for r in rows if r["outcome"] == "ok"]
    secs = sorted(r["seconds"] for r in ok)
    pct = lambda vals, q: vals[min(len(vals) - 1, int(q * len(vals)))] if vals else None
    bulk = [r for r in ok if r["kind"] == "batch"]
    items = sum(r["n_items"] - r.get("n_sentinel", 0) for r in bulk)
    gpu = [r["before"]["gpu"] for r in rows if r["before"].get("gpu")] + [r["after"]["gpu"] for r in rows if r["after"].get("gpu")]
    wall = (rows[-1]["ts"] - rows[0]["ts"]) if len(rows) > 1 else 0.0
    by_group: Dict[str, Any] = {}
    for g in sorted({r["group"] for r in bulk}):
        sub = [r for r in bulk if r["group"] == g]
        t = sorted(r["seconds"] for r in sub)
        n_items = sum(r["n_items"] - r.get("n_sentinel", 0) for r in sub)
        toks = sum((r.get("usage") or {}).get("prompt_tokens") or r["est_tokens"] for r in sub)
        by_group[g] = {"requests": len(sub), "items": n_items, "service_s": round(sum(t), 2), "items_per_service_s": round(n_items / sum(t), 2) if sum(t) else None,
                       "tokens": toks, "tokens_per_service_s": round(toks / sum(t), 1) if sum(t) else None, "latency_s": {"p50": pct(t, 0.5), "p95": pct(t, 0.95), "max": t[-1] if t else None},
                       "tokens_source": "server usage.prompt_tokens" if all((r.get("usage") or {}).get("prompt_tokens") for r in sub) else "estimate"}
    sent = [r["sentinel_cosine"] for r in rows if r.get("sentinel_cosine") is not None]
    return {"requests": len(rows), "by_kind": by_kind, "ok": len(ok), "failed": [{"batch": r["batch_id"], "outcome": r["outcome"], "attempt": r["attempt"]} for r in rows if r["outcome"] != "ok"],
            "retries": sum(1 for r in rows if r["attempt"] > 1), "latency_s": {"p50": pct(secs, 0.5), "p95": pct(secs, 0.95), "max": secs[-1] if secs else None},
            "items_embedded_in_batches": items, "items_per_request_service_s": round(items / sum(r["seconds"] for r in bulk), 2) if bulk and sum(r["seconds"] for r in bulk) else None,
            "wall_s": round(wall, 1), "items_per_wall_s": round(items / wall, 2) if wall else None, "by_group": by_group,
            "sentinels": {"checked": len(sent), "min_cosine": min(sent) if sent else None},
            "queue_peak": {"running": max((r["before"]["running"] or 0) for r in rows) if rows else None, "waiting": max((r["before"]["waiting"] or 0) for r in rows) if rows else None},
            "loadavg_max": max((r["before"]["loadavg1"] or 0) for r in rows) if rows else None, "gpu_mem_peak_mib": max((g["mem_used_mib"] for g in gpu), default=None),
            "gpu_util_peak": max((g["util"] for g in gpu), default=None)}


def probe_report(plan: Plan, out: Path) -> Dict[str, Any]:
    """Multi-image probe: cosine of each probe vector to the normalised mean of its frames' single-image vectors."""
    out = Path(out)
    singles: Dict[str, np.ndarray] = {}
    f = out / "vectors_image.npz"
    if f.exists():
        z = np.load(f, allow_pickle=False)
        singles = dict(zip(z["ids"].tolist(), z["vectors"]))
    rep: Dict[str, Any] = {}
    for group in ("probe2", "probe4"):
        g = out / f"vectors_{group}.npz"
        if not g.exists():
            rep[group] = {"accepted": False}
            continue
        z = np.load(g, allow_pickle=False)
        meta = {i.item_id: i.meta_dict() for i in plan.by_group(group)}
        cos = []
        for item_id, vec in zip(z["ids"].tolist(), z["vectors"]):
            frames = [singles[x] for x in meta[item_id]["frames"] if x in singles]
            if frames:
                m = np.mean([x / np.linalg.norm(x) for x in frames], axis=0)
                cos.append(cosine(vec, m))
        rep[group] = {"accepted": True, "inputs": len(cos), "cosine_to_mean_of_singles": {"mean": float(np.mean(cos)) if cos else None, "min": float(np.min(cos)) if cos else None}}
    return rep


def full_report(plan: Plan, out: Path, run_summary: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    out = Path(out)
    assemble(plan, out)
    rep = {"plan_hash": plan.plan_hash, "run": run_summary, "integrity": integrity_report(plan, out), "resources": resource_report(out), "multi_image_probe": probe_report(plan, out),
           "e1a": json.loads((out / "e1a_result.json").read_text()) if (out / "e1a_result.json").exists() else None,
           "gated": [r for r in Ledger(out / "ledger.jsonl").rows() if r.get("event") == "gated"],
           "excluded_for_reviewed_exceptions": len(plan.excluded)}
    _atomic_json(out / "e1_report.json", rep)
    return rep


# ---------------------------------------------------------------------------
# command line
# ---------------------------------------------------------------------------

def license_gate(root: Path, plan: Plan) -> Dict[str, str]:
    """The video assets whose frames must not be embedded, with the reason: every video the licence audit does not call ``cleared``.  Fail closed: no audit, or a
    ``reviews.json`` newer than the audit, gates everything."""
    from datetime import datetime, timezone

    assets = sorted({i.meta_dict().get("asset_id", "") for i in plan.items if i.group in VISUAL_GROUPS})
    f = Path(root) / "license_audit.json"
    if not f.exists():
        return {a: "no licence audit (python -m bench.lecturebench.license_audit audit)" for a in assets}
    audit = json.loads(f.read_text())
    reviews = Path(root) / "reviews.json"
    if reviews.exists():
        audited = datetime.strptime(audit["audited_utc"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp()
        if reviews.stat().st_mtime > audited + 1:
            return {a: "reviews.json is newer than the licence audit: run the audit again" for a in assets}
    by = {x["asset_id"]: x for x in audit["assets"]}
    out = {}
    for a in assets:
        row = by.get(a)
        if row is None:
            out[a] = "not in the licence audit"
        elif row["status"] != "cleared":
            out[a] = f"{row['status']}: {(row['reasons'] or ['no reason recorded'])[0][:140]}"
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=["plan", "dry-run", "canary", "bulk", "smoke", "report"])
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--authorized-by", default="")
    ap.add_argument("--plan-hash", default="", help="bulk: the hash of the whole plan (frames included) the owner approved")
    ap.add_argument("--e1a-hash", default="", help="canary: the hash of the canary the owner approved (printed by plan)")
    ap.add_argument("--e1a-result", default="", help="bulk: the sha256 (at least 8 hex digits) of e1a_result.json that the owner reviewed")
    ap.add_argument("--allow-e1a-retry", action="store_true")
    ap.add_argument("--simulate-cleared", action="store_true", help="dry-run only: pretend the videos are cleared, to exercise the frame path against the simulated server")
    ap.add_argument("--endpoint", default=ENDPOINT)
    ap.add_argument("--embedder-gpu", type=int, default=1, help="GPU index to read (read-only) for memory and utilisation")
    ap.add_argument("--max-requests", type=int, default=MAX_TOTAL_REQUESTS)
    ap.add_argument("--window-minutes", type=float, default=20.0)
    ap.add_argument("--allow-unreadable-metrics", action="store_true")
    a = ap.parse_args(argv)

    plan = build_plan(a.root, cfg=PlanConfig(max_requests=a.max_requests))
    projected = plan.projected_requests()
    gate = license_gate(a.root, plan)
    if a.command == "plan":
        summary = {"plan_hash": plan.plan_hash, "e1a_hash": plan.e1a_hash, "counts": plan.counts(), "inputs": len(plan.items), "projected": projected, "canary_text_items": len(plan.canary_text),
                   "excluded_frames_for_reviewed_exceptions": len(plan.excluded),
                   "frames_gated_now": {"videos": gate, "frames": sum(1 for i in plan.items if i.group == "image" and i.meta_dict().get("asset_id") in gate)}}
        _atomic_json(a.out / "plan_summary.json", summary)
        print(json.dumps(summary, indent=1))
        return 0
    cfg = GuardConfig(max_requests=a.max_requests, window_s=a.window_minutes * 60.0, allow_unreadable_metrics=a.allow_unreadable_metrics)
    if a.command == "dry-run":
        clock = _FakeClock()
        sim = SimulatedEmbedder(clock=clock)
        env = Env(clock=clock, sleep=clock.advance)
        runner = Runner(plan, a.out, sim, cfg, env, authorized_by="dry-run", gate={} if a.simulate_cleared else gate)
        with single_runner_lock(a.out):
            e1a = runner.run_e1a()
            summary = runner.run() if e1a["passed"] else {"complete": False, "stop": e1a["stop"], "groups": {}, "requests_used": runner.ledger.used(), "cap": cfg.max_requests}
        rep = full_report(plan, a.out, summary)
        print(json.dumps({"e1a": {k: e1a[k] for k in ("passed", "requests", "verified")}, "summary": summary, "resources": rep["resources"], "probe": rep["multi_image_probe"]}, indent=1))
        return 0 if summary["complete"] else 1
    if a.command == "report":
        print(json.dumps(full_report(plan, a.out), indent=1))
        return 0
    # live commands: explicit authorisation and the approved plan
    if not a.authorized_by.strip():
        print("refused: --authorized-by NAME is required (the machine owner's authorisation)", file=sys.stderr)
        return 2
    if a.simulate_cleared:
        print("refused: --simulate-cleared exists for dry-run only", file=sys.stderr)
        return 2
    if a.command == "canary" and a.e1a_hash != plan.e1a_hash:
        print(f"refused: --e1a-hash {a.e1a_hash!r} is not the hash of this canary ({plan.e1a_hash})", file=sys.stderr)
        return 2
    if a.command == "bulk" and a.plan_hash != plan.plan_hash:
        print(f"refused: --plan-hash {a.plan_hash!r} is not the hash of this plan ({plan.plan_hash})", file=sys.stderr)
        return 2
    if a.command == "bulk" and len(a.e1a_result) < 8:
        print("refused: bulk embedding needs --e1a-result <sha256 of e1a_result.json>: the authorisation names the E1a result that was reviewed", file=sys.stderr)
        return 2
    transport = HttpTransport(a.endpoint)
    env = Env(gpu=nvidia_smi_gpu(a.embedder_gpu))
    runner = Runner(plan, a.out, transport, cfg, env, authorized_by=a.authorized_by.strip(), progress=print, gate=gate)
    with single_runner_lock(a.out):
        if a.command == "smoke":
            print(json.dumps(runner.smoke(), indent=1))
            return 0
        if a.command == "canary":
            res = runner.run_e1a(allow_retry=a.allow_e1a_retry)
            digest = hashlib.sha256((a.out / "e1a_result.json").read_bytes()).hexdigest() if (a.out / "e1a_result.json").exists() else None
            print(json.dumps({"passed": res["passed"], "stop": res.get("stop"), "verified": res.get("verified"), "multi_image": res.get("multi_image"), "checks": res.get("checks"),
                              "requests_used_in_total": runner.ledger.used(), "cap": cfg.max_requests, "e1a_result_sha256": digest}, indent=1))
            return 0 if res["passed"] else 1
        summary = runner.run(e1a_sha=a.e1a_result.strip().lower())
    print(json.dumps(full_report(plan, a.out, summary), indent=1))
    return 0 if summary["complete"] else 1


class _FakeClock:
    def __init__(self, start: float = 1_000_000.0):
        self.t = start

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += seconds


if __name__ == "__main__":
    raise SystemExit(main())
