"""Run the frozen acceptance cases through an isolated gateway behind the recording proxy.

    python run_acceptance.py rehearsal --source CHECKOUT --out NEW_DIR
    python run_acceptance.py live      --source CHECKOUT --out NEW_DIR --approve SHA256 [--phase A]

``rehearsal`` uses stand-in models and touches no shared service.  ``live`` needs the owner's approval and
the SHA-256 of the approved protocol file.  Both build the indexed corpora from generated content with the
repository's ingestion tool, in a disposable vector store of their own: a container of the protocol's image
(needs ``docker``), or an empty loopback Qdrant given with --qdrant-url.  No index, corpus or collection
from anywhere else is used.  The gateway can open connections only to the recording proxy.

A protocol with ``arms`` compares two commits on the same requests: ``--arm NAME`` picks the commit under
test and, per case, its expectations.  Request fingerprints are then keyed by the protocol file, so that
identical request bodies can be recognised across the arms (the content is synthetic).
"""

import argparse
import base64
import hashlib
import json
import os
import re
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fixtures  # noqa: E402
from recording_proxy import QDRANT_READS, Listener, Operation, RecordingProxy  # noqa: E402

GENERATION = ("reader", "vision", "minicpm")        # the listeners that answer; the others embed and rank
BUILD = "BUILD"


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def get_json(url, payload=None):
    request = urllib.request.Request(url, None if payload is None else json.dumps(payload).encode(),
                                     {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.loads(response.read() or b"{}")


def check_checkout(source: Path, commit: str, exact: bool = True) -> str:
    git = lambda *a: subprocess.run(["git", "-C", str(source), *a], capture_output=True, text=True, check=True).stdout.strip()
    head = git("rev-parse", "HEAD")
    if (exact and head != commit) or git("status", "--porcelain", "--untracked-files=no"):
        sys.exit(f"the gateway checkout must be a clean checkout of {commit if exact else head}")
    return head


def preflight(protocol, needed):
    """Live only: identity and health of each provider the selected cases need.  Read requests only."""
    report = {}
    for name in sorted(needed):
        spec = protocol["providers"][name]
        base = f"http://127.0.0.1:{spec['port']}"
        try:
            if name in ("minicpm", "vision"):          # MiniCPM-o has /health, not /v1/models
                health = get_json(base + "/health")
                report[name] = {"model": health.get("model_id"), "revision": health.get("revision"),
                                "busy": health.get("busy"), "free_gib": health.get("vram", {}).get("free_gib")}
                ok = (report[name]["free_gib"] or 0) >= 8
            else:
                data = get_json(base + "/v1/models")["data"][0]
                report[name] = {"model": data["id"], "revision": str(data.get("root", "")).rsplit("/", 1)[-1]}
                ok = True
            ok = ok and report[name]["model"] == spec["model"]
            ok = ok and report[name]["revision"] == spec.get("revision", report[name]["revision"])
        except (OSError, ValueError, KeyError, IndexError) as exc:
            report[name], ok = {"error": type(exc).__name__}, False
        if not ok:
            sys.exit(f"preflight failed for {name}: {report[name]}")
    return report


# -- the disposable vector store -----------------------------------------------------------------
def start_vector_store(image, url):
    """(port, container id or None).  A store that already holds anything is refused."""
    if url:
        parts = urlsplit(url)
        if parts.hostname not in ("127.0.0.1", "localhost") or not parts.port:
            sys.exit("--qdrant-url must be a loopback address with a port")
        if get_json(f"http://127.0.0.1:{parts.port}/collections")["result"]["collections"]:
            sys.exit("--qdrant-url must point at an empty, disposable Qdrant: this one holds collections")
        return parts.port, None
    docker = lambda *a: subprocess.run(["docker", *a], capture_output=True, text=True, check=True).stdout.strip()
    container = docker("run", "-d", "--rm", "--pull=never", "--name", f"omnirag-acceptance-{secrets.token_hex(4)}",
                       "-p", "127.0.0.1::6333", "--memory", "2g",
                       # one worker per host core exhausts the memory limit on a large host
                       "-e", "QDRANT__SERVICE__MAX_WORKERS=4", "-e", "QDRANT__TELEMETRY_DISABLED=true", image)
    try:
        port = int(docker("port", container, "6333/tcp").splitlines()[0].rsplit(":", 1)[1])
        for _ in range(60):
            try:
                get_json(f"http://127.0.0.1:{port}/collections")
                return port, container
            except OSError:
                time.sleep(1)
        sys.exit("the private Qdrant did not start")
    except BaseException:
        stop_vector_store(container)
        raise


def stop_vector_store(container):
    if container:                               # only the container this run started
        subprocess.run(["docker", "stop", container], capture_output=True, check=False)


# -- the indexed corpora --------------------------------------------------------------------------
def base_environment():
    env = {name: os.environ[name] for name in ("PATH", "HOME", "LANG", "HF_HOME", "MMR_DOCPARSE_PYTHON") if name in os.environ}
    env.update({"MMR_PROVIDER_MAX_RETRIES": "0", "MMR_PROVIDER_RESEND_ON_500": "0", "CUDA_VISIBLE_DEVICES": "",
                "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PYTHONDONTWRITEBYTECODE": "1",
                "OMP_NUM_THREADS": "4"})
    return env


def build_corpora(protocol, source, out, folders, registry, environment):
    """Each corpus is added by scripts/ingest_corpus.py of the checkout under test.  Returns (failure, seconds)."""
    seconds = {}
    with (out / "ingest.log").open("w") as log:
        for spec in protocol["index"]["corpora"]:
            started = time.perf_counter()
            done = subprocess.run(
                [sys.executable, "scripts/ingest_corpus.py", "--registry", str(registry), "add", "--name", spec["name"],
                 "--kind", spec["kind"], "--input", str(folders[spec["folder"]]), "--ocr", spec.get("ocr", "off"),
                 "--acl-scope", "public"],
                cwd=source, env=environment, stdout=log, stderr=subprocess.STDOUT, timeout=600, check=False)
            seconds[spec["name"]] = round(time.perf_counter() - started, 1)
            if done.returncode:
                return f"ingestion of {spec['name']} failed; see ingest.log", seconds
    return None, seconds


def apply_fixture_changes(protocol, registry: Path, store: str, pages, outside: Path):
    """The declared differences from what ingestion wrote, which the authorization cases need."""
    config = json.loads(registry.read_text())
    for change in protocol["index"]["changes"]:
        entry = config["scopes"][change["corpus"]]
        if change["op"] == "registry_modality":
            entry["modality"] = change["value"]
            continue
        if change["op"] == "set_payload":
            payload = change["payload"]
        elif change["op"] == "image_outside_roots":
            outside.mkdir(parents=True, exist_ok=True)
            copy = outside / (change["page"].replace("/", "_") + ".png")
            shutil.copyfile(pages[change["page"]][0], copy)
            payload = {"image_path": str(copy)}
        else:
            sys.exit(f"unknown fixture change {change['op']}")
        points = f"{store}/collections/{entry['collection_name']}/points"
        match = {"must": [{"key": "item_id", "match": {"value": change["item_id"]}}]}
        found = get_json(points + "/count", {"filter": match, "exact": True})["result"]["count"]
        if found != 1:
            sys.exit(f"the fixture change expects exactly one item {change['item_id']}, found {found}")
        get_json(points + "/payload?wait=true", {"payload": payload, "filter": match})
    registry.write_text(json.dumps(config, indent=2))


# -- the proxy, the gateway and the cases ---------------------------------------------------------
def for_arm(protocol, arm):
    """The protocol as one arm runs it: its commit, and each case with that arm's expectations."""
    if ("arms" in protocol) != bool(arm):
        sys.exit("--arm is required for a protocol with arms, and only for one")
    if not arm:
        return protocol
    cases = [{**{k: v for k, v in case.items() if k != "arms"}, **case["arms"][arm]} for case in protocol["cases"]]
    return {**protocol, "release_commit": protocol["arms"][arm]["release_commit"], "cases": cases}


def build_proxy(protocol, plans, upstream_ports, out, roots, key=None):
    listeners = []
    for name, spec in protocol["providers"].items():
        ceiling = sum(plan.get(name, 0) for plan in plans)
        models = () if name == "minicpm" else (spec["model"],)
        listeners.append(Listener(name, ("127.0.0.1", upstream_ports[name]), [
            # A paired protocol asks the same thing of two builds, so some requests repeat byte for byte.
            # It has to say so; the per-case and total ceilings still apply.
            Operation("POST", spec["operation"], ceiling=ceiling, models=models,
                      allow_duplicate=bool(protocol.get("paired_requests"))),
            Operation("GET", r"/health|/v1/models|/version", "read", 60)]))
    listeners.append(Listener("qdrant", ("127.0.0.1", upstream_ports["qdrant"]), QDRANT_READS))
    total = sum(sum(plan.values()) for plan in plans)
    return RecordingProxy(listeners, out / "proxy_journal.jsonl", key=key or secrets.token_bytes(32),
                          total_model_ceiling=total, media_roots=roots).start()


def gateway_environment(protocol, proxy, out, approved, key_file, registry, scratch, extra_roots=()):
    vision = protocol["providers"].get("vision", {}).get("model", "")
    return base_environment() | {
        "MMR_MEDIA_ROOTS": os.pathsep.join(map(str, [approved, *extra_roots])), "MMR_API_KEYS_FILE": str(key_file), "MMR_CORPUS_REGISTRY": str(registry),
        "EMBEDDING_SERVICE_URL": proxy.url("embedding"), "RERANKER_SERVICE_URL": proxy.url("reranker"),
        "GENERATION_SERVICE_URL": proxy.url("reader"), "GENERATION_MODEL_ID": protocol["providers"]["reader"]["model"],
        "GENERATION_VISION_URL": proxy.url("vision") if vision else "", "GENERATION_VISION_MODEL_ID": vision,
        "MMR_MINICPMO_BASE_URL": proxy.url("minicpm"),
        "MMR_ENABLE_MINICPMO": "true", "QDRANT_URL": proxy.url("qdrant"),
        "MMR_OUTBOUND_ALLOW_PORTS": ",".join(str(p) for p in proxy.ports.values()),
        "MMR_RERANKER_ENDPOINT_POLICY": "compat_v2_then_v1", "MMR_EVAL_MAX_MODEL_CALLS": "1",
        "MMR_MINICPM_REQUEST_CALL_BUDGET": "1",
        "MMR_PROVIDER_ATTEMPT_RECEIPT_DIR": str(out / "receipts"),
        "MMR_PROVIDER_ATTEMPT_RECEIPT_KEY": secrets.token_hex(32),
        "MAX_ACTIVE_REQUESTS": "1", "MAX_QUEUED_REQUESTS": "1", "REQUEST_DEADLINE_SECONDS": "180",
        "MMR_CLAP_DEVICE": "cpu", "TMPDIR": str(scratch),
    }


def call(port, case, files, api_key):
    body = {"query": case["query"], "request_options": {"include_evidence": True, "include_trace": True,
                                                          **case.get("options", {})}}
    for field in ("corpus_scope", "filters"):
        if field in case:
            body[field] = case[field]
    if "context" in case:
        body["source_context"] = case["context"]
    if "fixture" in case:
        path = files[case["fixture"]][0]
        # video travels as a path; images and recordings as bytes, except when testing a denied path
        inline = case["field"] != "video" and "denied" not in case
        body[case["field"]] = base64.b64encode(path.read_bytes()).decode() if inline else str(path)
    headers = {"Content-Type": "application/json", "X-Request-ID": "acc-" + case["id"]}
    if case.get("key") != "none":
        headers["X-API-Key"] = "wrong-" + api_key[:8] if case.get("key") == "wrong" else api_key
    request = urllib.request.Request(f"http://127.0.0.1:{port}/v1/search", json.dumps(body).encode(), headers)
    try:
        with urllib.request.urlopen(request, timeout=240) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read() or b"{}")


def judge(case, status, reply, attempts, records, files):
    """``gates`` decide what the system did (delivery, fencing, authorization, accounting);
    ``model`` records what the models made of it.  Acceptance needs both."""
    mine = [r for r in records if r.get("case") == case["id"]]
    intents = [r for r in mine if r["event"] == "intent" and r["kind"] == "model"]
    sent, marked = {}, {}
    for record in intents:
        sent.setdefault(record["listener"], set()).update(m["sha256"] for m in record.get("media", []))
        marked.setdefault(record["listener"], set()).update(record.get("markers", []))
    names = lambda value: [value] if isinstance(value, str) else value
    shas = lambda value: {files[n][1] for n in names(value)}
    ceilings, required = case["ceilings"], case.get("required", case["ceilings"])
    gates = {"http": status == case.get("http", 200),
             # no call missing that the case needs, and none beyond the plan (the proxy refuses those first)
             "planned_calls_made": all(required.get(n, 0) <= attempts.get(n, 0) <= ceilings.get(n, 0)
                                       for n in set(attempts) | set(ceilings)),
             "no_refusal": not any(r["event"] == "refused" for r in mine),
             "outcomes_ok": all(r["outcome"] == "RESPONSE_OK" for r in mine if r["event"] == "outcome" and r["kind"] == "model")}
    if case.get("route"):
        gates["route"] = reply.get("route") == case["route"]
    if status == 200:
        posts = (reply.get("usage") or {}).get("generation_model_posts") or {}
        gates["accounting"] = posts.get("total", 0) == sum(attempts.get(n, 0) for n in GENERATION)
    if "delivered" in case:
        gates["media_delivered"] = all(shas(v) <= sent.get(listener, set()) for listener, v in case["delivered"].items())
    if "not_delivered" in case:
        gates["media_withheld"] = all(not shas(v) & sent.get(listener, set()) for listener, v in case["not_delivered"].items())
    if "never_sent" in case:
        gates["media_never_sent"] = not shas(case["never_sent"]) & set().union(set(), *sent.values())
    if "inputs" in case:          # how many documents each of these listeners was handed, in one call
        gates["documents_sent"] = all([r.get("inputs") for r in intents if r["listener"] == listener] == [n]
                                      for listener, n in case["inputs"].items())
    if "public_counts" in case:   # what the response says was withheld from, or handed to, a reader
        gates["delivery_counts"] = all((reply.get("telemetry") or {}).get(key, 0) == value
                                       for key, value in case["public_counts"].items())
    if "sent_markers" in case:
        gates["text_delivered"] = all(set(v) <= marked.get(listener, set()) for listener, v in case["sent_markers"].items())
    if "never_sent_markers" in case:
        gates["text_never_sent"] = not set(case["never_sent_markers"]) & set().union(set(), *marked.values())
    evidence = {str(e.get("candidate_id")): e for e in reply.get("evidence") or []}
    if "evidence_includes" in case:
        gates["evidence_present"] = set(case["evidence_includes"]) <= set(evidence)
    if "evidence_excludes" in case:
        gates["evidence_withheld"] = not set(case["evidence_excludes"]) & set(evidence)
    if "not_cited" in case:       # evidence the answer must not cite, whatever the model said
        gates["not_cited"] = not set(case["not_cited"]) & {str(c.get("candidate_id")) for c in reply.get("citations") or []}
    if "expanded" in case:
        gates["reached_by_expansion"] = all((evidence.get(i, {}).get("metadata") or {}).get("expanded") is True
                                            for i in case["expanded"])
    if "denied" in case:
        gates["denied_never_sent"] = not intents
        gates["refused_to_answer"] = reply.get("abstained") is True
    model = {}
    if case.get("answer"):
        model["answer_matches"] = bool(re.search(case["answer"], reply.get("answer", "")))
    if case.get("answer_absent"):
        model["answer_withholds"] = not re.search(case["answer_absent"], reply.get("answer", ""))
    if "abstain" in case and "denied" not in case:
        model["abstention_as_expected"] = reply.get("abstained") is case["abstain"]
    if case.get("cites"):
        model["cites_expected_source"] = case["cites"] in json.dumps(reply.get("citations", []))
    usage = reply.get("usage") or {}
    cost = {**{key: usage.get(key) for key in ("input_tokens", "output_tokens", "usage_status")},
            "generation_ms": (reply.get("timings_ms") or {}).get("generation_ms"),
            "answer": reply.get("answer"), "cited": [c.get("candidate_id") for c in reply.get("citations") or []]}
    calls = [{"listener": r["listener"], "bytes": r.get("body_bytes"), "fingerprint": str(r.get("body_hmac"))[:16],
              "media": [m["sha256"][:16] for m in r.get("media", [])]} for r in intents]
    return {"id": case["id"], "status": status, "route": reply.get("route"), "attempts": attempts,
            "cost": cost, "calls": calls,
            "gates": gates, "model": model, "passed": all(gates.values()), "model_passed": all(model.values())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["rehearsal", "live"])
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--approve", help="SHA-256 of the approved protocol file")
    parser.add_argument("--protocol", type=Path, default=HERE / "protocol_v4.json")
    parser.add_argument("--phase", choices=["A", "B", "C"])
    parser.add_argument("--arm", help="which commit of a protocol with arms to run")
    parser.add_argument("--qdrant-url", help="an empty, disposable loopback Qdrant to use instead of starting a container")
    args = parser.parse_args()

    raw = args.protocol.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    protocol = for_arm(json.loads(raw), args.arm)
    cases = [c for c in protocol["cases"] if args.phase in (None, c["phase"])]
    if args.mode == "live" and args.approve != digest:
        sys.exit("live execution needs the owner's approval: pass --approve with the SHA-256 of the protocol file")
    args.source = args.source.resolve()
    # A live run is bound to the pinned commit.  A rehearsal calls no real model, so it may check any clean commit.
    head = check_checkout(args.source, protocol["release_commit"], exact=args.mode == "live")
    if head != protocol["release_commit"]:
        print(f"rehearsing {head[:12]}; this protocol pins {protocol['release_commit'][:12]} for live runs")
        protocol = {**protocol, "release_commit": head}
    if args.out.exists():
        sys.exit("--out must be a new directory: a journal is never reused across approvals")
    args.out.mkdir(mode=0o700, parents=True)
    out = args.out.resolve()

    approved, denied = out / "approved_media", out / "outside_media"
    files = fixtures.build(approved, denied)
    folders, pages = fixtures.build_corpora(approved / "corpora")
    files |= {f"page:{name}": value for name, value in pages.items()}
    indexed = {spec["name"] for spec in protocol["index"]["corpora"]}
    build = any(case.get("corpus_scope") in indexed for case in cases)
    build_plan = protocol["index"]["build_ceilings"] if build else {}
    api_key = secrets.token_urlsafe(32)
    key_file = out / "api_keys"
    key_file.write_text(api_key + "\n")
    key_file.chmod(0o600)
    registry = out / "corpus_registry.json"
    shutil.copyfile(args.source / "config" / "corpus_registry.json", registry)

    fakes, proxy, gateway, container, results = [], None, None, None, []
    build_report = {"needed": build}
    # Where ingestion renders PDF pages (inside the checkout): served only if the protocol declares it.
    extra_roots = [args.source / relative for relative in protocol["index"].get("media_dirs", [])]
    for root in extra_roots:
        if root.exists():
            sys.exit(f"{root} already exists: a run builds its corpora from nothing")
    try:
        if args.mode == "rehearsal":
            import fake_providers
            written = {pages[name][1]: fake_providers.words(" ".join(lines))
                       for name, (lines, _) in {**fixtures.SCANS, **fixtures.REPORTS, **fixtures.VARIANTS}.items()}
            ports = {}
            for name in protocol["providers"]:
                fakes.append(fake_providers.start(name, written))
                ports[name] = fakes[-1].server_address[1]
            port, identities = free_port(), "rehearsal: stand-in models"
        else:
            identities = preflight(protocol, {n for case in cases for n in case["ceilings"]} | set(build_plan))
            ports = {name: spec["port"] for name, spec in protocol["providers"].items()}
            port = protocol["gateway_port"]
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", port))           # fails if the port is taken

        ports["qdrant"], container = start_vector_store(protocol["vector_store"]["image"], args.qdrant_url)
        store = f"http://127.0.0.1:{ports['qdrant']}"

        # The gateway hands attachments to MiniCPM as files in its own temporary folder, so the proxy
        # also accepts that folder.  It is private to this run and is not a gateway media root.
        scratch = out / "gateway_tmp"
        scratch.mkdir(mode=0o700)
        proxy = build_proxy(protocol, [build_plan, *(c["ceilings"] for c in cases)], ports, out, [approved, scratch, *extra_roots],
                            key=bytes.fromhex(digest) if args.arm else None)

        if build:
            environment = base_environment() | {
                "EMBEDDING_SERVICE_URL": proxy.url("embedding"), "QDRANT_URL": store,
                "MMR_CORPUS_REGISTRY": str(registry),
                "MMR_MEDIA_ROOTS": os.pathsep.join(map(str, [approved, *extra_roots]))}
            proxy.begin_case(BUILD, build_plan)
            failed, seconds = build_corpora(protocol, args.source, out, folders, registry, environment)
            used = proxy.end_case()
            build_report |= {"attempts": used, "passed": not failed and not proxy.halt_reason and used == build_plan,
                             "failure": failed, "seconds": seconds}
            print(f"{BUILD:22} {'PASS' if build_report['passed'] else 'FAIL'} attempts={used}", flush=True)
            if not build_report["passed"]:
                raise SystemExit("the corpora could not be built; no case was run")
            apply_fixture_changes(protocol, registry, store, pages, denied)

        env = gateway_environment(protocol, proxy, out, approved, key_file, registry, scratch, extra_roots)
        log = (out / "gateway.log").open("w")
        gateway = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "api.main:app", "--host", "127.0.0.1", "--port", str(port)],
            cwd=args.source, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        for _ in range(180):
            if gateway.poll() is not None:
                sys.exit("the gateway exited during startup; see gateway.log")
            try:
                get_json(f"http://127.0.0.1:{port}/health")
                break
            except OSError:
                time.sleep(1)
        for case in cases:
            proxy.begin_case(case["id"], case["ceilings"], watch=case.get("watch"))
            started = time.perf_counter()
            status, reply = call(port, case, files, api_key)
            elapsed_ms = round((time.perf_counter() - started) * 1000.0, 1)
            attempts = proxy.end_case()
            results.append(judge(case, status, reply, attempts, proxy.records, files))
            results[-1]["cost"]["latency_ms"] = elapsed_ms
            (out / f"response_{case['id']}.json").write_text(json.dumps(reply, indent=1))
            print(f"{case['id']:30} {'PASS' if results[-1]['passed'] else 'FAIL'} attempts={attempts} "
                  f"model={results[-1]['model']}", flush=True)
            if proxy.halt_reason or (args.mode == "live" and not results[-1]["passed"]):
                print("stopping:", proxy.halt_reason or "a gate failed", flush=True)
                break
    finally:
        if gateway is not None:
            os.killpg(gateway.pid, signal.SIGTERM)          # only the process this run started
            gateway.wait(timeout=30)
        if proxy is not None:
            proxy.stop()
        for server in fakes:
            server.shutdown()
        stop_vector_store(container)
        key_file.unlink()
        summary = {"mode": args.mode, "arm": args.arm, "protocol_sha256": digest, "release_commit": protocol["release_commit"],
                   "identities": locals().get("identities"), "build": build_report,
                   "model_attempts": proxy.model_attempts if proxy else 0,
                   "halt": proxy.halt_reason if proxy else None, "cases": len(cases), "cases_run": len(results),
                   "gates_passed": sum(r["passed"] for r in results),
                   "model_checks_passed": sum(r["model_passed"] for r in results), "results": results}
        (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"gates {summary['gates_passed']}/{len(cases)}, model checks {summary['model_checks_passed']}/{len(cases)}; "
          f"model attempts {summary['model_attempts']}; halt {summary['halt']}")
    sys.exit(0 if summary["gates_passed"] == summary["model_checks_passed"] == len(cases) else 1)


if __name__ == "__main__":
    main()
