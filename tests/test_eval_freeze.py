"""The frozen candidate pipeline (config/eval_candidate_1.json) must match the tree.  A failure here means a file the held-out evaluation depends on was changed after the freeze: declare a new candidate
(`python -m bench.eval_freeze write`, a new tag, a CHANGELOG entry) or revert; never evaluate on a pipeline that is not the frozen one."""

import json

from bench import eval_freeze as ef


def test_candidate_1_matches_its_own_committed_snapshot():
    """Candidate 1 (the M6 stack, Qwen3-VL-8B) is verified against the commit it was frozen for, not against the moving tree: the tree now carries candidate 2 (Qwen3.5), see test_omni_m8."""
    import subprocess
    import sys

    r = subprocess.run([sys.executable, "-m", "bench.eval_freeze", "snapshot"], cwd=ef.ROOT, capture_output=True, text=True, env={**__import__("os").environ, "PYTHONPATH": str(ef.ROOT)})
    assert r.returncode == 0, r.stdout + r.stderr


def test_candidate_2_matches_its_own_committed_snapshot():
    import subprocess
    import sys

    r = subprocess.run([sys.executable, "-m", "bench.eval_freeze", "snapshot", "--candidate", "2"], cwd=ef.ROOT, capture_output=True, text=True, env={**__import__("os").environ, "PYTHONPATH": str(ef.ROOT)})
    assert r.returncode == 0, r.stdout + r.stderr


def test_the_manifest_covers_the_pipeline_and_the_corrected_policy():
    frozen = json.loads(ef.MANIFEST.read_text())
    files = frozen["files_sha256"]
    for must in ("src/lectures/mvp.py", "src/lectures/av_select.py", "src/lectures/reader.py", "src/lectures/http_service.py", "src/gateway/vllm_provider.py", "api/routes/lecture.py"):
        assert must in files and len(files[must]) == 64
    d = frozen["defaults"]
    assert d["constants"]["av_select"]["MIN_MOMENT_OVERLAP_S"] == 2.0 and d["service_provider"]["max_retries"] == 0 and d["service_provider"]["resend_on_500"] is False
    assert d["pack_config"]["max_images"] == 8 and frozen["models"]["embedding"]["model_revision"]


def test_every_listed_environment_knob_is_still_read_by_the_code():
    text = "\n".join((ef.ROOT / p).read_text() for p in ("src/lectures/http_service.py", "api/main.py", "src/lectures/avsync.py", "src/gateway/vllm_provider.py", "api/dependencies.py", "api/admission.py", "api/middleware.py", "src/gateway/request_media.py")
                     if (ef.ROOT / p).exists())
    missing = [k for k in ef.ENVIRONMENT if k not in text]
    assert not missing, f"listed but not found in the code: {missing}"
