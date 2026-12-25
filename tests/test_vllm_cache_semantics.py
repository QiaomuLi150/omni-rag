"""What the deployed vLLM (0.28.0, the version serving :8003) does with cache_salt, checked offline against its own code.

The probes import vLLM's request model and block hasher in a subprocess with the GPU hidden; nothing contacts a server.
Skipped where the serving venv is absent."""

import json
import subprocess
from pathlib import Path

import pytest

VENV = Path("/mnt/example/user/.venv-vllm/bin/python")
PROBES = Path(__file__).resolve().parents[1] / "bench" / "vllm_offline_probes"
pytestmark = pytest.mark.skipif(not VENV.exists(), reason="serving venv not present")


def _run(name):
    out = subprocess.run([str(VENV), "-I", str(PROBES / name)], capture_output=True, text=True, timeout=180, env={"CUDA_VISIBLE_DEVICES": "", "PATH": "/usr/bin:/bin"})
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_the_deployed_version_is_the_one_probed():
    meta = list(VENV.parents[1].glob("lib/python*/site-packages/vllm-*.dist-info"))
    assert meta and meta[0].name.startswith("vllm-0.28.0")


def test_a_salt_changes_every_block_hash_of_the_prompt_and_equal_salts_agree():
    r = _run("salt_probe.py")
    assert r["same_salt_identical"] and r["different_salt_every_block_differs"] and r["salt_vs_none_every_block_differs"] and r["no_salt_identical_across_requests"]


def test_cache_salt_is_a_declared_field_and_a_misspelling_is_silently_ignored():
    r = _run("request_probe.py")
    assert r["declared_field_parsed"] and r["misspelled_field_silently_ignored"], "so only the server's own counters can show that the salt took effect"
    assert r["empty_salt"].startswith("rejected")
