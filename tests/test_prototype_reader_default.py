"""The prototype asks for typed JSON answers only when told to.

The live acceptance runs used the plain prompts; the typed contract is opt-in.
The entry point is imported in a child process on a copy of the tree, because
importing it sets environment variables and creates data/prototype.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
PROBE = "import os, api.prototype_main; print('CONTRACT=' + os.environ.get('MMR_READER_TYPED_CONTRACT', ''))"


@pytest.fixture(scope="module")
def tree(tmp_path_factory):
    copy = tmp_path_factory.mktemp("prototype") / "tree"
    for folder in ("api", "config", "src"):
        shutil.copytree(REPO / folder, copy / folder, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    return copy


@pytest.mark.parametrize("setting,contract", [
    (None, ""), ("0", ""), ("1", "typed_answer_citations_v1"), ("true", "typed_answer_citations_v1")])
def test_typed_answers_are_opt_in(tree, setting, contract):
    env = {key: value for key, value in os.environ.items()
           if key not in ("MMR_READER_TYPED_CONTRACT", "MMR_PROTOTYPE_TYPED_READER_CONTRACT")}
    env.update(MMR_PROTOTYPE_API_KEY="k" * 32, PYTHONPATH=os.pathsep.join(filter(None, [str(tree), env.get("PYTHONPATH")])))
    if setting is not None:
        env["MMR_PROTOTYPE_TYPED_READER_CONTRACT"] = setting

    done = subprocess.run([sys.executable, "-c", PROBE], cwd=tree, env=env, capture_output=True, text=True, timeout=120)

    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.strip().splitlines()[-1] == f"CONTRACT={contract}"
