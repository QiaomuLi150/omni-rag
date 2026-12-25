"""The macOS narration kit: the scripts are exactly the builder's text, and the shell script's control flow works.

macOS's `say`, `afconvert`, `afinfo` and `shasum` are replaced here by shims that write noise bursts (signal fixtures, not speech); the real `say` voice is not exercised on this host.
"""
import json
import os
import shutil
import stat
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from bench.p2_media import NARRATION

KIT = Path(__file__).resolve().parents[1] / "tools" / "p2_narration_mac"

SAY = '''#!{py}
import sys, wave, numpy as np
a = sys.argv[1:]
if a[:2] == ["-v", "?"]:
    print("Alex                en_US    # Most people recognize me by my voice.")
    print("Samantha            en_US    # Hello! My name is Samantha.")
    print("Thomas              fr_FR    # Bonjour")
    sys.exit(0)
opt = {{a[i]: a[i + 1] for i in range(0, len(a) - 1, 2)}}
n = len(open(opt["-f"]).read().split())
y = (np.random.default_rng(1).standard_normal(int(44100 * 0.38 * n)) * 0.1 * 32767).astype("<i2")
with wave.open(opt["-o"], "wb") as w:
    w.setnchannels(1); w.setsampwidth(2); w.setframerate(44100); w.writeframes(y.tobytes())
'''
AFCONVERT = "#!/bin/bash\ncp \"${@: -2:1}\" \"${@: -1}\"\n"
AFINFO = '''#!{py}
import sys, wave
w = wave.open(sys.argv[1])
print("File:           " + sys.argv[1])
print("Data format:     %d ch,  %d Hz, Int16" % (w.getnchannels(), w.getframerate()))
print("estimated duration: %.6f sec" % (w.getnframes() / w.getframerate()))
'''
SHASUM = '#!/bin/bash\nshift 2\nexec sha256sum "$@"\n'
SWVERS = "#!/bin/bash\necho 14.0\n"


@pytest.fixture()
def kit(tmp_path):
    k = tmp_path / "kit"
    shutil.copytree(KIT, k)
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    for name, body in (("say", SAY), ("afconvert", AFCONVERT), ("afinfo", AFINFO), ("shasum", SHASUM), ("sw_vers", SWVERS)):
        p = bin_ / name
        p.write_text(body.format(py=sys.executable) if "{py}" in body else body)
        p.chmod(p.stat().st_mode | stat.S_IXUSR)
    env = {**os.environ, "PATH": f"{bin_}:{os.environ['PATH']}", "P2_KIT_ALLOW_NON_MAC": "1"}
    return k, env


def run(k, env, *args):
    return subprocess.run(["bash", str(k / "generate_narration.sh"), *args], env=env, capture_output=True, text=True, cwd=k)


def test_kit_scripts_are_exactly_the_builders_text_and_match_the_checksums():
    assert sorted(p.stem for p in (KIT / "scripts").glob("N*.txt")) == sorted(NARRATION)
    for sid, text in NARRATION.items():
        assert (KIT / "scripts" / f"{sid}.txt").read_text() == text + "\n"
    r = subprocess.run(["sha256sum", "-c", "SHA256SUMS"], cwd=KIT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_script_generates_15_wavs_and_a_manifest(kit):
    k, env = kit
    r = run(k, env)
    assert r.returncode == 0, r.stdout + r.stderr
    clips = sorted((k / "clips").glob("N*.wav"))
    assert [c.stem for c in clips] == sorted(NARRATION)
    m = json.loads((k / "clips" / "narration_manifest.json").read_text())
    assert m["voice"] == "Samantha" and m["rate_wpm"] == 165 and len(m["clips"]) == 15
    assert all(v["format"] == "mono 44100 Hz" for v in m["clips"].values())
    assert "not a human recording" in m["method"]


def test_edited_script_text_is_refused(kit):
    k, env = kit
    (k / "scripts" / "N11.txt").write_text("After resizing, the table has twenty-nine slots.\n")
    r = run(k, env)
    assert r.returncode != 0 and "SHA256SUMS" in r.stderr
    assert not list((k / "clips").glob("*.wav")) if (k / "clips").exists() else True


def test_unknown_voice_lists_english_voices_and_fails(kit):
    k, env = kit
    r = run(k, env, "--voice", "Nobody")
    assert r.returncode != 0 and "Samantha" in r.stderr and "Thomas" not in r.stderr


def test_script_refuses_a_non_mac_without_the_test_override(kit):
    k, env = kit
    env = {key: v for key, v in env.items() if key != "P2_KIT_ALLOW_NON_MAC"}
    r = run(k, env)
    assert r.returncode != 0 and "macOS" in r.stderr
