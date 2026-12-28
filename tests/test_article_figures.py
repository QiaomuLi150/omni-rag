"""The committed figures are exactly what make_figures.py draws from exhibits.json."""

import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("matplotlib")

FIGURES = Path(__file__).resolve().parents[1] / "docs" / "article" / "figures"


def test_committed_figures_match_the_script(tmp_path):
    subprocess.run([sys.executable, str(FIGURES / "make_figures.py"), "--out", str(tmp_path)], check=True,
                   capture_output=True, timeout=300)
    drawn = sorted(p.name for p in tmp_path.iterdir())
    committed = sorted(p.name for p in FIGURES.iterdir() if p.suffix in (".svg", ".pdf", ".png"))
    assert drawn == committed, "a figure is drawn but not committed, or committed but no longer drawn"
    # SVG and PDF are byte-identical when drawn again; a PNG raster can differ in its last bits between
    # environments, so it is held to the same size instead.
    vector = [name for name in drawn if not name.endswith(".png")]
    stale = [name for name in vector if (tmp_path / name).read_bytes() != (FIGURES / name).read_bytes()]
    assert not stale, f"run make_figures.py and commit the result: {stale}"
    for name in (n for n in drawn if n.endswith(".png")):
        assert (tmp_path / name).read_bytes()[16:24] == (FIGURES / name).read_bytes()[16:24], name  # width, height


def test_wilson_interval_matches_a_known_value():
    # run in a child process: importing the script changes matplotlib's global style
    code = ("import sys; sys.path.insert(0, sys.argv[1]); import make_figures; "
            "print(*(round(v, 3) for v in make_figures.wilson(8, 10)))")
    result = subprocess.run([sys.executable, "-c", code, str(FIGURES)], check=True, capture_output=True, text=True,
                            timeout=120)
    assert result.stdout.split() == ["0.49", "0.943"]
