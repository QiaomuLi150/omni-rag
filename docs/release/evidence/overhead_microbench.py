"""Cost of the media gate per candidate. Run from the corrected tree root: python microbench.py DIR
DIR is where the test images are created (put it on the storage that holds real media)."""
import os, shutil, statistics, sys, tempfile, time
from pathlib import Path
sys.path.insert(0, os.getcwd())
from src.gateway.production_controller import ProductionMultimodalController as C
from src.gateway.request_media import MediaSettings

os.makedirs(sys.argv[1], exist_ok=True)
root = Path(tempfile.mkdtemp(prefix="gate_bench_", dir=sys.argv[1]))
try:
    images = []
    for i in range(50):
        p = root / f"page_{i}.png"; p.write_bytes(b"\x89PNG\r\n\x1a\n" + bytes(64)); images.append(str(p))
    ctrl = C.__new__(C); ctrl.media_settings = MediaSettings(roots=[root.resolve()], max_bytes={})
    text = [{"id": f"t{i}", "content": "x" * 400, "metadata": {"title": "t"}} for i in range(50)]
    image = [{"id": f"i{i}", "content": "x" * 400, "image_path": images[i], "metadata": {}} for i in range(50)]

    def measure(rows, rounds=2000):
        samples = []
        for _ in range(rounds):
            t0 = time.perf_counter_ns()
            for row in rows:
                ctrl._authorize_candidate_media(row)
            samples.append((time.perf_counter_ns() - t0) / len(rows) / 1000.0)
        samples.sort()
        return statistics.median(samples), samples[int(len(samples) * 0.95)]

    for name, rows in (("text candidate", text), ("candidate with one image", image)):
        median, p95 = measure(rows)
        print(f"{name}: median {median:.2f} us, p95 {p95:.2f} us per check")
finally:
    shutil.rmtree(root, ignore_errors=True)
