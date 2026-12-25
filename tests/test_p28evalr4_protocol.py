# core_system: tests that audit milestone report files or evaluation scripts were removed from this copy; the full file is in the original RAG_system/tests/.
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/P28_EVAL_R4_test_evidence"

def load(name): return json.loads((OUT / name).read_text())
def rows(name): return [json.loads(x) for x in (OUT / name).read_text().splitlines() if x.strip()]


def test_temporal_iou_arithmetic_contract():
    def iou(a,b):
        inter=max(0.0,min(a[1],b[1])-max(a[0],b[0]))
        union=max(a[1],b[1])-min(a[0],b[0])
        return inter/union if union else 0.0
    assert iou((0,5),(2,7)) == 3/7
    assert 0 <= iou((0,5),(2,7)) <= 1
