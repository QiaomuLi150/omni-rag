"""M12 closeout ledger for post-sealing Omni evaluation exposure.

The M6 and M9 seals remain immutable.  This file records the narrow, observed
post-seal exposure caused by later milestone artifacts so future evaluation
selection can exclude the affected IDs without pretending that the old seal
was rewritten or that the raw seal checker passed.

This is an offline check: it reads manifests and text artifacts only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

from research.experiments import omni_m6_manifest as M6

ROOT = Path(__file__).resolve().parents[2]
RAG = ROOT.parent
OUT = ROOT / "docs" / "sdd" / "omni" / "m12"
M6_SEAL = ROOT / "docs" / "sdd" / "omni" / "m6" / "manifest.json"
M9_SEAL = ROOT / "docs" / "sdd" / "omni" / "m9" / "validation_manifest.json"

M11_EVENT = "core_system/docs/sdd/omni/m11/event_feasibility.json"
M12_FUNNEL = "core_system/docs/sdd/omni/m12/evidence_funnel.json"
M14_A_INVENTORY = "core_system/docs/sdd/omni/m14/diagnostic_inventory.json"
M15_A_MANIFEST = "core_system/docs/sdd/omni/m15/m15_a/frozen_manifest_final.json"

M6_M11_AFFECTED = [
    "clotho_clotho_aqa_train_012f9c6027aeb3db51c9b89972948136759a1b0362592c5204780ce0bd6fa1c2",
    "clotho_clotho_aqa_train_0cbf71f771f6db9ca208fe4b87147923315873b86a572d8e3d906184056effb6",
    "clotho_clotho_aqa_train_1f0b8dd153c4e8796e806f1d5f3ae2550c302e9cfb6562b95f6f2630c23d3e8f",
]
M6_M14_AFFECTED = [
    "chartqa_578fd576b09adf9ecd6d",
    "clotho_clotho_aqa_train_20465a8f9d6f4c64475f0432cdaba08f54a987374332a9858659a4166b30715d",
    "docvqa_483",
    "finqa_4c7c4b4975e62f56947329abeb2045639af4c3e0",
    "finqa_537f79a8c70adc0991e403c6a8255cab67c2a094",
]
M6_AFFECTED = sorted(set(M6_M11_AFFECTED) | set(M6_M14_AFFECTED))
M6_RECOMPUTED_ADDED = [
    "chartqa_5a4028bb7fa4e46b0d34",
    "clotho_clotho_aqa_train_02ca6e1c4a95e41b4067c2c868fb061d851f2e4fe933b1783eb68d7e847501d6",
    "clotho_clotho_aqa_train_06764cde7368c22beb2d7f749ae11e9a81dcda220fbab527c176a61c915c16a1",
    "clotho_clotho_aqa_train_0b49d8cb688d0c19094e3c4ab2b87e09f6a2124607b465b761a082f4a20d2ee7",
    "clotho_clotho_aqa_train_1a0fc84d54a806eda126dfb8c5a9db2421c9515a3f7046c740147c1fdefc7c5f",
    "docvqa_1508",
    "finqa_78653cec3e8aa882d22cb4269641cbec2f262209",
    "finqa_b0c15ad539fb732d40f370e7f9c9e0fca061a63f",
]
M6_DRIFT_KEYS = {"cases", "exposure", "pools"}
M9_RECOMPUTED_ADDED = [
    "chartqa_0a077c049e922604b71f",
    "clotho_clotho_aqa_train_038d85f37828fa2b17ea93724ae93eebc0aa5c46a163e4a487081ae6f9337960",
    "clotho_clotho_aqa_train_04b1a7d4d145ac88504d7526ca583bc89cd5c6b3b993d7e888c7a106eb6d4548",
    "clotho_clotho_aqa_train_05d3a7f51b0914d76f774ec6802400e6a51d7a513aafeae1aa7c8ba18c20e632",
    "clotho_clotho_aqa_train_0b49d8cb688d0c19094e3c4ab2b87e09f6a2124607b465b761a082f4a20d2ee7",
    "clotho_clotho_aqa_train_1a785b62d841c7b46882748daa2bb0704555d716c1b77bc13cbeac2c426eeccb",
    "docvqa_1318",
    "finqa_5612370c40b65a099a56ea6a29e4c8b01e970efb",
    "finqa_afe3b7300bdc04d8e45852f8d1c2adea2f637348",
    "scifact_598",
    "tat-qa_addc3cddb5a89dcafdd73c93906859bf",
    # M15-A exposed one previously sealed M9 case; this is the deterministic
    # replacement admitted by the unchanged hash-selection rule.
    "clotho_clotho_aqa_train_0a7a33cbb8838962d851c30ce27d1c21a4533ed70af3c1154f928664a8e66b84",
]
M9_DRIFT_KEYS = {"audio_pool", "availability", "cases", "exclusions", "v1_plan", "v2"}

M9_EXPOSED_BY_ARTIFACT = {
    M11_EVENT: [
        "clotho_clotho_aqa_train_0230f9a19936b3800331d6e22ecacc0ec82f2da98bdfc99a3eca20b4aa23ea49",
        "clotho_clotho_aqa_train_047d0b9beff5d7fd27e79fd603a6e97ff96a38667a6d209642abdb6acacaf4ea",
        "clotho_clotho_aqa_train_06947bd5f9341863bbfe3a3c56413c48bd658651e0b0fb33d63a843be43c70e9",
        "clotho_clotho_aqa_train_1194ea572ddef71ac995079acd3280447e1e68867564a4ffeef18f6623c42ed8",
        "clotho_clotho_aqa_train_1f4c56a56f68596d814b21ed2c8709a0000f8ee7632e91fb020f7e38e3e4acb6",
    ],
    M12_FUNNEL: [
        "chartqa_f5de9692d3248234ac8d",
        "clotho_clotho_aqa_train_00ceb78c235be4b2a0c32eeb561af154caa7c9f018e2bead2aac4a1fc0f73ecf",
        "clotho_clotho_aqa_train_00d2a27ac489545b78730cf32784932355df67173b7b66b2b8bc5936da312682",
        "clotho_clotho_aqa_train_013fcb779d00a51bfe29dbebdca7149c3b96020c980ba76c0c690d49fe0cbb78",
        "clotho_clotho_aqa_train_016586f093f339a0e6a41a841629dd66c3a8c85e8086bfd865c457a306847858",
        "clotho_clotho_aqa_train_05118f5a540652e6536b3f37d56e67ee4f46fc6db103195df4bb6e16d7ef8a1b",
        "clotho_clotho_aqa_train_05a6ca4109e0bd1389757cae21b267d900d3a21e47200dd1feff9a0492384230",
        "clotho_clotho_aqa_train_0a174db894ac4fdc5bdd45acf847ec5e9c5dddd315a341d3b9fd996decfd5745",
        "clotho_clotho_aqa_train_0a28886b2a4c14557c0e1702bfd0d1cf289cf97aadd06441d76dffe58031fe4d",
        "clotho_clotho_aqa_train_0bbe583a927ee09a6beef46de8ef04ebd9c81b19ef8626c1e6e952e5032d575e",
        "clotho_clotho_aqa_train_0c565ec2baa870fb8b7d127634f3e0a1243c9c1d0010f6a355d6cbb536e7181b",
        "clotho_clotho_aqa_train_0e7667f8acb9b56c3a008bfc60537a6c078dd9fb071a013c43af8d5a83811711",
        "clotho_clotho_aqa_train_1194ea572ddef71ac995079acd3280447e1e68867564a4ffeef18f6623c42ed8",
        "clotho_clotho_aqa_train_1205dd6e04141035273d8152aeceb90c83bcfa4a3dbc50b94c15657289caa971",
        "clotho_clotho_aqa_train_123faf262187c1af305e698c9fa1ee2f96d5232cf10530da504d300868b54a10",
        "clotho_clotho_aqa_train_1899803d46dea7da252e1667c05a7bdc1a2b88e09f67b0aae1681fccc9448e25",
        "clotho_clotho_aqa_train_1bab96fe158f29b506b2bbf11fcc464e866388ddb1b6ab2615044d2a001f6aa5",
        "clotho_clotho_aqa_train_1fd011aff516fcb3a35a35140c8e2ba6bdc092e6749c2e08a63247c7394c4fad",
        "clotho_clotho_aqa_train_20c492b758a498edcbbaea79d2f6e5151f4eb6a2554be63fb8ece10abbb65ff1",
        "docvqa_898",
        "finqa_025669e7e8687aafdaabc8e025b539cd0d22b4ee",
        "finqa_41b3d07fb43cbf4d21f4d8b7c513068e01352ded",
        "scifact_718",
        "tat-qa_f79df9930b90247c64af9fcecbf3e797",
    ],
    M15_A_MANIFEST: [
        "clotho_clotho_aqa_train_209ede03e71e24602eaebe8e460ac0d04b749807dd232aa97617256a7fb2eb5b",
    ],
}


def _m14_a_inventory_case_ids() -> List[str]:
    path = ROOT / M14_A_INVENTORY.removeprefix("core_system/")
    if not path.is_file():
        return []
    data = json.loads(path.read_text())
    return sorted({row["case_id"] for row in data.get("cases", [])})


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _all_m9_exposed() -> List[str]:
    return sorted({cid for ids in M9_EXPOSED_BY_ARTIFACT.values() for cid in ids})


def _current_omni_paths(case_ids: Iterable[str]) -> Dict[str, List[str]]:
    ledger = M6.exposure_ledger(set(case_ids))
    wanted = set(M6_AFFECTED) | set(_all_m9_exposed())
    target_paths = (M11_EVENT, M12_FUNNEL, M14_A_INVENTORY, M15_A_MANIFEST)
    current = {
        cid: sorted(p for p in (ledger.get(cid, {}).get("omni") or []) if p in target_paths)
        for cid in wanted
    }
    # ``exposure_ledger`` intentionally keeps a compact first-six artifact
    # list for ordinary M6 selection diagnostics.  That truncation is not
    # safe for this integrity record: a later artifact can hide an earlier
    # named post-seal source and make the ledger appear to drift.  Re-scan
    # only the three explicitly recorded post-seal artifacts, without
    # broadening exposure detection or inspecting any reserved FINAL data.
    for relative in target_paths:
        path = ROOT / relative.removeprefix("core_system/")
        if not path.is_file():
            continue
        try:
            text = path.read_text(errors="ignore")
        except OSError:
            continue
        mentioned = set(M6.ID_RX.findall(text))
        for cid in wanted & mentioned:
            current.setdefault(cid, []).append(relative)
    return {cid: sorted(set(paths)) for cid, paths in current.items()}


def _selection_delta(old: Dict[str, Any], fresh: Dict[str, Any]) -> Tuple[set[str], List[str], List[str]]:
    changed = {k for k in set(old) | set(fresh) if old.get(k) != fresh.get(k)}
    old_ids = {c["id"] for c in old["cases"]}
    fresh_ids = {c["id"] for c in fresh["cases"]}
    return changed, sorted(fresh_ids - old_ids), sorted(old_ids - fresh_ids)


def m6_drift_is_only_recorded_exposure() -> bool:
    old = json.loads((M6.OUT / "manifest.json").read_text())
    fresh = M6.build()
    changed, added, removed = _selection_delta(old, fresh)
    return changed == M6_DRIFT_KEYS and added == sorted(M6_RECOMPUTED_ADDED) and removed == sorted(M6_AFFECTED)


def m9_drift_is_only_recorded_exposure() -> bool:
    from research.experiments import omni_m9_validation as M9

    old = json.loads((M9.OUT / "validation_manifest.json").read_text())
    fresh = M9.build()
    changed, added, removed = _selection_delta(old, fresh)
    return changed == M9_DRIFT_KEYS and added == sorted(M9_RECOMPUTED_ADDED) and removed == sorted(_all_m9_exposed())


def build() -> Dict[str, Any]:
    m6_manifest = json.loads(M6_SEAL.read_text())
    m9_manifest = json.loads(M9_SEAL.read_text())
    m6_ids = {c["id"] for c in m6_manifest["cases"]}
    m9_ids = {c["id"] for c in m9_manifest["cases"]}
    # The three M6 IDs are the cases that moved in the *recomputed* selection,
    # not cases present in the old frozen manifest.  The ledger therefore uses
    # the full DEV ID universe when checking them.
    current = _current_omni_paths({c["case_id"] for c in M6.load_dev()})
    return {
        "schema": "omni.m12_exposure_integrity/v1",
        "purpose": "Record genuine post-sealing exposure without rewriting historical seals, labels, results or case IDs.",
        "original_seals_unchanged": True,
        "historical_seals": {
            "m6": {"path": str(M6_SEAL.relative_to(ROOT)), "sha256": _sha(M6_SEAL)},
            "m9": {"path": str(M9_SEAL.relative_to(ROOT)), "sha256": _sha(M9_SEAL)},
        },
        "classification": "genuine_post_sealing_case_exposure",
        "m11_event_artifact_status": "The event artifact is tracked in the current tree, but was added after the M9 seal; it is not evidence that the original seal was wrong.",
        "m14_a_inventory_status": "The M14-A inventory is a new historical diagnostic artifact; its named cases are development-exposed and are not eligible for future validation selection.",
        "post_seal_artifacts": {
            M11_EVENT: {"role": "M11 event feasibility artifact", "case_ids": sorted(set(M6_M11_AFFECTED) | set(M9_EXPOSED_BY_ARTIFACT[M11_EVENT]))},
            M12_FUNNEL: {"role": "M12 evidence-funnel summary derived from the saved V2a export", "case_ids": sorted(M9_EXPOSED_BY_ARTIFACT[M12_FUNNEL])},
            M14_A_INVENTORY: {"role": "M14-A frozen historical diagnostic inventory", "case_ids": _m14_a_inventory_case_ids()},
            M15_A_MANIFEST: {"role": "M15-A frozen end-to-end baseline manifest", "case_ids": sorted(M9_EXPOSED_BY_ARTIFACT[M15_A_MANIFEST])},
        },
        "m6_affected_case_ids": sorted(M6_AFFECTED),
        "m9_affected_case_ids": _all_m9_exposed(),
        "m14_a_inventory_case_ids": _m14_a_inventory_case_ids(),
        "current_target_artifact_paths": current,
        "future_eligibility": {
            "m6_affected": {"eligible": False, "reason": "post_seal_artifact_exposure; retain as historical regression only"},
            "m9_affected": {"eligible": False, "reason": "post_seal_artifact_exposure; retain original sealed results but exclude from future validation selection"},
            "m14_a_inventory": {"eligible": False, "reason": "diagnostic inventory exposure; retain as historical regression only and exclude from future validation selection"},
        },
        "not_rewritten": ["original sealed case IDs", "gold labels", "historical results", "M6 manifest.json", "M9 validation_manifest.json"],
    }


def check() -> Tuple[bool, str]:
    path = OUT / "exposure_integrity.json"
    sha_path = OUT / "EXPOSURE_INTEGRITY.sha256"
    if not path.is_file() or not sha_path.is_file():
        return False, "the committed exposure-integrity artifact is missing"
    recorded = sha_path.read_text().split()[0]
    if _sha(path) != recorded:
        return False, "exposure_integrity.json changed after it was recorded"
    data = json.loads(path.read_text())
    if data.get("historical_seals", {}).get("m6", {}).get("sha256") != _sha(M6_SEAL) or data.get("historical_seals", {}).get("m9", {}).get("sha256") != _sha(M9_SEAL):
        return False, "an original M6/M9 sealed manifest changed"
    current = _current_omni_paths({c["case_id"] for c in M6.load_dev()})
    expected = {k: sorted(v) for k, v in data["current_target_artifact_paths"].items()}
    if current != expected:
        return False, "the current post-seal artifact exposure differs from the recorded ledger"
    if data.get("classification") != "genuine_post_sealing_case_exposure" or not data.get("original_seals_unchanged"):
        return False, "the exposure classification or seal-preservation flag is invalid"
    return True, "post-seal exposure is recorded; original M6/M9 seals remain unchanged"


def write(data: Dict[str, Any]) -> str:
    OUT.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, indent=1, sort_keys=True, ensure_ascii=False) + "\n"
    path = OUT / "exposure_integrity.json"
    path.write_text(text)
    digest = hashlib.sha256(text.encode()).hexdigest()
    (OUT / "EXPOSURE_INTEGRITY.sha256").write_text(f"{digest}  exposure_integrity.json\n")
    return digest


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("build", "check"))
    args = parser.parse_args(argv)
    if args.command == "build":
        print(write(build()))
        return 0
    ok, msg = check()
    print(("OK: " if ok else "FAIL: ") + msg)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
