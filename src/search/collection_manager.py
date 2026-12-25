from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Any

from qdrant_client import QdrantClient, models
from .qdrant_service import PersistentQdrantService
from .runtime_paths import indices_dir as runtime_indices_dir

CURRENT_ALIAS_NAME = "search_current"
COLLECTION_PREFIX = "rag_search"
VERSION_PATTERN = re.compile(rf"^{COLLECTION_PREFIX}_v(\d+)$")


class CollectionManager:
    """Manages versioned collections, atomic alias switches, and rollbacks."""

    def __init__(self, service: PersistentQdrantService, indices_dir: Path | str | None = None):
        self.service = service
        self.client: QdrantClient = service.client
        self.indices_dir = runtime_indices_dir(indices_dir if indices_dir is not None else "data/indices")
        self.indices_dir.mkdir(parents=True, exist_ok=True)

    def next_version_name(self) -> str:
        """Generate the next sequential version name, e.g. rag_search_v0001."""
        existing_cols = [c.name for c in self.client.get_collections().collections]
        existing_nums: list[int] = []
        for name in existing_cols:
            m = VERSION_PATTERN.match(name)
            if m:
                existing_nums.append(int(m.group(1)))

        # Also inspect on-disk index manifests
        if self.indices_dir.exists():
            for p in self.indices_dir.iterdir():
                if p.is_dir():
                    m = VERSION_PATTERN.match(p.name)
                    if m:
                        existing_nums.append(int(m.group(1)))

        next_num = max(existing_nums, default=0) + 1
        return f"{COLLECTION_PREFIX}_v{next_num:04d}"

    def next_multimodal_version_name(self, prefix: str = "rag_multimodal") -> str:
        """Generate the next sequential multimodal version name, e.g. rag_multimodal_v0001."""
        existing_cols = [c.name for c in self.client.get_collections().collections]
        pattern = re.compile(rf"^{prefix}_v(\d+)$")
        existing_nums: list[int] = []
        for name in existing_cols:
            m = pattern.match(name)
            if m:
                existing_nums.append(int(m.group(1)))
        if self.indices_dir.exists():
            for p in self.indices_dir.iterdir():
                if p.is_dir():
                    m = pattern.match(p.name)
                    if m:
                        existing_nums.append(int(m.group(1)))
        next_num = max(existing_nums, default=0) + 1
        return f"{prefix}_v{next_num:04d}"

    def get_current_alias_target(self, alias_name: str = CURRENT_ALIAS_NAME) -> str | None:
        """Return the collection name currently pointed to by alias_name, or None."""
        aliases_res = self.client.get_aliases()
        for item in aliases_res.aliases:
            if item.alias_name == alias_name:
                return item.collection_name
        return None

    def promote_alias(self, target_collection: str, alias_name: str = CURRENT_ALIAS_NAME) -> dict[str, Any]:
        """Atomically promote alias_name to point to target_collection."""
        existing_cols = {c.name for c in self.client.get_collections().collections}
        if target_collection not in existing_cols:
            raise ValueError(f"Target collection '{target_collection}' does not exist in Qdrant.")

        current_target = self.get_current_alias_target(alias_name)
        actions = []

        if current_target is not None:
            if current_target == target_collection:
                return {
                    "status": "UNCHANGED",
                    "alias": alias_name,
                    "target": target_collection,
                    "previous_target": current_target,
                }
            actions.append(
                models.DeleteAliasOperation(
                    delete_alias=models.DeleteAlias(alias_name=alias_name)
                )
            )

        actions.append(
            models.CreateAliasOperation(
                create_alias=models.CreateAlias(
                    collection_name=target_collection,
                    alias_name=alias_name,
                )
            )
        )

        self.client.update_collection_aliases(change_aliases_operations=actions)

        # Record alias state transition history in indices_dir
        history_file = self.indices_dir / "alias_history.jsonl"
        with open(history_file, "a", encoding="utf-8") as f:
            entry = {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "action": "PROMOTE",
                "alias": alias_name,
                "previous_target": current_target,
                "new_target": target_collection,
            }
            f.write(json.dumps(entry) + "\n")

        return {
            "status": "SUCCESS",
            "alias": alias_name,
            "target": target_collection,
            "previous_target": current_target,
        }

    def rollback_alias(
        self,
        alias_name: str = CURRENT_ALIAS_NAME,
        target_version: str | None = None,
    ) -> dict[str, Any]:
        """Rollback alias to a specified previous version or the immediate predecessor."""
        current_target = self.get_current_alias_target(alias_name)
        existing_cols = {c.name for c in self.client.get_collections().collections}

        if target_version is not None:
            if target_version not in existing_cols:
                raise ValueError(f"Rollback target collection '{target_version}' does not exist.")
            rollback_target = target_version
        else:
            # Determine predecessor from history or version numbers
            history_file = self.indices_dir / "alias_history.jsonl"
            predecessor = None
            if history_file.exists():
                lines = [json.loads(l) for l in history_file.read_text(encoding="utf-8").strip().splitlines() if l]
                for item in reversed(lines):
                    prev = item.get("previous_target")
                    if prev and prev != current_target and prev in existing_cols:
                        predecessor = prev
                        break

            if predecessor is None:
                # Fall back to highest numerical version that is not current_target
                numbered = []
                for name in existing_cols:
                    m = VERSION_PATTERN.match(name)
                    if m and name != current_target:
                        numbered.append((int(m.group(1)), name))
                if numbered:
                    numbered.sort()
                    predecessor = numbered[-1][1]

            if predecessor is None:
                raise RuntimeError("No previous collection version found to rollback to.")
            rollback_target = predecessor

        res = self.promote_alias(target_collection=rollback_target, alias_name=alias_name)
        res["action"] = "ROLLBACK"
        return res

    def list_versions(self) -> list[dict[str, Any]]:
        """List all versioned collections and their status."""
        current_alias = self.get_current_alias_target()
        cols = self.client.get_collections().collections
        versions = []

        for c in cols:
            m = VERSION_PATTERN.match(c.name)
            if m:
                count = self.service.count_points(c.name)
                versions.append({
                    "collection_name": c.name,
                    "version_number": int(m.group(1)),
                    "points_count": count,
                    "is_current": (c.name == current_alias),
                })

        versions.sort(key=lambda v: v["version_number"])
        return versions

    def delete_version(self, collection_name: str, alias_name: str = CURRENT_ALIAS_NAME) -> bool:
        """Delete an old collection explicitly. Refuses to delete the currently aliased version."""
        current_alias = self.get_current_alias_target(alias_name)
        if collection_name == current_alias:
            raise ValueError(f"Cannot delete collection '{collection_name}' because it is currently active under alias '{alias_name}'.")

        existing_cols = {c.name for c in self.client.get_collections().collections}
        if collection_name not in existing_cols:
            return False

        self.client.delete_collection(collection_name)
        return True

    def save_index_manifest(self, collection_name: str, manifest: dict[str, Any]) -> Path:
        """Write index manifest to data/indices/<collection_name>/manifest.json."""
        manifest_dir = self.indices_dir / collection_name
        manifest_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = manifest_dir / "manifest.json"
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)
        return manifest_path

    def load_index_manifest(self, collection_name: str) -> dict[str, Any] | None:
        manifest_path = self.indices_dir / collection_name / "manifest.json"
        if manifest_path.exists():
            with open(manifest_path, "r", encoding="utf-8") as f:
                return json.load(f)
        return None
