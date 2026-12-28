"""Media authorization: only files inside the approved folders reach a reranker or a reader.

Part of ``ProductionMultimodalController`` (src/gateway/production_controller.py)."""

from __future__ import annotations

from src.gateway.controller_support import (  # noqa: F401
    Any,
    Dict,
    List,
    MediaSettings,
    Optional,
    Path,
    SearchEvidence,
    Sequence,
    Tuple,
    _FRAME_KEYS,
    _IMAGE_SUFFIXES,
    _MEDIA_PATH_METADATA_KEYS,
    _SINGLE_MEDIA_KEYS,
    _TEXT_KEYS,
    _is_request_attachment,
    _media_problem,
    hashlib,
    logger,
    os,
)


class MediaAuthorizationMixin:
    """Media authorization: only files inside the approved folders reach a reranker or a reader."""

    def _media_in_roots(self, value: Optional[str]) -> Optional[str]:
        """A media file named in a corpus item, only when it lies inside MMR_MEDIA_ROOTS.

        The path is resolved first (``..`` and symlinks), so a stored path cannot
        reach outside the media folders.  A corpus's items are written by its
        builder, but what the gateway reads and hands to a model should not
        depend on that.  The files attached to the current request are allowed
        too: they were checked when they were loaded.  MMR_CORPUS_MEDIA_CHECK=0
        turns the check off for in-process harnesses; a served gateway refuses
        to start with it.
        """
        if not value:
            return value
        if os.environ.get("MMR_CORPUS_MEDIA_CHECK", "1").strip().lower() in ("0", "false", "no"):
            return value
        settings = getattr(self, "media_settings", None) or MediaSettings.from_env()
        try:
            real = Path(str(value)).resolve()
        except (OSError, RuntimeError):
            return None
        if settings.allows(real) or _is_request_attachment(real):
            return value
        # Do not retain or log private filesystem paths. A stable digest is
        # sufficient to suppress repeated warnings within this process.
        blocked_key = hashlib.sha256(str(value).encode("utf-8", errors="replace")).hexdigest()
        if blocked_key not in self._blocked_media:
            self._blocked_media.add(blocked_key)
            logger.warning("A corpus media file is outside MMR_MEDIA_ROOTS; it is not served")
        return None

    def _checked_media_reference(self, value: Optional[str]) -> Tuple[Optional[str], str]:
        """Resolve one stored media reference without retaining rejected paths."""
        if not value:
            return None, "NOT_DECLARED"
        resolved = self._resolve_media_path(value)
        approved = self._media_in_roots(resolved)
        if approved is None:
            return None, "UNAUTHORIZED"
        try:
            real = Path(approved).resolve(strict=True)
        except (OSError, RuntimeError):
            return None, "MISSING"
        if not real.is_file():
            return None, "MISSING"
        check_disabled = os.environ.get("MMR_CORPUS_MEDIA_CHECK", "1").strip().lower() in ("0", "false", "no")
        return str(real), "AUTHORIZATION_DISABLED" if check_disabled else "AUTHORIZED"

    def _choose_checked_media_reference(
        self, references: Sequence[Tuple[str, Optional[str]]]
    ) -> Tuple[Optional[str], Dict[str, str]]:
        """Choose the first existing authorized alias and return a path-free status."""
        observations: List[Tuple[Optional[str], str, str]] = []
        for field_name, value in references:
            path, status = self._checked_media_reference(value)
            observations.append((path, status, field_name))
            if path:
                return path, {
                    "authorization": "UNVERIFIED" if status == "AUTHORIZATION_DISABLED" else "ALLOWED",
                    "availability": "PRESENT",
                    "source_field": field_name,
                }
        if any(status == "UNAUTHORIZED" for _, status, _ in observations):
            authorization, availability, reason = "DENIED", "NOT_READ", "MEDIA_OUTSIDE_ALLOWED_ROOTS"
        elif any(status == "MISSING" for _, status, _ in observations):
            authorization, availability, reason = "ALLOWED", "MISSING", "MEDIA_FILE_MISSING"
        else:
            authorization, availability, reason = "NOT_DECLARED", "NOT_PRESENT", "NO_MEDIA_REFERENCE"
        return None, {"authorization": authorization, "availability": availability, "reason_code": reason}

    def _authorize_candidate_media(self, candidate: Dict[str, Any]) -> Dict[str, Any]:
        """``candidate`` with every media reference passed through the folder policy.

        Applied wherever candidates are about to be ranked or read, so that the
        policy does not depend on how a candidate was obtained (index, page
        expansion, audio search, local fallback, cache, replay).  Path aliases
        in metadata are removed; what remains is a checked, resolved path in the
        candidate itself.  A candidate that needs no change is returned as is.
        """
        metadata = dict(candidate.get("metadata") or {})
        aliases = {key: metadata.pop(key) for key in _MEDIA_PATH_METADATA_KEYS if key in metadata}
        sealed = dict(candidate)
        problems: Dict[str, Dict[str, str]] = {}
        modality = str(candidate.get("modality") or metadata.get("modality") or "").upper()

        for key in _SINGLE_MEDIA_KEYS:
            references = [(key, candidate.get(key)), (key, aliases.get(key))]
            if not any(value for _, value in references):
                continue
            path, state = self._choose_checked_media_reference(references)
            sealed[key] = path
            if path is None:
                value = str(candidate.get(key) or aliases.get(key))
                if key in ("image_path", "audio_path", "video_path"):
                    kind = key[: -len("_path")]
                elif Path(value).suffix.lower() in _IMAGE_SUFFIXES:
                    kind = "image"
                else:
                    kind = "audio" if modality == "AUDIO" else "video"
                problems[kind] = state

        for key in _FRAME_KEYS:
            frames = candidate.get(key) or aliases.get(key)
            if not frames:
                continue
            kept: List[str] = []
            refused: List[Dict[str, str]] = []
            for frame in frames:
                path, state = self._choose_checked_media_reference([("frame_path", str(frame))])
                if path:
                    kept.append(path)
                else:
                    refused.append(state)
            sealed[key] = kept
            if refused:
                denied = sum(state.get("authorization") == "DENIED" for state in refused)
                problems["frames"] = {
                    "authorization": "DENIED" if denied else "ALLOWED",
                    "availability": "PRESENT" if kept else ("NOT_READ" if denied else "MISSING"),
                    "available_count": str(len(kept)),
                    "rejected_count": str(denied),
                }

        if not aliases and not problems and all(sealed.get(key) == candidate.get(key) for key in sealed):
            return candidate
        if problems:
            integrity = dict(metadata.get("media_integrity") or {})
            integrity.update(problems)
            integrity.setdefault("provider_consumption", "UNOBSERVABLE")
            metadata["media_integrity"] = integrity
        sealed["metadata"] = metadata
        return sealed

    @staticmethod
    def _has_no_evidence_left(candidate: Dict[str, Any]) -> bool:
        """True when a candidate's media was refused or lost and it has no text to stand on."""
        integrity = (candidate.get("metadata") or {}).get("media_integrity") or {}
        if not any(_media_problem(state) for state in integrity.values()):
            return False
        if any(candidate.get(key) for key in _SINGLE_MEDIA_KEYS + _FRAME_KEYS):
            return False
        return not any(str(candidate.get(key) or "").strip() for key in _TEXT_KEYS)

    def _authorize_evidence_media(self, evidence: Sequence[SearchEvidence]) -> List[Dict[str, str]]:
        """Last check before the reader: drop any evidence path the policy refuses.

        Returns what was dropped (candidate, kind, reason) so that the request
        records it; a path that was there a moment ago is not lost in silence.
        """
        removed: List[Dict[str, str]] = []

        def approved(item: SearchEvidence, kind: str, value: Any) -> bool:
            path, status = self._checked_media_reference(str(value))
            if path is None:
                entry = {
                    "candidate_id": str(item.candidate_id), "kind": kind,
                    "reason": "MEDIA_FILE_MISSING" if status == "MISSING" else "MEDIA_OUTSIDE_ALLOWED_ROOTS",
                }
                if entry not in removed:
                    removed.append(entry)
                return False
            return True

        for item in evidence:
            if item.image_path and not approved(item, "image", item.image_path):
                item.image_path = None
                integrity = dict((item.metadata or {}).get("media_integrity") or {})
                integrity["image"] = {"authorization": "DENIED", "availability": "NOT_READ",
                                      "reason_code": removed[-1]["reason"]}
                item.metadata["media_integrity"] = integrity
            if item.frame_references:
                item.frame_references = [f for f in item.frame_references if approved(item, "frame", f)]
            metadata = item.metadata or {}
            for key in _SINGLE_MEDIA_KEYS:
                if metadata.get(key) and not approved(item, key.replace("_path", ""), metadata[key]):
                    metadata[key] = None
            for key in _FRAME_KEYS:
                if metadata.get(key):
                    metadata[key] = [f for f in metadata[key] if approved(item, "frame", f)]
        return removed
