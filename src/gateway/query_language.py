"""Searching an English corpus with a question asked in another language.

The embedding model and the reranker match a German or Italian question to
English report pages noticeably worse than the same question in English. On
the 194 DEV page questions (114 German, 63 Italian, 17 English), retrieving
and reranking with the reasoner's English translation instead of the question
as asked raised candidate recall@20 from 0.681 to 0.746 and nDCG@5 from 0.532
to 0.607 (Goldman Sachs holdout: 0.754 to 0.795 and 0.612 to 0.654), for one
short generation call (median 0.31 s). Fusing the two rankings was worse than
the translation alone.

Only the search uses the translation; the answer is written for the question
as asked.
"""

from __future__ import annotations

import logging
import re
import threading
from collections import OrderedDict
from typing import Any, Callable, Optional, Tuple

logger = logging.getLogger(__name__)

PROMPT = (
    "Translate this question about a company's annual report into English. Keep names, numbers and "
    "financial terms exact. If it is already English, repeat it unchanged. Reply with the question only.\n\n{q}"
)
_WORD = re.compile(r"[^\W\d_]+", re.UNICODE)
_ENGLISH = {
    "the", "of", "and", "what", "which", "how", "is", "are", "was", "were", "did", "does", "do", "in", "to",
    "for", "by", "on", "with", "its", "their", "from", "between", "than", "has", "have", "who", "when",
    "provide", "list", "describe", "identify", "explain", "compare",
}
_OTHER = {
    # German
    "der", "die", "das", "und", "ist", "von", "den", "dem", "des", "wie", "welche", "welcher", "hat", "im",
    "mit", "auf", "für", "zwischen", "als", "sind", "wurde", "nach", "einer", "eine", "geben", "sie",
    # Italian
    "il", "la", "le", "di", "del", "della", "che", "per", "è", "nel", "quali", "quale", "sono", "gli", "dei",
    "delle", "tra", "come", "presso", "fornire",
    # French
    "les", "des", "est", "du", "pour", "dans", "quelle", "quelles", "sont", "avec", "entre", "au", "aux",
    # Spanish / Portuguese
    "el", "los", "las", "que", "para", "es", "en", "del", "cuál", "qual", "quais", "por", "uma", "um",
    "dos", "das", "em", "não", "como", "entre", "foi", "ao", "pelo", "pela", "seu", "sua", "são", "quanto",
    "sobre", "fue", "sus", "su", "según", "cuáles", "qué", "cómo",
}
_ACCENTED = re.compile(r"[àâäáãåçèéêëìíîïñòóôöõùúûüßœæ]", re.IGNORECASE)


def looks_english(text: str) -> bool:
    """True when the question reads as English (no translation needed)."""
    words = [w.lower() for w in _WORD.findall(text)]
    if not words:
        return True
    english = sum(w in _ENGLISH for w in words)
    other = sum(w in _OTHER for w in words)
    if _ACCENTED.search(text) and other >= english:
        return False
    return english >= other


class QueryTranslator:
    """Translates questions for search, once per distinct question (small LRU cache)."""

    def __init__(self, gateway: Callable[[], Any], cache_size: int = 2048, max_tokens: int = 160) -> None:
        self.gateway = gateway  # returns the model gateway to ask
        self.cache_size = cache_size
        self.max_tokens = max_tokens
        self._cache: "OrderedDict[Tuple[str, str], str]" = OrderedDict()
        self._lock = threading.Lock()

    def search_text(self, question: str, language: Optional[str]) -> Tuple[str, str]:
        """The text to search with, and what happened: ASKED / SAME_LANGUAGE / TRANSLATED / CACHED / FAILED."""
        if not language:
            return question, "ASKED"
        if language != "en" or looks_english(question):
            # Only English targets are supported; other languages are searched as asked.
            return question, "SAME_LANGUAGE" if language == "en" else "ASKED"
        key = (language, question)
        with self._lock:
            cached = self._cache.get(key)
            if cached is not None:
                self._cache.move_to_end(key)
                return cached, "CACHED"
        try:
            result = self.gateway().generate(prompt=PROMPT.format(q=question), media=None, max_tokens=self.max_tokens, temperature=0.0)
            text = " ".join(str(result.text or "").split())
        except Exception as exc:  # search with the question as asked
            logger.warning("Query translation failed (%s); searching with the question as asked", exc)
            return question, "FAILED"
        if not text or len(text) > 3 * len(question) + 40:
            return question, "FAILED"
        with self._lock:
            self._cache[key] = text
            while len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
        return text, "TRANSLATED"
