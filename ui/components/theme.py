"""The look of the prototype page: colours, header, status pills and the step timeline.

Colours follow the README banner and the figures in docs/article/figures: Okabe-Ito blue for the request path,
vermilion for the answer, and GitHub's light greys for surfaces and borders. Everything here is presentation only;
the page's text, widgets and requests are unchanged by it.

All HTML is built from escaped strings and drawn with ``st.html``, which renders in the page without scripts.
"""

from __future__ import annotations

import base64
from html import escape
from typing import Any, Iterable

import streamlit as st

INK, MUTED, BORDER, SURFACE, PAPER = "#1f2328", "#59636e", "#d0d7de", "#f6f8fa", "#ffffff"
ACCENT, ACCENT_SOFT, ANSWER, ANSWER_SOFT = "#0072b2", "#e3f1fa", "#d55e00", "#fcebe0"
GOOD, GOOD_SOFT, WARN, WARN_SOFT, BAD, BAD_SOFT = "#1a7f37", "#dafbe1", "#9a6700", "#fff8c5", "#cf222e", "#ffebe9"
FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', 'Noto Sans', Helvetica, Arial, sans-serif"
MONO = "ui-monospace, SFMono-Regular, 'SF Mono', Menlo, Consolas, 'Liberation Mono', monospace"

REPOSITORY_URL = "https://github.com/QiaomuLi150/omni-rag"

_CSS = f"""
<style>
:root {{
  --omni-ink: {INK}; --omni-muted: {MUTED}; --omni-border: {BORDER}; --omni-surface: {SURFACE};
  --omni-paper: {PAPER}; --omni-accent: {ACCENT}; --omni-accent-soft: {ACCENT_SOFT};
  --omni-answer: {ANSWER}; --omni-answer-soft: {ANSWER_SOFT};
}}
header[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1360px; }}

/* Header card, drawn like the README banner. */
.st-key-omni_hero {{
  background: var(--omni-surface); border: 1px solid var(--omni-border); border-radius: 18px;
  padding: 28px 32px 24px 32px;
}}
.st-key-omni_hero h1 {{
  font-size: 2.75rem; font-weight: 700; letter-spacing: -0.02em; line-height: 1.1; padding: 0.2rem 0 0.4rem 0;
  color: var(--omni-ink);
}}
.omni-eyebrow {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }}
.omni-pitch {{ font-size: 1.15rem; color: var(--omni-ink); margin: 0 0 14px 0; line-height: 1.45; }}
.omni-modalities {{ display: flex; flex-wrap: wrap; gap: 8px; }}
.omni-modality {{
  display: inline-flex; align-items: center; gap: 7px; padding: 6px 12px; border-radius: 999px;
  background: var(--omni-paper); border: 1px solid var(--omni-border); color: var(--omni-ink);
  font-size: 0.86rem; font-weight: 500;
}}
.omni-flow {{ display: flex; flex-direction: column; gap: 10px; }}
.omni-flow-step {{
  display: flex; gap: 12px; align-items: flex-start; background: var(--omni-paper);
  border: 1px solid var(--omni-border); border-radius: 12px; padding: 11px 14px;
}}
.omni-flow-step .num {{
  flex: none; width: 26px; height: 26px; border-radius: 50%; background: var(--omni-accent-soft);
  color: var(--omni-accent); font-weight: 700; font-size: 0.85rem; display: flex; align-items: center;
  justify-content: center;
}}
.omni-flow-step.answer .num {{ background: var(--omni-answer-soft); color: var(--omni-answer); }}
.omni-flow-step b {{ display: block; color: var(--omni-ink); font-size: 0.93rem; }}
.omni-flow-step span {{ color: var(--omni-muted); font-size: 0.84rem; }}

/* Pills and chips. */
.omni-pill {{
  display: inline-flex; align-items: center; gap: 6px; padding: 3px 11px; border-radius: 999px;
  font-size: 0.78rem; font-weight: 600; letter-spacing: 0.02em; border: 1px solid transparent; white-space: nowrap;
}}
.omni-pill::before {{ content: ""; width: 7px; height: 7px; border-radius: 50%; background: currentColor; }}
.omni-pill.plain::before {{ display: none; }}
.omni-pill.accent {{ color: {ACCENT}; background: {ACCENT_SOFT}; border-color: #b6dcf1; }}
.omni-pill.answer {{ color: {ANSWER}; background: {ANSWER_SOFT}; border-color: #f4c9ab; }}
.omni-pill.good {{ color: {GOOD}; background: {GOOD_SOFT}; border-color: #aceebb; }}
.omni-pill.warn {{ color: {WARN}; background: {WARN_SOFT}; border-color: #eed888; }}
.omni-pill.bad {{ color: {BAD}; background: {BAD_SOFT}; border-color: #ffcecb; }}
.omni-pill.muted {{ color: {MUTED}; background: {PAPER}; border-color: {BORDER}; }}
.omni-meta {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin: 2px 0 4px 0; }}
.omni-meta code {{ font-size: 0.78rem; background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 6px;
  padding: 1px 6px; color: {INK}; }}
.omni-label {{
  font-size: 0.74rem; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase; color: {MUTED};
  margin: 0 0 6px 0;
}}

/* Cards. */
.st-key-omni_compose, .st-key-omni_ingest_form, .st-key-omni_empty {{
  background: var(--omni-paper); border: 1px solid var(--omni-border); border-radius: 16px; padding: 22px 24px;
}}
.st-key-omni_empty {{ background: var(--omni-surface); border-style: dashed; }}
.st-key-omni_answer_card {{
  background: var(--omni-paper); border: 1px solid var(--omni-border); border-left: 5px solid var(--omni-answer);
  border-radius: 14px; padding: 18px 22px;
}}
.st-key-omni_answer_card [data-testid="stMarkdownContainer"] p {{ font-size: 1.08rem; line-height: 1.6; }}
[class*="st-key-omni_corpus_"] {{
  background: var(--omni-paper); border: 1px solid var(--omni-border); border-radius: 14px; padding: 16px 18px;
}}
.omni-corpus-scope {{ font-family: {MONO}; font-size: 0.8rem; color: {INK}; word-break: break-all; }}
.omni-corpus-desc {{ color: {MUTED}; font-size: 0.88rem; margin-top: 6px; }}

/* Metrics as cards. */
[data-testid="stMetric"] {{
  background: var(--omni-paper); border: 1px solid var(--omni-border); border-radius: 12px; padding: 12px 16px;
}}
[data-testid="stMetricLabel"] p {{
  font-size: 0.74rem !important; font-weight: 700; letter-spacing: 0.06em; text-transform: uppercase;
  color: var(--omni-muted);
}}
[data-testid="stMetricValue"] {{ font-size: 1.3rem; font-weight: 650; color: var(--omni-ink); }}
[data-testid="stMetricValue"] > div {{ white-space: normal; overflow-wrap: anywhere; line-height: 1.25; }}

/* Tabs, expanders, question-source picker. */
.stTabs [data-baseweb="tab-list"] {{ gap: 6px; border-bottom: 1px solid var(--omni-border); }}
.stTabs [data-baseweb="tab"] {{ padding: 10px 14px; }}
.stTabs [data-baseweb="tab"] p {{ font-size: 0.98rem; font-weight: 600; }}
[data-testid="stExpander"] details {{ border-radius: 12px; border-color: var(--omni-border); background: var(--omni-paper); }}
[data-testid="stExpander"] summary p {{ font-weight: 600; }}
.st-key-question_source div[role="radiogroup"] {{ gap: 6px; flex-wrap: wrap; }}
.st-key-question_source div[role="radiogroup"] > label {{
  margin: 0; padding: 4px 11px; border: 1px solid var(--omni-border); border-radius: 999px;
  background: var(--omni-paper);
}}
.st-key-question_source div[role="radiogroup"] > label:has(input:checked) {{
  border-color: var(--omni-accent); background: var(--omni-accent-soft);
}}
.st-key-question_source div[role="radiogroup"] > label p {{ font-size: 0.86rem; }}
.st-key-question_source div[role="radiogroup"] > label:has(input:checked) p {{ color: var(--omni-accent); font-weight: 600; }}
.st-key-question_source div[role="radiogroup"] > label > div:first-child {{ display: none; }}
[class*="st-key-omni_example_"] button {{
  border-radius: 999px; font-size: 0.85rem; padding: 2px 12px; min-height: 0;
}}

/* Request timeline. */
.omni-trace {{ display: flex; flex-direction: column; gap: 8px; margin: 4px 0 14px 0; }}
.omni-trace-row {{ display: grid; grid-template-columns: 26px minmax(180px, 2.2fr) 2fr 70px; gap: 10px;
  align-items: center; font-size: 0.86rem; }}
.omni-trace-row .n {{ width: 24px; height: 24px; border-radius: 50%; background: {ACCENT_SOFT}; color: {ACCENT};
  font-weight: 700; font-size: 0.78rem; display: flex; align-items: center; justify-content: center; }}
.omni-trace-row .act {{ font-family: {MONO}; font-size: 0.8rem; color: {INK}; overflow-wrap: anywhere; }}
.omni-trace-row .act small {{ display: block; font-family: {FONT}; color: {MUTED}; font-size: 0.74rem;
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
.omni-trace-row .track {{ height: 10px; background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 999px;
  overflow: hidden; }}
.omni-trace-row .bar {{ height: 100%; background: {ACCENT}; border-radius: 999px; }}
.omni-trace-row.abstain .bar {{ background: {MUTED}; }}
.omni-trace-row.degraded .bar {{ background: {WARN}; }}
.omni-trace-row .ms {{ text-align: right; color: {MUTED}; font-variant-numeric: tabular-nums; }}

/* Sidebar. */
section[data-testid="stSidebar"] {{ border-right: 1px solid var(--omni-border); }}
.omni-brand {{ display: flex; gap: 11px; align-items: center; margin: 4px 0 18px 0; }}
.omni-brand b {{ display: block; font-size: 1.12rem; color: {INK}; letter-spacing: -0.01em; }}
.omni-brand span {{ color: {MUTED}; font-size: 0.82rem; }}
.omni-status {{ display: flex; flex-direction: column; gap: 7px; margin: 2px 0 12px 0; }}
.omni-status-row {{ display: flex; justify-content: space-between; align-items: center; gap: 8px; font-size: 0.86rem;
  color: {INK}; }}
.omni-status-row code {{ font-size: 0.76rem; background: {PAPER}; border: 1px solid {BORDER}; border-radius: 6px;
  padding: 1px 6px; }}
.omni-note {{ background: {PAPER}; border: 1px solid {BORDER}; border-left: 4px solid {ACCENT}; border-radius: 10px;
  padding: 10px 12px; font-size: 0.84rem; color: {INK}; line-height: 1.45; }}
.omni-note b {{ display: block; margin-bottom: 2px; }}
.omni-links {{ display: flex; flex-wrap: wrap; gap: 6px 14px; font-size: 0.84rem; margin-top: 6px; }}
.omni-links a {{ color: {ACCENT}; text-decoration: none; font-weight: 600; }}
.omni-footer {{ margin-top: 28px; padding-top: 14px; border-top: 1px solid {BORDER}; color: {MUTED};
  font-size: 0.82rem; display: flex; justify-content: space-between; flex-wrap: wrap; gap: 8px; }}
.omni-footer a {{ color: {ACCENT}; text-decoration: none; }}
</style>
"""

_ICON_STROKE = 'fill="none" stroke="{c}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"'


def icon(kind: str, colour: str = ACCENT, size: int = 16) -> str:
    """The banner's 18 x 18 line icons, scaled to ``size`` pixels."""
    s = _ICON_STROKE.format(c=colour)
    body = {
        "text": f'<path {s} d="M2 4h14M2 9h14M2 14h9"/>',
        "documents": f'<path {s} d="M4 1h7l5 5v11h-12z M11 1v5h5 M7 10h6 M7 13.5h6"/>',
        "images": (f'<rect {s} x="1" y="2" width="16" height="14" rx="2"/>'
                   f'<path {s} d="M2 14l4.5-5 4 4 2.5-2.5 3.5 3.5"/><circle cx="12.5" cy="6.5" r="1.6" fill="{colour}"/>'),
        "audio": "".join(f'<path {s} d="M{x} {top}V{bottom}"/>'
                         for x, top, bottom in [(1, 7, 11), (5, 3, 15), (9, 6, 12), (13, 2, 16), (17, 7, 11)]),
        "video": f'<rect {s} x="1" y="3" width="16" height="12" rx="2"/><path d="M7.5 6v6l5-3z" fill="{colour}"/>',
    }.get(kind, f'<circle {s} cx="9" cy="9" r="7"/>')
    return _svg_img(f'<svg xmlns="http://www.w3.org/2000/svg" width="18" height="18" viewBox="0 0 18 18">{body}</svg>', size)


def _svg_img(svg: str, size: int) -> str:
    """An SVG as an <img>: st.html keeps images but removes inline SVG."""
    data = base64.b64encode(svg.encode("utf-8")).decode("ascii")
    return f'<img src="data:image/svg+xml;base64,{data}" width="{size}" height="{size}" alt="" style="flex:none">'


def _mark(size: int = 36) -> str:
    """The app mark: a query dot joined to three evidence dots, the last one the answer."""
    return _svg_img(
        '<svg xmlns="http://www.w3.org/2000/svg" width="36" height="36" viewBox="0 0 36 36">'
        f'<rect x="0.5" y="0.5" width="35" height="35" rx="9" fill="{ACCENT_SOFT}" stroke="#b6dcf1"/>'
        f'<path d="M10 18h7M17 18l7-7M17 18h7M17 18l7 7" stroke="{ACCENT}" stroke-width="2" stroke-linecap="round"/>'
        f'<circle cx="10" cy="18" r="3.2" fill="{ACCENT}"/><circle cx="24.5" cy="10.5" r="2.6" fill="{ACCENT}"/>'
        f'<circle cx="24.5" cy="25.5" r="2.6" fill="{ACCENT}"/><circle cx="26" cy="18" r="3.4" fill="{ANSWER}"/></svg>',
        size,
    )


def apply() -> None:
    """Add the page's stylesheet. Call once per run, before anything is drawn."""
    st.html(_CSS)


def pill(text: str, tone: str = "muted", dot: bool = True) -> str:
    return f'<span class="omni-pill {tone}{"" if dot else " plain"}">{escape(text)}</span>'


def outcome_tone(response: dict[str, Any]) -> str:
    """Colour for the answer status: green answered, amber declined, red failed."""
    status = str(response.get("outcome_class") or response.get("outcome") or response.get("status") or "").upper()
    if status in {"DEPENDENCY_FAILURE", "REQUEST_FAILED"} or "FAIL" in status or "ERROR" in status:
        return "bad"
    if response.get("abstained") or "ABSTAIN" in status:
        return "warn"
    if status.startswith("ANSWERED"):
        return "good"
    return "muted"


def demo_mode() -> bool:
    """True when the page runs in the CPU demonstration with stand-in models (deploy/standins/run_demo.sh)."""
    import os

    return os.getenv("OMNI_RAG_DEMO_MODE", "").strip().lower() == "standin"


def hero_intro() -> None:
    """Badges and pitch above the title's subtitle; the title itself stays an ``st.title``."""
    badges = [pill("Multimodal RAG", "accent", dot=False), pill("Prototype console", "muted", dot=False)]
    if demo_mode():
        badges.append(pill("Demo · stand-in models", "answer"))
    st.html(f'<div class="omni-eyebrow">{"".join(badges)}</div>')


def hero_body() -> None:
    modalities = "".join(
        f'<span class="omni-modality">{icon(kind)}{label}</span>'
        for kind, label in [("text", "Text"), ("documents", "Documents"), ("images", "Images"),
                            ("audio", "Audio"), ("video", "Video")]
    )
    st.html(
        '<p class="omni-pitch">Multimodal RAG that tracks evidence from retrieval to the model, and cites it.</p>'
        f'<div class="omni-modalities">{modalities}</div>'
    )


def hero_flow() -> None:
    steps = [
        ("1", "Add data", "Upload text, PDFs, images, audio or video", ""),
        ("2", "Retrieve evidence", "Pick a corpus or attach media", ""),
        ("3", "Review the answer", "Citations, evidence sent, step times", "answer"),
    ]
    st.html('<div class="omni-flow">' + "".join(
        f'<div class="omni-flow-step {extra}"><div class="num">{n}</div><div><b>{escape(title)}</b>'
        f'<span>{escape(text)}</span></div></div>' for n, title, text, extra in steps) + "</div>")


def sidebar_brand() -> None:
    st.html(f'<div class="omni-brand">{_mark()}<div><b>Omni-RAG</b><span>Prototype console</span></div></div>')


def label(text: str) -> None:
    st.html(f'<div class="omni-label">{escape(text)}</div>')


def status_rows(rows: Iterable[tuple[str, str]]) -> None:
    """Sidebar rows of (name, right-hand HTML); the right side is built by the caller from escaped parts."""
    st.html('<div class="omni-status">' + "".join(
        f'<div class="omni-status-row"><span>{escape(name)}</span>{value}</div>' for name, value in rows) + "</div>")


def note(title: str, text: str) -> None:
    st.html(f'<div class="omni-note"><b>{escape(title)}</b>{escape(text)}</div>')


def links() -> None:
    st.html(
        f'<div class="omni-links"><a href="{REPOSITORY_URL}" target="_blank" rel="noopener">Repository</a>'
        f'<a href="{REPOSITORY_URL}/tree/main/docs" target="_blank" rel="noopener">Documentation</a>'
        f'<a href="{REPOSITORY_URL}/blob/main/docs/DEMONSTRATION_GUIDE.md" target="_blank" rel="noopener">Demo guide</a></div>'
    )


def answer_header(response: dict[str, Any], status: str, route: str) -> None:
    st.html(
        '<div class="omni-meta">'
        f'<span class="omni-label" style="margin:0 6px 0 0">Answer</span>'
        f'{pill(status, outcome_tone(response))}{pill(route, "accent", dot=False)}</div>'
    )


def trace_timeline(steps: list[dict[str, Any]]) -> None:
    """One row per public pipeline step, with a bar scaled to the slowest step."""
    times = [float(step.get("latency_ms") or 0.0) for step in steps]
    slowest = max(times) if times and max(times) > 0 else 1.0
    rows = []
    for index, (step, ms) in enumerate(zip(steps, times), start=1):
        action = str(step.get("action") or "step")
        reason = str(step.get("reason_code") or "")
        kind = "abstain" if action == "ABSTAIN" else ("degraded" if step.get("degraded") else "")
        width = max(2.0, 100.0 * ms / slowest) if ms > 0 else 0.0
        small = f'<small title="{escape(reason)}">{escape(reason)}</small>' if reason else ""
        rows.append(
            f'<div class="omni-trace-row {kind}"><div class="n">{escape(str(step.get("step") or index))}</div>'
            f'<div class="act">{escape(action)}{small}</div>'
            f'<div class="track"><div class="bar" style="width:{width:.1f}%"></div></div>'
            f'<div class="ms">{ms:,.0f} ms</div></div>'
        )
    st.html('<div class="omni-trace">' + "".join(rows) + "</div>")


def corpus_card_header(row: dict[str, Any]) -> None:
    modality = str(row.get("modality") or "unknown")
    kind = {"text": "text", "pages": "documents", "image": "images", "images": "images", "audio": "audio",
            "video": "video"}.get(modality, "documents" if "document" in modality else "text")
    description = row.get("description") or "No description"
    st.html(
        f'<div class="omni-meta">{icon(kind)}{pill(modality, "accent", dot=False)}</div>'
        f'<div class="omni-corpus-scope">{escape(str(row.get("scope") or ""))}</div>'
        f'<div class="omni-corpus-desc">{escape(str(description))}</div>'
    )


def footer() -> None:
    st.html(
        '<div class="omni-footer"><span>Omni-RAG prototype console · Apache-2.0</span>'
        f'<span><a href="{REPOSITORY_URL}" target="_blank" rel="noopener">github.com/QiaomuLi150/omni-rag</a></span></div>'
    )
