"""Draw the README banner (light and dark) and the repository's social preview.

    python docs/assets/make_banner.py

Writes banner-light.svg, banner-dark.svg and social-preview.svg next to this file, with the standard library only.
If CairoSVG is installed it also writes social-preview.png (1280 x 640), the image to upload under the repository's
Settings > Social preview. The README picks the banner that matches the reader's GitHub theme with a <picture>
element. Colours follow the figures in docs/article/figures (Okabe-Ito blue and vermilion) and GitHub's own light
and dark greys.
"""

from pathlib import Path

W, H = 1280, 320
FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', 'Noto Sans', Helvetica, Arial, sans-serif"

THEMES = {
    "light": dict(bg="#f6f8fa", border="#d0d7de", text="#1f2328", muted="#59636e", chip="#ffffff",
                  chip_border="#d0d7de", accent="#0072b2", accent_soft="#e3f1fa", answer="#d55e00",
                  answer_soft="#fcebe0", line="#8c959f"),
    "dark": dict(bg="#161b22", border="#30363d", text="#e6edf3", muted="#9198a1", chip="#0d1117",
                 chip_border="#3d444d", accent="#56b4e9", accent_soft="#10293a", answer="#f0884a",
                 answer_soft="#3a2214", line="#6e7681"),
}

MODALITIES = ["Text", "Documents", "Images", "Audio", "Video"]


def icon(kind, x, y, c):
    """An 18 x 18 line icon with its top-left corner at (x, y)."""
    s = f'fill="none" stroke="{c}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"'
    if kind == "Text":
        return (f'<path {s} d="M{x+2} {y+4}h14M{x+2} {y+9}h14M{x+2} {y+14}h9"/>')
    if kind == "Documents":
        return (f'<path {s} d="M{x+4} {y+1}h7l5 5v11h-12z M{x+11} {y+1}v5h5 M{x+7} {y+10}h6 M{x+7} {y+13.5}h6"/>')
    if kind == "Images":
        return (f'<rect {s} x="{x+1}" y="{y+2}" width="16" height="14" rx="2"/>'
                f'<path {s} d="M{x+2} {y+14}l4.5-5 4 4 2.5-2.5 3.5 3.5"/>'
                f'<circle cx="{x+12.5}" cy="{y+6.5}" r="1.6" fill="{c}"/>')
    if kind == "Audio":
        bars = [(1, 7, 11), (5, 3, 15), (9, 6, 12), (13, 2, 16), (17, 7, 11)]
        return "".join(f'<path {s} d="M{x+bx} {y+top}V{y+bottom}"/>' for bx, top, bottom in bars)
    if kind == "Video":
        return (f'<rect {s} x="{x+1}" y="{y+3}" width="16" height="12" rx="2"/>'
                f'<path d="M{x+7.5} {y+6}v6l5-3z" fill="{c}"/>')
    raise ValueError(kind)


def banner(t):
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
           f'role="img" aria-label="Omni-RAG: multimodal RAG that tracks evidence from retrieval to the model">',
           f'<rect x="1" y="1" width="{W-2}" height="{H-2}" rx="18" fill="{t["bg"]}" stroke="{t["border"]}"/>',
           f'<g font-family="{FONT}">']

    # Left: name, pitch, stack.
    out += [
        f'<text x="62" y="130" font-size="72" font-weight="700" fill="{t["text"]}" letter-spacing="-1">'
        f'Omni<tspan fill="{t["accent"]}">-</tspan>RAG</text>',
        f'<text x="66" y="182" font-size="26" fill="{t["text"]}">Multimodal RAG that tracks evidence</text>',
        f'<text x="66" y="216" font-size="26" fill="{t["text"]}">from retrieval to the model, and cites it.</text>',
        f'<text x="66" y="266" font-size="16" fill="{t["muted"]}" letter-spacing="0.4">'
        'SELF-HOSTED  ·  OPEN-WEIGHT MODELS  ·  RESEARCH PROTOTYPE</text>',
    ]

    # Right: five sources -> evidence path -> cited answer.
    cx, cw, ch, gap, top = 700, 150, 38, 10, 46
    hub_x, hub_y, hub_w, hub_h = 914, 118, 158, 84
    ans_x, ans_w = 1104, 132
    hub_mid = hub_y + hub_h / 2
    for i, name in enumerate(MODALITIES):
        y = top + i * (ch + gap)
        mid = y + ch / 2
        out += [
            f'<path d="M{cx+cw} {mid} C{cx+cw+40} {mid} {hub_x-44} {hub_mid} {hub_x} {hub_mid}" fill="none" '
            f'stroke="{t["line"]}" stroke-width="1.4" opacity="0.8"/>',
            f'<rect x="{cx}" y="{y}" width="{cw}" height="{ch}" rx="9" fill="{t["chip"]}" stroke="{t["chip_border"]}"/>',
            icon(name, cx + 13, y + 10, t["accent"]),
            f'<text x="{cx+42}" y="{mid+5.5}" font-size="16" fill="{t["text"]}">{name}</text>',
        ]
    out += [
        f'<rect x="{hub_x}" y="{hub_y}" width="{hub_w}" height="{hub_h}" rx="12" fill="{t["accent_soft"]}" '
        f'stroke="{t["accent"]}" stroke-width="1.6"/>',
        f'<text x="{hub_x+hub_w/2}" y="{hub_y+34}" font-size="17" font-weight="600" fill="{t["text"]}" '
        f'text-anchor="middle">Evidence path</text>',
        f'<text x="{hub_x+hub_w/2}" y="{hub_y+60}" font-size="13" fill="{t["muted"]}" text-anchor="middle">'
        'select · deliver · verify</text>',
        f'<path d="M{hub_x+hub_w} {hub_mid}H{ans_x-8}" stroke="{t["accent"]}" stroke-width="1.8"/>',
        f'<path d="M{ans_x-12} {hub_mid-5}l7 5-7 5z" fill="{t["accent"]}"/>',
        f'<rect x="{ans_x}" y="{hub_y}" width="{ans_w}" height="{hub_h}" rx="12" fill="{t["answer_soft"]}" '
        f'stroke="{t["answer"]}" stroke-width="1.6"/>',
        f'<text x="{ans_x+ans_w/2}" y="{hub_y+34}" font-size="17" font-weight="600" fill="{t["text"]}" '
        f'text-anchor="middle">Answer</text>',
        f'<text x="{ans_x+ans_w/2}" y="{hub_y+60}" font-size="13" fill="{t["muted"]}" text-anchor="middle">'
        'cited, or declined</text>',
    ]
    out += ["</g>", "</svg>"]
    return "\n".join(out) + "\n"


def flow(t, cx, top, cw, ch, gap, hub, ans_w, scale=1.0):
    """Five source chips feeding the evidence path, then the answer box."""
    hub_x, hub_y, hub_w, hub_h = hub
    hub_mid = hub_y + hub_h / 2
    ans_x = hub_x + hub_w + 32 * scale
    out = []
    for i, name in enumerate(MODALITIES):
        y = top + i * (ch + gap)
        mid = y + ch / 2
        out += [
            f'<path d="M{cx+cw} {mid} C{cx+cw+40*scale} {mid} {hub_x-44*scale} {hub_mid} {hub_x} {hub_mid}" '
            f'fill="none" stroke="{t["line"]}" stroke-width="{1.4*scale:g}" opacity="0.8"/>',
            f'<rect x="{cx}" y="{y}" width="{cw}" height="{ch}" rx="{9*scale:g}" fill="{t["chip"]}" '
            f'stroke="{t["chip_border"]}"/>',
            f'<g transform="translate({cx+13*scale} {y+(ch-18*scale)/2}) scale({scale:g})">{icon(name, 0, 0, t["accent"])}</g>',
            f'<text x="{cx+42*scale}" y="{mid+5.5*scale}" font-size="{16*scale:g}" fill="{t["text"]}">{name}</text>',
        ]
    out += [
        f'<rect x="{hub_x}" y="{hub_y}" width="{hub_w}" height="{hub_h}" rx="{12*scale:g}" fill="{t["accent_soft"]}" '
        f'stroke="{t["accent"]}" stroke-width="{1.6*scale:g}"/>',
        f'<text x="{hub_x+hub_w/2}" y="{hub_y+hub_h*0.42}" font-size="{17*scale:g}" font-weight="600" '
        f'fill="{t["text"]}" text-anchor="middle">Evidence path</text>',
        f'<text x="{hub_x+hub_w/2}" y="{hub_y+hub_h*0.72}" font-size="{13*scale:g}" fill="{t["muted"]}" '
        'text-anchor="middle">select · deliver · verify</text>',
        f'<path d="M{hub_x+hub_w} {hub_mid}H{ans_x-8*scale}" stroke="{t["accent"]}" stroke-width="{1.8*scale:g}"/>',
        f'<path d="M{ans_x-12*scale} {hub_mid-5*scale}l{7*scale:g} {5*scale:g}-{7*scale:g} {5*scale:g}z" '
        f'fill="{t["accent"]}"/>',
        f'<rect x="{ans_x}" y="{hub_y}" width="{ans_w}" height="{hub_h}" rx="{12*scale:g}" fill="{t["answer_soft"]}" '
        f'stroke="{t["answer"]}" stroke-width="{1.6*scale:g}"/>',
        f'<text x="{ans_x+ans_w/2}" y="{hub_y+hub_h*0.42}" font-size="{17*scale:g}" font-weight="600" '
        f'fill="{t["text"]}" text-anchor="middle">Answer</text>',
        f'<text x="{ans_x+ans_w/2}" y="{hub_y+hub_h*0.72}" font-size="{13*scale:g}" fill="{t["muted"]}" '
        'text-anchor="middle">cited, or declined</text>',
    ]
    return out


def social(t):
    """1280 x 640 card for link previews: name and pitch on top, the evidence flow below."""
    w, h = 1280, 640
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
           'role="img" aria-label="Omni-RAG: multimodal RAG that tracks evidence from retrieval to the model">',
           f'<rect width="{w}" height="{h}" fill="{t["bg"]}"/>',
           f'<rect x="0" y="0" width="{w}" height="8" fill="{t["accent"]}"/>',
           f'<g font-family="Inter, {FONT}">',
           f'<text x="80" y="150" font-size="96" font-weight="700" fill="{t["text"]}" letter-spacing="-2">'
           f'Omni<tspan fill="{t["accent"]}">-</tspan>RAG</text>',
           f'<text x="84" y="212" font-size="32" fill="{t["text"]}">Multimodal RAG that tracks evidence from retrieval</text>',
           f'<text x="84" y="254" font-size="32" fill="{t["text"]}">to the model, and cites it.</text>']
    out += flow(t, cx=200, top=312, cw=186, ch=40, gap=8, hub=(540, 386, 300, 96), ans_w=230, scale=1.3)
    out += [f'<text x="84" y="606" font-size="18" fill="{t["muted"]}" letter-spacing="0.6">'
            'SELF-HOSTED  ·  OPEN-WEIGHT MODELS  ·  RESEARCH PROTOTYPE</text>',
            f'<text x="1196" y="606" font-size="18" fill="{t["muted"]}" text-anchor="end">'
            'github.com/QiaomuLi150/omni-rag</text>',
            "</g>", "</svg>"]
    return "\n".join(out) + "\n"


def main():
    here = Path(__file__).resolve().parent
    for name, theme in THEMES.items():
        (here / f"banner-{name}.svg").write_text(banner(theme), encoding="utf-8")
    card = social(THEMES["light"])
    (here / "social-preview.svg").write_text(card, encoding="utf-8")
    try:
        import cairosvg
    except ImportError:
        print("CairoSVG not installed: social-preview.png not redrawn")
    else:
        cairosvg.svg2png(bytestring=card.encode(), write_to=str(here / "social-preview.png"),
                         output_width=1280, output_height=640)


if __name__ == "__main__":
    main()
