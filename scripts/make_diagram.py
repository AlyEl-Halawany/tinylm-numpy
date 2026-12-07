"""Generate docs/architecture.svg.

The diagram is generated rather than drawn by hand so that it stays aligned and
can be regenerated after a layout change. Run:

    python scripts/make_diagram.py
"""

from pathlib import Path

W, H = 960, 730
INK = "#1f2328"
MUTED = "#59636e"
ACCENT = "#0b5fff"
ACCENT_SOFT = "#e8f0ff"
PANEL = "#f6f8fa"
STROKE = "#d0d7de"
MONO = 'font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"'


def esc(text):
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def box(x, y, w, h, lines, fill="#ffffff", stroke=STROKE, size=12, weight="600",
        color=INK, rx=7, mono=False, dash=None):
    out = [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" '
           f'stroke="{stroke}" stroke-width="1.4"']
    if dash:
        out.append(f' stroke-dasharray="{dash}"')
    out.append("/>")
    family = MONO if mono else ""
    n = len(lines)
    for i, line in enumerate(lines):
        cy = y + h / 2 + (i - (n - 1) / 2) * 15 + 4.2
        out.append(f'<text x="{x + w / 2}" y="{cy:.1f}" text-anchor="middle" font-size="{size}" '
                   f'font-weight="{weight}" fill="{color}" {family}>{esc(line)}</text>')
    return "".join(out)


def label(x, y, text, size=11, color=MUTED, anchor="start", weight="400", mono=False, rotate=None):
    family = MONO if mono else ""
    transform = f' transform="rotate({rotate} {x} {y})"' if rotate is not None else ""
    return (f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" font-weight="{weight}" '
            f'fill="{color}"{transform} {family}>{esc(text)}</text>')


def arrow(x, y_from, y_to, color=MUTED):
    """Vertical arrow pointing from y_from to y_to."""
    direction = -1 if y_to < y_from else 1
    tip = y_to
    return (
        f'<line x1="{x}" y1="{y_from}" x2="{x}" y2="{tip - direction * 4}" stroke="{color}" '
        f'stroke-width="1.3"/>'
        f'<path d="M {x - 4} {tip - direction * 5} L {x} {tip} L {x + 4} {tip - direction * 5}" '
        f'fill="none" stroke="{color}" stroke-width="1.3" stroke-linecap="round" stroke-linejoin="round"/>'
    )


def main():
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
        f'font-family="ui-sans-serif, -apple-system, \'Segoe UI\', Helvetica, Arial, sans-serif">',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
    ]

    # ------------------------------------------------------------ left panel
    parts.append(label(56, 40, "One forward pass", size=15, color=INK, weight="700"))
    bw = 250
    cx = 210
    x0 = cx - bw // 2
    gap = 26

    stack = [
        ("loss", 46, ["softmax cross entropy", "scalar loss against the next token"]),
        ("logits", 46, ["logits  (B, T, V)"]),
        ("lnf", 46, ["final LayerNorm  (B, T, C)"]),
        ("block", 64, ["transformer block", "repeated 3 times"]),
        ("emb", 56, ["token embedding + positional embedding"]),
        ("ids", 46, ["token ids  (B, T)"]),
        ("corpus", 46, ["characters from the corpus"]),
    ]
    y = 60
    positions = {}
    for i, (name, h, lines) in enumerate(stack):
        positions[name] = y
        if name == "block":
            parts.append(box(x0, y, bw, h, lines, fill=ACCENT_SOFT, stroke="#b6cdfb",
                             color="#0a3fa8"))
        elif name == "corpus":
            parts.append(box(x0, y, bw, h, lines, dash="4 3", color=MUTED, weight="400"))
        elif name == "ids":
            parts.append(box(x0, y, bw, h, lines, mono=True))
        else:
            parts.append(box(x0, y, bw, h, lines))
        if i > 0:
            prev_name, prev_h, _ = stack[i - 1]
            parts.append(arrow(cx, y, positions[prev_name] + prev_h))
        y += h + gap

    # weight tying: dashed path from the embedding box up to the logits box
    ty = positions["emb"] + 28
    ly = positions["logits"] + 23
    parts.append(f'<path d="M {x0} {ty} L {x0 - 40} {ty} L {x0 - 40} {ly} L {x0} {ly}" fill="none" '
                 f'stroke="{ACCENT}" stroke-width="1.3" stroke-dasharray="4 3"/>')
    parts.append(label(x0 - 46, (ty + ly) / 2, "tied", size=11, color=ACCENT, anchor="middle",
                       weight="700", rotate=-90))

    legend_y = positions["corpus"] + 46 + 34
    parts.append(label(56, legend_y, "76 characters  |  64 token context  |  d_model 96  |  "
                       "3 blocks, 4 heads", size=10))
    parts.append(label(56, legend_y + 16, "weights tied: the logits projection reuses the token "
                       "embedding matrix", size=10, color=ACCENT))

    # ----------------------------------------------------------- right panel
    px, pw = 430, 500
    parts.append(f'<rect x="{px}" y="52" width="{pw}" height="656" rx="10" fill="{PANEL}" '
                 f'stroke="{STROKE}"/>')
    parts.append(label(px + 24, 78, "Inside one transformer block (pre-LN)", size=14, color=INK,
                       weight="700"))
    parts.append(label(px + 24, 94, "Gradients flow back through every box on the way down.",
                       size=10.5))

    bx, bwd = 535, 310
    bcx = bx + bwd // 2
    rows = [
        ("x_out", 34, ["x_out  (B, T, C)"], "mono"),
        ("plus1", 30, ["+"], "plus"),
        ("lin_c4c", 30, ["Linear   C -> 4C"], ""),
        ("gelu", 30, ["GELU"], ""),
        ("lin_4cc", 30, ["Linear   4C -> C"], ""),
        ("plus2", 30, ["+"], "plus"),
        ("ln2", 30, ["LayerNorm"], ""),
        ("outproj", 30, ["output projection  Wo"], ""),
        ("concat", 30, ["concat heads, reshape to C"], ""),
        ("attn", 46, ["scaled dot product attention",
                      "QK^T / sqrt(D), causal mask, softmax"], ""),
        ("qkv", 30, ["Q = x Wq        K = x Wk        V = x Wv"], ""),
        ("ln1", 30, ["LayerNorm"], ""),
        ("x", 34, ["x  (B, T, C)"], "mono"),
    ]
    g = 15
    total = sum(r[1] for r in rows) + g * (len(rows) - 1)
    y = 700 - total
    tops = {}
    for i, (name, h, lines, kind) in enumerate(rows):
        tops[name] = y
        if kind == "plus":
            cy = y + h / 2
            parts.append(f'<circle cx="{bcx}" cy="{cy}" r="10" fill="#ffffff" stroke="{STROKE}" '
                         f'stroke-width="1.4"/>')
            parts.append(label(bcx, cy + 4.5, "+", size=14, color=INK, anchor="middle", weight="700"))
        elif kind == "mono":
            parts.append(box(bx, y, bwd, h, lines, mono=True))
        elif name == "attn":
            parts.append(box(bx, y, bwd, h, lines, size=11))
        elif name == "qkv":
            wq = 96
            for j, piece in enumerate(["Q = x Wq", "K = x Wk", "V = x Wv"]):
                qx = bx + 3 + j * 103
                parts.append(box(qx, y, wq, h, [piece], size=11))
        else:
            parts.append(box(bx, y, bwd, h, lines))
        y += h + g

    # arrows between consecutive rows, drawn in the gap only
    for i in range(len(rows) - 1):
        upper = rows[i][0]
        lower, lower_h = rows[i + 1][0], rows[i + 1][1]
        parts.append(arrow(bcx, tops[lower], tops[upper] + rows[i][1]))

    # residual stream on the left, joining at both plus circles
    rx = 505
    plus1_cy = tops["plus1"] + rows[1][1] / 2
    plus2_cy = tops["plus2"] + rows[5][1] / 2
    parts.append(f'<path d="M {bx} {tops["x"] + 17} L {rx} {tops["x"] + 17} L {rx} {plus1_cy} '
                 f'L {bcx - 10} {plus1_cy}" fill="none" stroke="{ACCENT}" stroke-width="1.6"/>')
    parts.append(f'<path d="M {rx} {plus2_cy} L {bcx - 10} {plus2_cy}" fill="none" stroke="{ACCENT}" '
                 f'stroke-width="1.6"/>')
    parts.append(label(rx - 12, (plus2_cy + plus1_cy) / 2 - 4, "residual", size=10.5, color=ACCENT,
                       anchor="end", weight="600"))
    parts.append(label(rx - 12, (plus2_cy + plus1_cy) / 2 + 9, "stream", size=10.5, color=ACCENT,
                       anchor="end", weight="600"))

    parts.append("</svg>")
    out = Path(__file__).resolve().parent.parent / "docs" / "architecture.svg"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(parts), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
