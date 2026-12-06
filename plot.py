"""Trace les pertes d'entraînement et de validation (out/pertes.csv) en SVG.

    python plot.py                     # écrit out/pertes.svg
    python plot.py --out pertes.svg
"""

import argparse
import csv
import math
from pathlib import Path

ROOT = Path(__file__).parent
W, H = 640, 360
ML, MR, MT, MB = 56, 20, 20, 44  # marges


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", default=str(ROOT / "out" / "pertes.csv"))
    p.add_argument("--out", default=str(ROOT / "out" / "pertes.svg"))
    args = p.parse_args()

    with open(args.csv, encoding="utf-8") as f:
        rows = [(int(r["etape"]), float(r["train"]), float(r["val"])) for r in csv.DictReader(f)]

    xmax = rows[-1][0]
    ymin = math.floor(min(min(r[1], r[2]) for r in rows) * 2) / 2
    ymax = math.ceil(max(max(r[1], r[2]) for r in rows) * 2) / 2
    sx = lambda x: ML + (W - ML - MR) * x / xmax
    sy = lambda y: MT + (H - MT - MB) * (ymax - y) / (ymax - ymin)

    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="sans-serif" font-size="12">',
           f'<rect width="{W}" height="{H}" fill="white"/>']
    y = ymin
    while y <= ymax + 1e-9:
        out.append(f'<line x1="{ML}" x2="{W - MR}" y1="{sy(y):.1f}" y2="{sy(y):.1f}" stroke="#e5e7eb"/>')
        out.append(f'<text x="{ML - 8}" y="{sy(y) + 4:.1f}" text-anchor="end" fill="#555">{y:.1f}</text>')
        y += 0.5
    for i in range(5):
        x = xmax * i / 4
        out.append(f'<text x="{sx(x):.1f}" y="{H - MB + 18}" text-anchor="middle" fill="#555">{int(x)}</text>')
    out.append(f'<text x="{(ML + W - MR) / 2}" y="{H - 8}" text-anchor="middle" fill="#333">étape</text>')
    out.append(f'<text x="14" y="{(MT + H - MB) / 2}" text-anchor="middle" fill="#333" '
               f'transform="rotate(-90 14 {(MT + H - MB) / 2})">entropie croisée</text>')

    for col, color, label in [(1, "#1d4ed8", "entraînement"), (2, "#c2410c", "validation")]:
        pts = " ".join(f"{sx(r[0]):.1f},{sy(r[col]):.1f}" for r in rows)
        out.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2"/>')
    for i, (color, label) in enumerate([("#1d4ed8", "entraînement"), ("#c2410c", "validation")]):
        yy = MT + 14 + 18 * i
        out.append(f'<line x1="{W - MR - 120}" x2="{W - MR - 96}" y1="{yy}" y2="{yy}" stroke="{color}" stroke-width="2"/>')
        out.append(f'<text x="{W - MR - 90}" y="{yy + 4}" fill="#333">{label}</text>')
    out.append("</svg>")

    Path(args.out).write_text("\n".join(out), encoding="utf-8")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
