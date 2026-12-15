"""Draw the 64-channel scalp projection and the nine-channel posterior detail.

Run python montage.py. Source: data/64-channels.loc, copied verbatim from
the Tsinghua Benchmark Dataset. The outline and ears are schematic. Electrode
coordinates come from the supplied 2-D polar projection, including the four
locations outside the head outline. No inferred or interpolated signals.
"""
from math import cos, sin, radians
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import font_manager as fm, pyplot as plt
from matplotlib.patches import Circle, Arc, Polygon

ROOT = Path(__file__).resolve().parent
SELECTED = "PZ PO5 PO3 POz PO4 PO6 O1 Oz O2".split()
NAVY, TEAL, RUST, GRAY = "#204867", "#087A78", "#B74D1C", "#9DADBA"
WIDTH, HEIGHT = 3.49 * 72, 2.13 * 72


def locations():
    lines = (ROOT / "data" / "64-channels.loc").read_text(encoding="utf-8-sig").splitlines()
    coords = {}
    for row in lines:
        if not row.strip():
            continue
        index, degrees, radius, name = row.split()
        assert int(index) == len(coords) + 1 and name not in coords
        # Zero is anterior; positive angles rotate to the subject's right.
        theta, r = radians(float(degrees)), float(radius)
        coords[name] = (r * sin(theta), r * cos(theta))
    assert len(coords) == 64 and set(SELECTED) <= set(coords)
    assert coords["Cz"] == (0.0, 0.0)
    assert coords["O1"][0] < 0 < coords["O2"][0]
    assert coords["Oz"][1] < coords["POz"][1] < coords["PZ"][1] < 0 < coords["FPZ"][1]
    return coords


def draw():
    names = {f.name for f in fm.fontManager.ttflist}
    cn = next((n for n in ["Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC",
                            "SimHei", "PingFang SC"] if n in names), None)
    if not cn:
        raise SystemExit("Please install a Chinese font, e.g. Noto Sans CJK SC.")
    mpl.rcParams.update({"font.family": ["DejaVu Sans", cn], "font.size": 7.4,
                         "text.color": NAVY, "pdf.fonttype": 42})
    fig = plt.figure(figsize=(WIDTH / 72, HEIGHT / 72))
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, WIDTH), ylim=(0, HEIGHT), aspect="equal")
    ax.set_axis_off()
    xy = locations()

    def label(x, y, caption, color=NAVY, size=7.4, weight="normal", align="center"):
        ax.text(x, y, caption, ha=align, va="center", color=color, fontsize=size,
                weight=weight, zorder=5)

    def mark(x, y, color, marker, size):
        ax.plot(x, y, marker=marker, ms=size, color=color, ls="none",
                mew=0.4, mec="white", zorder=4)

    # The two views use translations and uniform scales in typographical points.
    cx, cy, scale = 65.3, 82, 86.5
    rad = 0.552 * scale
    outline = {"fill": False, "edgecolor": NAVY, "linewidth": 0.88}
    for direction in (-1, 1):
        start = 90 if direction == -1 else -90
        ax.add_patch(Arc((cx + direction * (rad - 0.9), cy), 11, 21,
                         theta1=start, theta2=start + 180, **outline))
    ax.add_patch(Polygon([(cx - 7, cy + rad - .47), (cx, cy + rad + 6.6),
                          (cx + 7, cy + rad - .47)], closed=False, **outline))
    ax.add_patch(Circle((cx, cy), rad, **outline))
    label(cx, cy + rad + 12.7, "前")
    label(cx, 24, "后")
    label(6.5, cy + 11, "左")
    label(124.1, cy + 11, "右")
    for name, (u, v) in xy.items():
        x, y = cx + u * scale, cy + v * scale
        if name == "Cz":
            mark(x, y, RUST, "D", 4.8)
            label(x + 6.9, y + 5.5, name, RUST, size=7.0)
        elif name in SELECTED:
            mark(x, y, TEAL, "o", 5.1)
        else:
            mark(x, y, GRAY, "o", 3.2)

    # Only selected sites are repeated in the detail; no other sites are moved.
    mx, my, magnified = 193.3, 146, 162
    label(mx, 128, "后部九通道放大图", TEAL, size=7.6)
    for name in SELECTED:
        u, v = xy[name]
        x, y = mx + u * magnified, my + v * magnified
        dx = {"PO5": -3.9, "PO6": 3.9, "O1": -3, "O2": 3}.get(name, 0)
        dy = -10 if name.startswith("O") else 9.7
        mark(x, y, TEAL, "o", 6.0)
        label(x + dx, y + dy, name, NAVY, size=7.7, weight="bold")

    for x, color, style, size, txt in [(19, TEAL, "o", 5.4, "分类通道（9）"),
                                      (96, RUST, "D", 4.8, "对照通道（Cz）"),
                                      (181, GRAY, "o", 3.8, "其他通道（54）")]:
        mark(x, 7, color, style, size)
        label(x + 6, 7, txt, size=7.3, align="left")

    (ROOT / "fig").mkdir(exist_ok=True)
    fig.savefig(ROOT / "fig" / "montage.pdf",
                metadata={"Creator": "SSVEP report", "CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    draw()
