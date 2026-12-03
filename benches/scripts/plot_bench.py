#!/usr/bin/env python3
"""Render benchmark output as a throughput-vs-size chart.

Usage: benches/scripts/plot_bench.py benches/results/c7i-large-latest.txt \
           --machine "AWS c7i.large · Intel Xeon Platinum 8488C"

Reads raw `cargo bench` output or the `clean_bench.py` form. Encode and decode
share one linear GiB/s axis from zero, with sizes evenly spaced; below each,
base64-turbo's throughput over the fastest other codec at every size.
Needs matplotlib (Debian/Ubuntu: `apt install python3-matplotlib`).
"""
import argparse
import math
import re
import sys
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

BENCH_RE = re.compile(r"_Performances/(Encode|Decode)/(\w+)/(\d+)")
THRPT_RE = re.compile(r"thrpt:\s*\[\S+ \S+\s+([\d.]+) ([KMG]iB)/s")
TO_GIB = {"KiB": 1 / 2**20, "MiB": 1 / 2**10, "GiB": 1.0}

# Bench id -> (legend label, short tag, colour, marker). The order is the
# validated categorical order (adjacent CVD dE >= 11.8 on white); keep it.
LIBRARIES = {
    "Turbo": ("base64-turbo", "turbo", "#257de0", "o"),
    "Tb64": ("Turbo-Base64 (C)", "tb64", "#f47230", "s"),
    "Simd": ("base64-simd", "simd", "#00b894", "D"),
    "Ng": ("base64-ng", "ng", "#f2a600", "^"),
    "Encodify": ("encodify", "encodify", "#ee7fac", "v"),
    "Std": ("base64", "std", "#008a17", "X"),
}
OURS = "Turbo"
ROOF = "Memcpy"

# Transparent background: the greys must read on both light and dark pages.
INK = "#777777"
INK_2 = "#888888"
GRID = "#808080"
AHEAD = "#257de0"
BEHIND = "#ec4647"


def parse(text):
    """-> {phase: {size: {library: GiB/s}}}, from criterion's median throughput."""
    data = {"Encode": {}, "Decode": {}}
    pending = None
    for line in text.splitlines():
        if m := BENCH_RE.search(line):
            pending = m.group(1), m.group(2), int(m.group(3))
        elif pending and (m := THRPT_RE.search(line)):
            phase, lib, size = pending
            data[phase].setdefault(size, {})[lib] = float(m.group(1)) * TO_GIB[m.group(2)]
            pending = None
    return data


def format_size(n):
    for unit, scale in (("MiB", 2**20), ("KiB", 2**10)):
        if n >= scale:
            return f"{n / scale:g} {unit}"
    return f"{n} B"


def nice_step(top, ticks=6):
    raw = top / ticks
    mag = 10 ** math.floor(math.log10(raw))
    return next(m * mag for m in (1, 2, 2.5, 5, 10) if raw <= m * mag)


def style_axis(ax, sizes):
    ax.set_facecolor("none")
    ax.set_xticks(range(len(sizes)), [format_size(s) for s in sizes])
    ax.set_xlim(-0.35, len(sizes) - 0.65)
    ax.grid(axis="y", color=GRID, alpha=0.25, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#808080")
    ax.tick_params(colors=INK_2, labelsize=10, length=0, pad=6)


def throughput_panel(ax, rows, sizes, y_top, step):
    roof = [(x, rows[s][ROOF]) for x, s in enumerate(sizes) if ROOF in rows.get(s, {})]
    if roof:
        ax.plot(*zip(*roof), color="#9e9e9e", linewidth=1.5, dashes=(4, 3), zorder=1)

    for lib, (_, _, color, marker) in LIBRARIES.items():
        pts = [(x, rows[s][lib]) for x, s in enumerate(sizes) if lib in rows.get(s, {})]
        if pts:
            ours = lib == OURS
            ax.plot(
                *zip(*pts),
                color=color,
                linewidth=2.6 if ours else 1.6,
                marker=marker,
                markersize=8 if ours else 6.5,
                markeredgewidth=0,
                zorder=4 if ours else 3,
            )

    # Name the fastest codec at each size, on whichever side has more room.
    for x, s in enumerate(sizes):
        codecs = {k: v for k, v in rows.get(s, {}).items() if k in LIBRARIES}
        if not codecs:
            continue
        lib = max(codecs, key=codecs.get)
        v = codecs[lib]
        gap = y_top * 0.05
        below = [o for o in rows[s].values() if o < v]
        up = v + gap < y_top * 0.97
        if up and below and v - max(below) > 2 * gap and v > y_top * 0.85:
            up = False
        ax.annotate(
            f"{LIBRARIES[lib][1]}\n{v:.1f}" if v >= 1 else f"{LIBRARIES[lib][1]}\n{v:.2f}",
            (x, v),
            xytext=(0, 9 if up else -9),
            textcoords="offset points",
            ha="center",
            va="bottom" if up else "top",
            fontsize=9.5,
            color=INK,
            fontweight="bold" if lib == OURS else "normal",
            zorder=5,
        )

    ax.set_ylim(0, y_top)
    ax.set_yticks([i * step for i in range(round(y_top / step) + 1)])
    ax.set_ylabel("GiB/s", color=INK_2, fontsize=10)


def ratios(rows, sizes):
    """-> [(x, base64-turbo / fastest other codec, that codec's tag)]"""
    out = []
    for x, s in enumerate(sizes):
        row = rows.get(s, {})
        rivals = {k: v for k, v in row.items() if k in LIBRARIES and k != OURS}
        if OURS in row and rivals:
            rival = max(rivals, key=rivals.get)
            out.append((x, row[OURS] / rivals[rival], LIBRARIES[rival][1]))
    return out


def ratio_panel(ax, bars, limits):
    """Each ratio as a bar from 1x."""
    if not bars:
        ax.set_visible(False)
        return

    for x, r, rival in bars:
        ax.bar(x, r - 1, bottom=1, width=0.5, color=AHEAD if r >= 1 else BEHIND, zorder=3)
        pct = round((r - 1) * 100)
        ax.annotate(
            f"{pct:+d}%\nvs {rival}".replace("-", "\u2212") if pct else f"±0%\nvs {rival}",
            (x, r),
            xytext=(0, 4 if r >= 1 else -4),
            textcoords="offset points",
            ha="center",
            va="bottom" if r >= 1 else "top",
            fontsize=9,
            color=INK,
        )
    ax.axhline(1, color="#9e9e9e", linewidth=1, zorder=2)
    ax.set_ylim(*limits)
    ax.yaxis.set_major_formatter(lambda y, _: f"{y:g}×")
    ax.set_ylabel("vs fastest other", color=INK_2, fontsize=10)


def render(data, out, machine):
    sizes = sorted({s for rows in data.values() for s in rows})
    rows = [row for phase in data.values() for row in phase.values()]
    fastest = max(v for row in rows for k, v in row.items() if k != ROOF)
    # A roof far above every codec would flatten them; let it run off the top instead.
    peak = max(fastest, min(max(row.get(ROOF, 0) for row in rows), 2 * fastest))
    step = nice_step(peak)
    y_top = math.ceil(peak * 1.08 / step) * step

    plt.rcParams["font.family"] = ["DejaVu Sans", "Liberation Sans", "sans-serif"]
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(14, 8.4),
        gridspec_kw={"height_ratios": [3, 1.05], "hspace": 0.32, "wspace": 0.1},
        sharey="row",
        facecolor="none",
    )
    bars = {phase: ratios(data[phase], sizes) for phase in data}
    rs = [r for b in bars.values() for _, r, _ in b] or [1]
    pad = (max(rs + [1]) - min(rs + [1])) * 0.45 + 0.05
    limits = (min(rs + [1]) - pad, max(rs + [1]) + pad)
    for col, phase in enumerate(("Encode", "Decode")):
        top, bottom = axes[:, col]
        style_axis(top, sizes)
        style_axis(bottom, sizes)
        throughput_panel(top, data[phase], sizes, y_top, step)
        ratio_panel(bottom, bars[phase], limits)
        top.set_title(phase, loc="left", fontsize=14, color=INK, fontweight="bold", pad=10)
        if col:
            top.set_ylabel("")
            bottom.set_ylabel("")
            top.tick_params(labelleft=False)
            bottom.tick_params(labelleft=False)

    fig.text(0.06, 0.965, "Base64 throughput by payload size", fontsize=18,
             fontweight="bold", color=INK)
    fig.text(0.06, 0.93, f"{machine}  ·  criterion median, higher is better",
             fontsize=11, color=INK_2)

    handles = [
        Line2D([], [], color=c, marker=m, linewidth=2, markersize=7,
               markeredgewidth=0, label=label)
        for label, _, c, m in LIBRARIES.values()
    ] + [Line2D([], [], color="#9e9e9e", linewidth=1.5, dashes=(4, 3), label="memcpy (roof)")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.055, 0.915),
               ncol=len(handles), frameon=False, fontsize=10, labelcolor=INK,
               handlelength=2.2, columnspacing=1.6)

    fig.subplots_adjust(left=0.06, right=0.97, top=0.81, bottom=0.07)
    fig.savefig(out, dpi=150, transparent=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", type=Path, help="raw or cleaned `cargo bench` output")
    parser.add_argument("--machine", help="subtitle naming the host (default: file name)")
    parser.add_argument("--out", type=Path,
                        help="PNG path (default: benches/imgs/<machine>-<date>.png)")
    args = parser.parse_args()

    data = parse(args.input.read_text())
    if not data["Encode"] and not data["Decode"]:
        sys.exit("No benchmark lines found in input.")

    stem = args.input.stem.removesuffix("-latest")
    out = args.out or Path(__file__).resolve().parents[1] / "imgs" / f"{stem}-{date.today()}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    render(data, out, args.machine or stem)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
