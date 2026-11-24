"""SVG charts for the HTML report, rendered with matplotlib (no network, no JavaScript)."""

from __future__ import annotations

import io
import math

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

from picasso.bisect.localize import BisectResult

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e4e3df"
BLUE = "#2a78d6"
ORANGE = "#eb6834"
CRITICAL = "#d03b3b"
# One hue, light to dark, for magnitude (agreement).
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "picasso_blue", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]
)

plt.rcParams.update(
    {
        "svg.fonttype": "none",
        "svg.hashsalt": "picasso",
        "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"],
        "font.size": 9,
        "axes.edgecolor": GRID,
        "axes.labelcolor": INK_2,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "axes.facecolor": SURFACE,
        "figure.facecolor": SURFACE,
    }
)


def _svg(fig: Figure) -> str:
    buf = io.StringIO()
    fig.savefig(buf, format="svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)
    text = buf.getvalue()
    return text[text.index("<svg") :]


def _recessive(ax: Axes) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(True, axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def agreement_heatmap(agreement: dict[str, dict[str, float]]) -> str:
    ids = list(agreement)
    n = len(ids)
    matrix = [[agreement[a].get(b, math.nan) for b in ids] for a in ids]
    size = max(3.0, 0.6 * n + 1.6)
    fig, ax = plt.subplots(figsize=(size + 1.0, size))
    low = min((v for row in matrix for v in row if not math.isnan(v)), default=0.0)
    im = ax.imshow(matrix, cmap=SEQUENTIAL, vmin=min(low, 0.9), vmax=1.0)
    ax.set_xticks(range(n), ids, rotation=40, ha="right")
    ax.set_yticks(range(n), ids)
    for i in range(n):
        for j in range(n):
            v = matrix[i][j]
            if math.isnan(v):
                continue
            dark = (v - min(low, 0.9)) / max(1e-9, 1.0 - min(low, 0.9)) > 0.55
            ax.text(
                j,
                i,
                f"{100 * v:.1f}",
                ha="center",
                va="center",
                fontsize=8,
                color="#ffffff" if dark else INK,
            )
    for spine in ax.spines.values():
        spine.set_visible(False)
    bar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    bar.set_label("agreement (%)")
    bar.ax.yaxis.set_major_formatter(lambda x, _: f"{100 * x:.0f}")
    bar.outline.set_visible(False)
    return _svg(fig)


def group_flip_rates(per_group: dict[str, tuple[float, float, float]], title: str) -> str:
    """Horizontal bars with Wilson intervals; one chart per config keeps one axis."""
    items = sorted(per_group.items(), key=lambda kv: -kv[1][0])[:20]
    names = [k for k, _ in items]
    rates = [100 * v[0] for _, v in items]
    lows = [max(0.0, 100 * (v[0] - v[1])) for _, v in items]
    highs = [max(0.0, 100 * (v[2] - v[0])) for _, v in items]
    fig, ax = plt.subplots(figsize=(5.5, max(1.6, 0.28 * len(items) + 0.9)))
    y = list(range(len(items)))
    ax.barh(y, rates, height=0.6, color=BLUE, edgecolor=SURFACE, linewidth=2)
    ax.errorbar(rates, y, xerr=[lows, highs], fmt="none", ecolor=INK_2, elinewidth=1, capsize=2)
    ax.set_yticks(y, names)
    ax.invert_yaxis()
    ax.set_xlabel("flip rate vs reference (%)")
    ax.set_title(title, loc="left", color=INK, fontsize=10)
    ax.set_xlim(0, max([*rates, *(r + h for r, h in zip(rates, highs, strict=True)), 1.0]) * 1.1)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(True, axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    return _svg(fig)


def divergence_depth(result: BisectResult) -> str:
    nodes = result.nodes
    xs = list(range(len(nodes)))
    acc = [n.accumulated for n in nodes]
    loc = [n.local for n in nodes]
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    for region in result.fused_regions:
        idx = [i for i, n in enumerate(nodes) if n.fused_region == region.id]
        if idx:
            ax.axvspan(min(idx) - 0.4, max(idx) + 0.4, color="#f0efec", zorder=0)
    ax.plot(
        [x for x, v in zip(xs, acc, strict=True) if v is not None],
        [max(v, 1e-9) for v in acc if v is not None],
        color=BLUE,
        linewidth=2,
        marker="o",
        markersize=4,
        label="accumulated error",
    )
    ax.plot(
        [x for x, v in zip(xs, loc, strict=True) if v is not None],
        [max(v, 1e-9) for v in loc if v is not None],
        color=ORANGE,
        linewidth=0,
        marker="D",
        markersize=5,
        label="local error (standalone)",
    )
    ax.axhline(result.threshold, color=INK_2, linewidth=1, linestyle="--")
    ax.text(
        len(nodes) - 0.5,
        result.threshold,
        " threshold",
        va="bottom",
        ha="right",
        color=INK_2,
        fontsize=8,
    )
    if result.top_contributors:
        top = result.node(result.top_contributors[0])
        i = nodes.index(top)
        if top.local is not None:
            ax.annotate(
                f"{top.node}",
                (i, max(top.local, 1e-9)),
                xytext=(6, 8),
                textcoords="offset points",
                color=INK,
                fontsize=8,
            )
    ax.set_yscale("log")
    step = max(1, len(nodes) // 25)
    ax.set_xticks(xs[::step], [n.node for n in nodes][::step], rotation=50, ha="right", fontsize=7)
    ax.set_ylabel("relative L2 error")
    ax.set_xlabel("operator (topological order; shaded = fused region)")
    _recessive(ax)
    ax.legend(frameon=False, loc="upper left", fontsize=8)
    return _svg(fig)
