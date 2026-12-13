"""Reusable publication-grade Matplotlib styling and layout helpers (ICML/NeurIPS style)."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

PALETTE = {
    "ours": "#C62828",         # Crimson (primary method)
    "ours_ref": "#AD6B7B",     # Muted rose (reference implementation)
    "ours_alt": "#EF6C00",     # Warm orange (variant / multipass)
    "baseline": "#1565C0",     # Deep blue (primary baseline, e.g. AdamW)
    "teal": "#00897B",         # Teal (8-bit / axes-only)
    "purple": "#6A1B9A",       # Purple (Muon / pointwise)
    "amber": "#E6A100",        # Amber (Lion)
    "green": "#2E7D32",        # Forest green (Adafactor / Pareto accent)
    "slate": "#546E7A",        # Slate (total-scale / secondary)
    "muted": "#78909C",        # Muted blue-grey (Adam-mini / tertiary)
}


def apply_pub_style():
    """Apply cohesive publication-grade rcParams with editable PDF/SVG fonts."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.85,
        "xtick.color": "#222222",
        "ytick.color": "#222222",
        "text.color": "#1A1A1A",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })


def style_ax(ax, grid_axis="both", bg="#FAFAFC"):
    """Apply clean off-white canvas, subtle dashed grid, and open top/right spines."""
    ax.set_facecolor(bg)
    ax.grid(True, axis=grid_axis, linestyle="--", linewidth=0.55, alpha=0.45, color="#B0BEC5", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return ax


def add_pareto_zone(ax, x0, x1, ymin=0.73, ymax=1.0, label="Pareto-optimal", label_xy=None):
    """Highlight the Pareto-optimal corner region with a soft green tint."""
    ax.axvspan(x0, x1, ymin=ymin, ymax=ymax, color="#E8F5E9", alpha=0.50, zorder=0)
    if label and label_xy is not None:
        ax.text(label_xy[0], label_xy[1], label, fontsize=7.6, color="#2E7D32",
                fontweight="bold", va="top")


def add_delta_arrow(ax, xy_from, xy_to, text, text_offset=(0.0, 0.06)):
    """Draw a bidirectional dashed comparison arrow with a centered bold label."""
    ax.annotate(
        "", xy=xy_to, xytext=xy_from,
        arrowprops=dict(arrowstyle="<->", color="#455A64", lw=1.0, ls="--"),
        zorder=2,
    )
    mx = 0.5 * (xy_from[0] + xy_to[0]) + text_offset[0]
    my = 0.5 * (xy_from[1] + xy_to[1]) + text_offset[1]
    ax.text(mx, my, text, fontsize=7.6, color="#37474F", fontweight="bold", ha="center", va="bottom")


def add_zoom_inset(ax, xlim, ylim, title="Zoom", width="58%", height="50%", loc="upper right"):
    """Create a crisp white-background zoomed inset axis with dark slate border."""
    axins = inset_axes(ax, width=width, height=height, loc=loc, borderpad=1.0)
    axins.set_facecolor("white")
    axins.grid(True, linestyle=":", linewidth=0.5, alpha=0.55, color="#B0BEC5")
    axins.set_xlim(*xlim)
    axins.set_ylim(*ylim)
    axins.set_title(title, fontsize=7.8, fontweight="bold", pad=3)
    axins.tick_params(labelsize=7.0)
    for sp in axins.spines.values():
        sp.set_edgecolor("#455A64")
        sp.set_linewidth(0.8)
    return axins


def plot_mean_sd(ax, x, curves, color, label, lw=2.0, ls="-", alpha_band=0.15, zorder=4):
    """Plot multi-seed mean curve with sample SD (ddof=1) shaded band."""
    arr = np.asarray(curves, dtype=float)
    mean = arr.mean(axis=0)
    sd = arr.std(axis=0, ddof=1) if arr.shape[0] > 1 else np.zeros_like(mean)
    ax.plot(x, mean, color=color, lw=lw, ls=ls, label=label, zorder=zorder)
    if arr.shape[0] > 1:
        ax.fill_between(x, mean - sd, mean + sd, color=color, alpha=alpha_band, zorder=zorder - 1)
    return mean, sd


def save_pub_fig(fig, out_dir, stem, dpi=240):
    """Save figure simultaneously as editable SVG, Type-42 PDF, and high-DPI PNG."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for ext in ("svg", "pdf", "png"):
        kw = {"bbox_inches": "tight", "facecolor": "white"}
        if ext == "png":
            kw["dpi"] = dpi
        p = out_dir / f"{stem}.{ext}"
        fig.savefig(p, **kw)
        paths[ext] = p
    plt.close(fig)
    return paths
