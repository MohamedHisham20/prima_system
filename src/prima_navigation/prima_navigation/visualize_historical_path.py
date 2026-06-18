#!/usr/bin/env python3
"""
visualize_historical_path.py
============================
AfterDawn Visual Prosthetic — Standalone Trajectory Visualiser

Reads a JSON trajectory file produced by `actual_path_recorder` and renders
a publication-ready 2-D top-down view of the actual executed path.

NO ROS 2 / rclpy dependency — runs in any standard Python ≥ 3.8 environment
that has matplotlib and numpy installed.

Usage:
    python3 visualize_historical_path.py path/to/trajectory_20240612_120000.json

Optional flags:
    --colormap  CMAP    Any valid matplotlib colormap name. Default: viridis
    --title     TITLE   Override the figure title.
    --output    FILE    Save figure to file instead of showing interactively.
                        Supports .png, .pdf, .svg, etc.
    --dpi       DPI     Resolution for saved figure. Default: 150
    --no-start-end      Suppress the start / end marker annotations.
"""

import argparse
import json
import sys
from pathlib import Path


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_trajectory(filepath: str) -> tuple[list, list, list, dict]:
    """
    Parse the JSON file produced by actual_path_recorder.

    Returns
    -------
    timestamps : list[float]
    xs         : list[float]
    ys         : list[float]
    metadata   : dict
    """
    path = Path(filepath)
    if not path.exists():
        print(f"[ERROR] File not found: {filepath}", file=sys.stderr)
        sys.exit(1)
    if path.stat().st_size == 0:
        print(f"[ERROR] File is empty: {filepath}", file=sys.stderr)
        sys.exit(1)

    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if "trajectory" not in data:
        print(
            "[ERROR] JSON file does not contain a 'trajectory' key. "
            "Is this file produced by actual_path_recorder?",
            file=sys.stderr,
        )
        sys.exit(1)

    raw: list = data["trajectory"]
    if not raw:
        print("[ERROR] 'trajectory' array is empty — nothing to plot.", file=sys.stderr)
        sys.exit(1)

    # Each element is a dict: {"t": <float>, "x": <float>, "y": <float>}
    try:
        timestamps = [float(pt["t"]) for pt in raw]
        xs         = [float(pt["x"]) for pt in raw]
        ys         = [float(pt["y"]) for pt in raw]
    except (KeyError, TypeError, ValueError) as exc:
        print(
            f"[ERROR] Unexpected point format in trajectory array: {exc}\n"
            f"        Expected objects with keys 't', 'x', 'y'.",
            file=sys.stderr,
        )
        sys.exit(1)

    metadata: dict = data.get("metadata", {})

    return timestamps, xs, ys, metadata


def _relative_seconds(timestamps: list[float]) -> list[float]:
    """Convert absolute epoch timestamps to seconds-from-start."""
    t0 = timestamps[0]
    return [t - t0 for t in timestamps]


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_trajectory(
    timestamps: list[float],
    xs: list[float],
    ys: list[float],
    metadata: dict,
    *,
    colormap: str = "viridis",
    title: str | None = None,
    output_path: str | None = None,
    dpi: int = 150,
    show_start_end: bool = True,
) -> None:
    """Render the 2-D trajectory with a time-coloured line."""

    # Lazy import so the module is usable without matplotlib at parse time
    try:
        import matplotlib.pyplot as plt
        import matplotlib.cm as cm
        import matplotlib.colors as mcolors
        import matplotlib.patches as mpatches
        import numpy as np
        from matplotlib.collections import LineCollection
        from matplotlib.colorbar import ColorbarBase
    except ImportError as exc:
        print(
            f"[ERROR] Required library not found: {exc}\n"
            "Install with:  pip install matplotlib numpy",
            file=sys.stderr,
        )
        sys.exit(1)

    rel_t = _relative_seconds(timestamps)
    total_duration = rel_t[-1] if len(rel_t) > 1 else 1.0

    x_arr = np.asarray(xs, dtype=float)
    y_arr = np.asarray(ys, dtype=float)
    t_arr = np.asarray(rel_t, dtype=float)

    cmap_obj = cm.get_cmap(colormap)
    norm = mcolors.Normalize(vmin=0.0, vmax=total_duration)

    # ── Figure / layout setup ─────────────────────────────────────────────────
    # Two rows: main trajectory axes (tall) + narrow colour-key strip (short)
    fig = plt.figure(figsize=(18, 11), facecolor="#0d0d1c")
    gs = fig.add_gridspec(
        2, 1,
        height_ratios=[14, 1],
        hspace=0.06,
        left=0.06, right=0.93,
        top=0.91, bottom=0.07,
    )
    ax  = fig.add_subplot(gs[0])   # main plot
    axk = fig.add_subplot(gs[1])   # colour-key strip

    ax.set_facecolor("#0d0d1c")

    # ── Build a LineCollection for efficient coloured segments ────────────────
    points = np.column_stack([x_arr, y_arr]).reshape(-1, 1, 2)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)
    lc = LineCollection(
        segments,
        cmap=cmap_obj,
        norm=norm,
        linewidth=2.6,
        alpha=0.92,
        zorder=2,
        capstyle="round",
        joinstyle="round",
    )
    lc.set_array(t_arr[:-1])
    ax.add_collection(lc)

    # Subtle glow / shadow line
    ax.plot(x_arr, y_arr, color="white", linewidth=5, alpha=0.04, zorder=1)

    # Dense scatter for smooth colour blending along the path
    sc = ax.scatter(
        x_arr, y_arr,
        c=t_arr, cmap=colormap, norm=norm,
        s=14, linewidths=0, zorder=3,
        label="_nolegend_",
    )

    # ── Start / End markers ───────────────────────────────────────────────────
    legend_handles = []
    if show_start_end:
        ax.scatter(
            x_arr[0], y_arr[0],
            s=280, color="#00ff88", marker="o", zorder=6,
            edgecolors="white", linewidths=2.0,
        )
        ax.annotate(
            " Start",
            xy=(x_arr[0], y_arr[0]),
            color="#00ff88", fontsize=16, fontweight="bold",
            va="center", zorder=7,
        )
        ax.scatter(
            x_arr[-1], y_arr[-1],
            s=280, color="#ff4466", marker="X", zorder=6,
            edgecolors="white", linewidths=2.0,
        )
        ax.annotate(
            " End",
            xy=(x_arr[-1], y_arr[-1]),
            color="#ff4466", fontsize=16, fontweight="bold",
            va="center", zorder=7,
        )
        legend_handles = [
            mpatches.Patch(color="#00ff88", label="Start position"),
            mpatches.Patch(color="#ff4466", label="End position"),
        ]

    # ── Stats text box ────────────────────────────────────────────────────────
    path_len = float(np.sum(np.hypot(np.diff(x_arr), np.diff(y_arr))))
    stats_txt = (
        f"Points : {len(x_arr):,}\n"
        f"Duration: {total_duration:.1f} s\n"
        f"Path len: {path_len:.2f} m"
    )
    ax.text(
        0.015, 0.985, stats_txt,
        transform=ax.transAxes,
        color="#ccccdd", fontsize=15,
        va="top", ha="left",
        linespacing=1.8,
        bbox=dict(boxstyle="round,pad=0.6", facecolor="#1a1a2e",
                  edgecolor="#444", alpha=0.85),
        zorder=8,
    )

    # ── Legend ────────────────────────────────────────────────────────────────
    if legend_handles:
        ax.legend(
            handles=legend_handles,
            loc="lower right",
            facecolor="#1a1a2e",
            edgecolor="#444",
            labelcolor="white",
            fontsize=15,
            framealpha=0.88,
        )

    # ── Main colorbar (right side) ────────────────────────────────────────────
    sm = cm.ScalarMappable(cmap=cmap_obj, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, pad=0.015, fraction=0.028, aspect=35)
    cbar.set_label("Elapsed time (s)", color="white", fontsize=16, labelpad=12)
    # Explicit ticks at evenly spaced intervals
    n_ticks = 6
    tick_vals = np.linspace(0.0, total_duration, n_ticks)
    cbar.set_ticks(tick_vals)
    cbar.set_ticklabels([f"{v:.1f} s" for v in tick_vals])
    cbar.ax.yaxis.set_tick_params(color="white", labelsize=14)
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color="white")
    cbar.outline.set_edgecolor("#555")
    # Extra labels at very top/bottom of the bar
    cbar.ax.text(
        0.5, -0.02, "t = 0",
        transform=cbar.ax.transAxes,
        ha="center", va="top", color="#aaaacc", fontsize=13,
    )
    cbar.ax.text(
        0.5, 1.02, f"t = {total_duration:.1f} s",
        transform=cbar.ax.transAxes,
        ha="center", va="bottom", color="#aaaacc", fontsize=13,
    )

    # ── Axes formatting ───────────────────────────────────────────────────────
    ax.autoscale_view()
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True, color="#ffffff", alpha=0.06, linewidth=0.7, linestyle="--")
    ax.set_xlabel("X position (m)", color="#ccccdd", fontsize=17, labelpad=10)
    ax.set_ylabel("Y position (m)", color="#ccccdd", fontsize=17, labelpad=10)
    ax.tick_params(colors="#aaaacc", which="both", labelsize=14)
    for spine in ax.spines.values():
        spine.set_edgecolor("#333355")

    # ── Title ─────────────────────────────────────────────────────────────────
    if title is None:
        start_time = metadata.get("start_time", "unknown")
        n_points = len(x_arr)
        env = metadata.get("environment") or "unspecified environment"
        title = (
            f"Actual Executed Trajectory  ·  Started: {start_time}  ·  "
            f"{n_points:,} points  ·  Duration: {total_duration:.1f} s  ·  {env}"
        )

    fig.suptitle(title, color="white", fontsize=18, fontweight="semibold", y=0.978)

    # ── Colour-key gradient strip (bottom panel) ──────────────────────────────
    gradient = np.linspace(0, 1, 512).reshape(1, -1)
    axk.imshow(
        gradient, aspect="auto",
        cmap=cmap_obj,
        extent=[0, total_duration, 0, 1],
        origin="lower",
    )
    axk.set_facecolor("#0d0d1c")
    axk.set_yticks([])
    axk.set_xlim(0, total_duration)

    # Tick marks every ~10 % of total duration
    strip_ticks = np.linspace(0, total_duration, 11)
    axk.set_xticks(strip_ticks)
    axk.set_xticklabels([f"{v:.1f}" for v in strip_ticks],
                        color="#aaaacc", fontsize=13)
    axk.set_xlabel("← Time progression →   (seconds from start)",
                   color="#aaaacc", fontsize=14, labelpad=5)
    axk.tick_params(colors="#aaaacc", which="both", labelsize=13)
    for spine in axk.spines.values():
        spine.set_edgecolor("#333355")

    # "START" / "END" labels on the strip
    axk.text(0.0, 0.5, "  START", transform=axk.transAxes,
             color="#00ff88", fontsize=13, fontweight="bold",
             va="center", ha="left")
    axk.text(1.0, 0.5, "END  ", transform=axk.transAxes,
             color="#ff4466", fontsize=13, fontweight="bold",
             va="center", ha="right")

    # ── Output ────────────────────────────────────────────────────────────────
    if output_path:
        fig.savefig(output_path, dpi=dpi, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        print(f"[OK] Figure saved → {output_path}")
    else:
        plt.show()

    plt.close(fig)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="visualize_historical_path",
        description=(
            "AfterDawn — visualise a saved /odom trajectory JSON file.\n"
            "Produced by the actual_path_recorder ROS 2 node."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "json_file",
        metavar="JSON_FILE",
        help="Path to the trajectory JSON file to visualise.",
    )
    p.add_argument(
        "--colormap", "-c",
        default="viridis",
        metavar="CMAP",
        help="Matplotlib colormap name for time progression. Default: viridis",
    )
    p.add_argument(
        "--title", "-t",
        default=None,
        metavar="TITLE",
        help="Override the auto-generated figure title.",
    )
    p.add_argument(
        "--output", "-o",
        default=None,
        metavar="FILE",
        help="Save figure to FILE (.png/.pdf/.svg) instead of displaying it.",
    )
    p.add_argument(
        "--dpi",
        type=int,
        default=150,
        metavar="DPI",
        help="Resolution (dots per inch) when saving to file. Default: 150",
    )
    p.add_argument(
        "--no-start-end",
        action="store_true",
        help="Suppress start (green circle) and end (red X) markers.",
    )
    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    timestamps, xs, ys, metadata = load_trajectory(args.json_file)

    print(
        f"[INFO] Loaded {len(timestamps)} trajectory points.\n"
        f"       Dataset  : {metadata.get('dataset', 'N/A')}\n"
        f"       Started  : {metadata.get('start_time', 'N/A')}\n"
        f"       Duration : {timestamps[-1] - timestamps[0]:.2f} s\n"
        f"       Colormap : {args.colormap}"
    )

    # Auto-derive output path: same directory and stem as the JSON, with .png extension
    if args.output is None:
        json_path = Path(args.json_file)
        output_path = str(json_path.parent / (json_path.stem + ".png"))
        print(f"[INFO] No --output specified. Saving to: {output_path}")
    else:
        output_path = args.output

    plot_trajectory(
        timestamps, xs, ys, metadata,
        colormap=args.colormap,
        title=args.title,
        output_path=output_path,
        dpi=args.dpi,
        show_start_end=not args.no_start_end,
    )


if __name__ == "__main__":
    main()
