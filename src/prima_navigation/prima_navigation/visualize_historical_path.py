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
        import numpy as np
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

    # ── Figure setup ─────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 8))
    fig.patch.set_facecolor("#0f0f1a")
    ax.set_facecolor("#0f0f1a")

    # ── Coloured line segments ────────────────────────────────────────────────
    # Draw each consecutive segment individually, coloured by elapsed time.
    cmap = cm.get_cmap(colormap)
    norm = mcolors.Normalize(vmin=0.0, vmax=total_duration)

    # Draw thin shadow line for depth effect
    ax.plot(x_arr, y_arr, color="white", linewidth=2.5, alpha=0.08, zorder=1)

    # Coloured scatter — maps elapsed time to colour
    sc = ax.scatter(
        x_arr,
        y_arr,
        c=t_arr,
        cmap=colormap,
        norm=norm,
        s=6,
        linewidths=0,
        zorder=2,
        label="_nolegend_",
    )

    # Draw line segments coloured by time for connectivity
    for i in range(len(x_arr) - 1):
        colour = cmap(norm(t_arr[i]))
        ax.plot(
            x_arr[i : i + 2],
            y_arr[i : i + 2],
            color=colour,
            linewidth=1.4,
            alpha=0.85,
            zorder=2,
        )

    # ── Start / End markers ───────────────────────────────────────────────────
    if show_start_end:
        ax.scatter(
            x_arr[0], y_arr[0],
            s=160, color="#00ff88", marker="o", zorder=5,
            edgecolors="white", linewidths=1.2, label="Start",
        )
        ax.scatter(
            x_arr[-1], y_arr[-1],
            s=160, color="#ff4466", marker="X", zorder=5,
            edgecolors="white", linewidths=1.2, label="End",
        )
        ax.legend(
            facecolor="#1a1a2e",
            edgecolor="#444",
            labelcolor="white",
            fontsize=10,
        )

    # ── Colorbar ─────────────────────────────────────────────────────────────
    cbar = fig.colorbar(sc, ax=ax, pad=0.02)
    cbar.set_label("Elapsed time (s)", color="white", fontsize=11)
    cbar.ax.yaxis.set_tick_params(color="white")
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color="white")
    cbar.outline.set_edgecolor("#555")

    # ── Axes formatting ───────────────────────────────────────────────────────
    ax.set_aspect("equal", adjustable="datalim")   # equivalent to plt.axis('equal')
    ax.grid(True, color="#ffffff", alpha=0.07, linewidth=0.6, linestyle="--")
    ax.set_xlabel("X position (m)", color="white", fontsize=12)
    ax.set_ylabel("Y position (m)", color="white", fontsize=12)
    ax.tick_params(colors="white", which="both")
    for spine in ax.spines.values():
        spine.set_edgecolor("#444")

    # ── Title ─────────────────────────────────────────────────────────────────
    if title is None:
        start_time = metadata.get("start_time", "unknown")
        n_points = len(x_arr)
        env = metadata.get("environment") or "unspecified environment"
        title = (
            f"Actual Executed Trajectory\n"
            f"Started: {start_time}  ·  {n_points} points  ·  "
            f"Duration: {total_duration:.1f} s  ·  {env}"
        )

    ax.set_title(title, color="white", fontsize=13, pad=14)
    fig.tight_layout()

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

    plot_trajectory(
        timestamps, xs, ys, metadata,
        colormap=args.colormap,
        title=args.title,
        output_path=args.output,
        dpi=args.dpi,
        show_start_end=not args.no_start_end,
    )


if __name__ == "__main__":
    main()
