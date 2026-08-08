"""Restrained publication-style audit figures."""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd

PALETTE = {"ink": "#1D2A33", "blue": "#2B6F8A", "red": "#B65042", "grid": "#D9D7D0"}


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": PALETTE["ink"],
            "axes.labelcolor": PALETTE["ink"],
            "text.color": PALETTE["ink"],
            "xtick.color": PALETTE["ink"],
            "ytick.color": PALETTE["ink"],
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "svg.fonttype": "none",
            "svg.hashsalt": "coderdrift-1.0.1",
            "pdf.fonttype": 42,
        }
    )


def audit_profiles_figure(
    windows: pd.DataFrame,
    changes: pd.DataFrame,
    *,
    svg_path: Path,
    pdf_path: Path,
    maximum_coders: int = 12,
) -> str | None:
    if windows.empty:
        return None
    configure_style()
    coder_ids = list(windows["coder_id"].astype(str).drop_duplicates())[:maximum_coders]
    columns = 3
    rows = (len(coder_ids) + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(7.2, max(2.1, rows * 1.75)), squeeze=False)
    for axis, coder_id in zip(axes.ravel(), coder_ids, strict=False):
        subset = windows.loc[windows["coder_id"].astype(str) == coder_id]
        axis.plot(subset["midpoint"], subset["mean"], color=PALETTE["blue"], lw=1.35)
        coder_changes = changes.loc[
            (changes["coder_id"].astype(str) == coder_id) & changes["location"].notna()
        ]
        for location in coder_changes["location"]:
            axis.axvline(float(location), color=PALETTE["red"], lw=0.9, ls="--")
        axis.text(
            0.02,
            0.96,
            f"Coder {coder_id}",
            transform=axis.transAxes,
            ha="left",
            va="top",
            fontsize=8.5,
            fontweight="normal",
        )
        axis.grid(axis="y", color=PALETTE["grid"], lw=0.5)
        axis.set_ylim(-0.02, 1.02)
        axis.set_xlabel("Annotation order")
        axis.set_ylabel("Mean discordance")
    for axis in axes.ravel()[len(coder_ids) :]:
        axis.set_visible(False)
    fig.subplots_adjust(top=0.97, hspace=0.65, wspace=0.45)
    svg_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(svg_path, bbox_inches="tight", metadata={"Date": "2026-08-07"})
    fig.savefig(
        pdf_path,
        bbox_inches="tight",
        metadata={"CreationDate": None, "ModDate": None},
    )
    plt.close(fig)
    return svg_path.read_text(encoding="utf-8")
