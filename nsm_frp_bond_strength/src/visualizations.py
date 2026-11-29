"""
Publication-Grade Visualization Suite Replicating All Key Diagrams from Kumar et al. (2024):
  - Fig 1     : Variable Distributions (11 Solid Pie Charts + Cyan Min/Max/Mean/SD Summary Boxes)
  - Fig 2     : Categorical Contribution Donut Charts with Side Legends (Bar Type, Surface, Failure Mode)
  - Fig 4-9   : 3-Panel Diagnostic Plots per ML Model (Scatter, Green Error Frequency, Performance Ratio)
  - Fig 8     : Standalone 3-Panel Diagnostic Plot for Best-Performing XGBoost Model
  - Fig 9-13  : 3-Panel Diagnostic Grid for Analytical/Design Guidelines (Cyan Error Frequency)
  - Fig 14    : 7-Panel Radar/Spider Performance Comparison Charts with Vertex Dots & Best-Model Marker
  - Fig 15    : Two-Panel Polar Taylor Diagrams (Analytical vs ML Models)
  - Fig 16    : Failure Mode Scatter Plots (FN_exp vs FN_pred) for all 6 ML Models
  - Fig 17    : SHAP Explainability Plots (True Beeswarm Summary + Mean |SHAP| Feature Importance)
  - Fig 18    : Partial Dependence Plots (3x3 PDP + ICE + Data Density Bars for all 9 Inputs)
  - Fig 19    : NSM FRP-to-Concrete Pullout Specimen Engineering Schematic Diagram
  - Fig 20    : Table S3 Source Study Coverage & Per-Study XGBoost Accuracy ([21]-[40])
"""

import os
import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap
from sklearn.inspection import partial_dependence

from src.preprocess import FEATURE_COLUMNS
from src.analytical_models import compute_table5_breakdown


PAPER_RC = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.75,
    "xtick.direction": "in",
    "ytick.direction": "in",
}

FEATURE_MATH_LABELS = {
    "fc_MPa": r"$f'_c$",
    "Lb_mm": r"$L_b$",
    "Df_mm": r"$D_f$",
    "Ef_GPa": r"$E_f$",
    "ff_MPa": r"$f_f$",
    "Wg_mm": r"$W_g$",
    "Dg_mm": r"$D_g$",
    "FRP_BT": r"$FRP_{BT}$",
    "FRP_ST": r"$FRP_{ST}$",
}

FEATURE_UNITS_LABELS = {
    "fc_MPa": r"(a) $f'_c$ (MPa)",
    "Lb_mm": r"(b) $L_b$ (mm)",
    "Df_mm": r"(c) $D_f$ (mm)",
    "Ef_GPa": r"(d) $E_f$ (GPa)",
    "ff_MPa": r"(e) $f_f$ (MPa)",
    "Wg_mm": r"(f) $W_g$ (mm)",
    "Dg_mm": r"(g) $D_g$ (mm)",
    "FRP_BT": r"(h) $FRP_{BT}$",
    "FRP_ST": r"(i) $FRP_{ST}$",
}


def _fmt_num(val: float) -> str:
    """Formats numbers cleanly without redundant trailing zeros."""
    if abs(val - round(val)) < 1e-6:
        return str(int(round(val)))
    s = f"{val:.2f}".rstrip("0").rstrip(".")
    return s


def _partition_continuous_bins(vals: np.ndarray, edges: list) -> tuple[list[int], list[str]]:
    """Partitions vals cleanly across edges with inclusive endpoints and actual min-max labels."""
    counts = []
    labels = []
    for idx in range(len(edges) - 1):
        lo, hi = edges[idx], edges[idx + 1]
        if idx == 0:
            mask = (vals >= lo) & (vals <= hi)
        else:
            mask = (vals > lo) & (vals <= hi)
        sub = vals[mask]
        counts.append(int(len(sub)))
        if len(sub) == 0:
            labels.append(f"{_fmt_num(lo)}–{_fmt_num(hi)}")
        else:
            s_min, s_max = float(sub.min()), float(sub.max())
            if abs(s_max - s_min) < 1e-6:
                labels.append(_fmt_num(s_min))
            else:
                labels.append(f"{_fmt_num(s_min)}–{_fmt_num(s_max)}")
    assert sum(counts) == len(vals), f"Bin partition count mismatch: {sum(counts)} vs {len(vals)}"
    return counts, labels


def _partition_discrete_bins(vals: np.ndarray, groups: list) -> tuple[list[int], list[str]]:
    """Partitions integer/categorical values into discrete inclusive groups."""
    counts = []
    labels = []
    for grp in groups:
        if isinstance(grp, (tuple, list)):
            lo, hi = grp
            mask = (vals >= lo) & (vals <= hi)
            lbl = _fmt_num(lo) if lo == hi else f"{_fmt_num(lo)}–{_fmt_num(hi)}"
        else:
            mask = vals == grp
            lbl = _fmt_num(grp)
        counts.append(int(np.sum(mask)))
        labels.append(lbl)
    assert sum(counts) == len(vals), f"Discrete partition count mismatch: {sum(counts)} vs {len(vals)}"
    return counts, labels


def plot_fig1_variable_distributions(df: pd.DataFrame, plots_dir: str):
    """Generates Fig. 1: 11 Solid Pie Charts with Cyan Statistical Summary Boxes."""
    specs = [
        ("fc_MPa", r"(a) $f'_c$ (MPa)", "cont", [23.0, 27.5, 35.0, 47.0, 66.25]),
        ("Lb_mm", r"(b) $L_b$ (mm)", "cont", [14.4, 96.0, 192.0, 271.2, 457.2]),
        ("Df_mm", r"(c) $D_f$ (mm)", "cont", [5.0, 8.0, 10.0, 11.3, 24.0]),
        ("Ef_GPa", r"(d) $E_f$ (GPa)", "cont", [37.17, 65.0, 115.0, 145.0, 234.43]),
        ("ff_MPa", r"(e) $f_f$ (MPa)", "cont", [749.0, 1350.0, 1850.0, 2300.0, 4826.5]),
        ("Wg_mm", r"(f) $W_g$ (mm)", "cont", [6.0, 14.0, 17.0, 20.0, 30.0]),
        ("Dg_mm", r"(g) $D_g$ (mm)", "cont", [10.0, 14.5, 19.0, 23.0, 40.0]),
        ("FRP_BT", r"(h) $FRP_{BT}$", "disc", [1, 2, 3]),
        ("FRP_ST", r"(i) $FRP_{ST}$", "disc", [(1, 2), (3, 4), (5, 6), 7]),
        ("Pu_kN", r"(j) $P_u$ (kN)", "cont", [7.17, 28.0, 40.0, 52.0, 127.52]),
        ("FN", r"(k) $F_N$", "disc", [(1, 5), (6, 9), (10, 12), (13, 16)]),
    ]

    with plt.rc_context(PAPER_RC):
        fig = plt.figure(figsize=(13.5, 17.2), facecolor="white")
        gs = GridSpec(4, 6, figure=fig, hspace=0.54, wspace=0.35, top=0.96, bottom=0.11, left=0.04, right=0.96)
        slot_coords = [
            (0, slice(0, 2)), (0, slice(2, 4)), (0, slice(4, 6)),
            (1, slice(0, 2)), (1, slice(2, 4)), (1, slice(4, 6)),
            (2, slice(0, 2)), (2, slice(2, 4)), (2, slice(4, 6)),
            (3, slice(1, 3)), (3, slice(3, 5)),
        ]
        palette = ["#00b800", "#ffa000", "#ffea00", "#ee1c1c"]

        for (col, title, kind, bins), (row_idx, col_slice) in zip(specs, slot_coords):
            ax = fig.add_subplot(gs[row_idx, col_slice])
            vals = df[col].values
            if kind == "cont":
                counts, labels = _partition_continuous_bins(vals, bins)
            else:
                counts, labels = _partition_discrete_bins(vals, bins)

            wedges, texts, autotexts = ax.pie(
                counts,
                labels=labels,
                autopct="%1.1f%%",
                startangle=0,
                counterclock=True,
                radius=1.05,
                colors=palette[: len(counts)],
                wedgeprops=dict(edgecolor="black", linewidth=0.7),
                textprops=dict(fontsize=9.5, color="black"),
                labeldistance=1.13,
                pctdistance=0.62,
            )
            for at in autotexts:
                at.set_fontsize(8.8)
                at.set_color("black")

            stat_text = (
                f"Min. = {_fmt_num(float(vals.min()))}; Max. = {_fmt_num(float(vals.max()))}\n"
                f"Mean = {vals.mean():.2f}; SD = {vals.std(ddof=1):.2f}"
            )
            ax.text(
                0.5,
                -0.11,
                stat_text,
                transform=ax.transAxes,
                ha="center",
                va="top",
                fontsize=9.0,
                color="black",
                bbox=dict(boxstyle="square,pad=0.35", facecolor="#00d5ff", edgecolor="#333333", linewidth=0.55),
            )
            ax.text(0.5, -0.34, title, transform=ax.transAxes, ha="center", va="top", fontsize=11.0)

        fig.text(
            0.5,
            0.015,
            f"Fig. 1. Distribution of input and output variables with statistical parameters (N = {len(df)}).",
            ha="center",
            fontsize=11.0,
            fontweight="bold",
        )
        out = os.path.join(plots_dir, "fig1_variable_distributions.png")
        plt.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
        plt.close()
        print(f"  ✓ Saved {os.path.basename(out)}")


def plot_fig2_categorical_contributions(df: pd.DataFrame, plots_dir: str):
    """Generates Fig. 2: Categorical Contribution Donut Charts with Clean Side Legends."""
    n_total = len(df)
    with plt.rc_context(PAPER_RC):
        fig = plt.figure(figsize=(14.0, 8.2), facecolor="white")

        # (a) FRP Bar Types
        ax_a = fig.add_axes([0.03, 0.54, 0.25, 0.38])
        bt_counts = df["FRP_BT"].value_counts()
        bt_items = [(1, "Basalt (B)", "#00b4e6"), (2, "Carbon (C)", "#dd6be6"), (3, "Glass (G)", "#00994d")]
        bt_vals = [int(bt_counts.get(k, 0)) for k, _, _ in bt_items]
        bt_colors = [c for _, _, c in bt_items]
        bt_leg = [f"{lbl} ({cnt / n_total * 100:.2f}%)" for (_, lbl, _), cnt in zip(bt_items, bt_vals)]
        ax_a.pie(
            bt_vals,
            startangle=90,
            counterclock=False,
            colors=bt_colors,
            wedgeprops=dict(width=0.48, edgecolor="white", linewidth=1.2),
        )
        handles_a = [patches.Patch(facecolor=c, edgecolor="none", label=l) for c, l in zip(bt_colors, bt_leg)]
        ax_a.legend(handles=handles_a, loc="center left", bbox_to_anchor=(0.98, 0.5), frameon=False, fontsize=10.5, handlelength=1.4, handleheight=1.1)
        ax_a.text(0.5, -0.08, "(a)", transform=ax_a.transAxes, ha="center", va="top", fontsize=12.5)

        # (b) Bar Surface Types
        ax_b = fig.add_axes([0.46, 0.54, 0.25, 0.38])
        st_items = [
            (1, "DB/RIB", "#00b4e6"),
            (2, "GB", "#ff7f0e"),
            (3, "RUF", "#dd6be6"),
            (4, "SMTH", "#11cc11"),
            (5, "SB/SC", "#8b9cf6"),
            (6, "SW/HB", "#c48b00"),
            (7, "SB+H/SC+H/SW+SC", "#0086a8"),
        ]
        st_counts = df["FRP_ST"].value_counts()
        st_vals = [int(st_counts.get(k, 0)) for k, _, _ in st_items]
        st_colors = [c for _, _, c in st_items]
        st_leg = [f"{lbl} ({cnt / n_total * 100:.2f}%)" for (_, lbl, _), cnt in zip(st_items, st_vals)]
        ax_b.pie(
            st_vals,
            startangle=90,
            counterclock=False,
            colors=st_colors,
            wedgeprops=dict(width=0.48, edgecolor="white", linewidth=1.2),
        )
        handles_b = [patches.Patch(facecolor=c, edgecolor="none", label=l) for c, l in zip(st_colors, st_leg)]
        ax_b.legend(handles=handles_b, loc="center left", bbox_to_anchor=(0.98, 0.5), frameon=False, fontsize=10.0, handlelength=1.4, handleheight=1.1)
        ax_b.text(0.5, -0.08, "(b)", transform=ax_b.transAxes, ha="center", va="top", fontsize=12.5)

        # (c) Failure Modes 1..16
        ax_c = fig.add_axes([0.03, 0.11, 0.25, 0.38])
        fn_colors = [
            "#00b4e6", "#aa66cc", "#00cc99", "#008000",
            "#ff4444", "#c48b00", "#f49ac2", "#ff7f0e",
            "#0044cc", "#0086a8", "#5c85d6", "#bdbdbd",
            "#00994d", "#8c564b", "#ffea00", "#1e90ff",
        ]
        fn_counts = df["FN"].value_counts()
        fn_vals = [int(fn_counts.get(k, 0)) for k in range(1, 17)]
        fn_leg = [f"{k} ({cnt / n_total * 100:.2f}%)" for k, cnt in zip(range(1, 17), fn_vals)]
        ax_c.pie(
            fn_vals,
            startangle=90,
            counterclock=False,
            colors=fn_colors,
            wedgeprops=dict(width=0.48, edgecolor="white", linewidth=1.0),
        )
        # Reorder handles so ncol=4 fills column-wise (1..4, 5..8, 9..12, 13..16)
        handles_c = [patches.Patch(facecolor=c, edgecolor="none", label=l) for c, l in zip(fn_colors, fn_leg)]
        col_order = [r + 4 * c for r in range(4) for c in range(4)]
        handles_c_ordered = [handles_c[idx] for idx in col_order]
        ax_c.legend(
            handles=handles_c_ordered,
            loc="center left",
            bbox_to_anchor=(1.04, 0.5),
            ncol=4,
            frameon=False,
            fontsize=10.5,
            columnspacing=1.8,
            handlelength=1.4,
            handleheight=1.1,
        )
        ax_c.text(0.5, -0.08, "(c)", transform=ax_c.transAxes, ha="center", va="top", fontsize=12.5)

        fig.text(
            0.5,
            0.02,
            f"Fig. 2. (a) Contribution of FRP bars, (b) contribution of bar surface type, and (c) type of failure in the collected dataset (N = {n_total}).",
            ha="center",
            fontsize=11.0,
            fontweight="bold",
        )
        out = os.path.join(plots_dir, "fig2_categorical_contributions.png")
        plt.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
        plt.close()
        print(f"  ✓ Saved {os.path.basename(out)}")


def _draw_3panel_diagnostic(
    ax_row,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_label: str,
    hist_color: str = "#00c853",
    tol_kn: float = 2.0,
    ratio_tol: float = 0.08,
):
    """Draws exact 3-panel paper layout: (a) Scatter, (b) Error Frequency, (c) Performance Ratio."""
    stats = compute_table5_breakdown(y_true, y_pred, tol_kn=tol_kn, ratio_tol=ratio_tol)
    ax1, ax2, ax3 = ax_row

    # Panel (a): Scatter Plot (Pink above, Green on best-fitted line, Slate Purple below)
    diff = y_pred - y_true
    on_mask = np.abs(diff) <= tol_kn
    above_mask = diff > tol_kn
    below_mask = diff < -tol_kn

    ax1.scatter(y_true[above_mask], y_pred[above_mask], color="#ff1493", s=24, alpha=0.88, edgecolors="none", zorder=2, label=f"{stats['SP_above_pct']:05.2f}%")
    ax1.scatter(y_true[on_mask], y_pred[on_mask], color="#009e3c", s=26, alpha=0.92, edgecolors="none", zorder=3, label=f"{stats['SP_on_pct']:05.2f}%")
    ax1.scatter(y_true[below_mask], y_pred[below_mask], color="#7b68ee", s=24, alpha=0.88, edgecolors="none", zorder=2, label=f"{stats['SP_below_pct']:05.2f}%")

    raw_max = max(float(y_true.max()), float(y_pred.max()))
    if raw_max <= 132.0:
        lim_max = 132.0
        ticks = [0, 22, 44, 66, 88, 110, 132]
    else:
        lim_max = 144.0
        ticks = [0, 24, 48, 72, 96, 120, 144]

    ax1.plot([0, lim_max], [0, lim_max], "k--", linewidth=0.9, zorder=4)
    ax1.set_xlim(0, lim_max)
    ax1.set_ylim(0, lim_max)
    ax1.set_xticks(ticks)
    ax1.set_yticks(ticks)
    ax1.set_xlabel(r"$P_{u,exp}$ (kN)", fontsize=10)
    ax1.set_ylabel(r"$P_{u,pred}$ (kN)", fontsize=10)
    leg1 = ax1.legend(loc="upper left", fontsize=8.5, frameon=True, facecolor="white", edgecolor="#999999", handletextpad=0.3, borderpad=0.35, markerscale=1.15)
    leg1.get_frame().set_linewidth(0.6)
    ax1.grid(True, linestyle=":", linewidth=0.6, alpha=0.65)
    ax1.text(0.5, -0.22, f"(a) {model_label}", transform=ax1.transAxes, ha="center", va="top", fontsize=10.5)

    # Panel (b): Frequency Error Plot (Exp - Pred)
    err = y_true - y_pred
    ax2.hist(err, bins=11, color=hist_color, edgecolor="black", linewidth=0.55)
    ax2.axvline(0.0, color="black", linestyle="--", linewidth=0.9)
    ax2.set_xlabel("Error (kN)", fontsize=10)
    ax2.set_ylabel("Frequency", fontsize=10)
    ax2.grid(True, linestyle=":", linewidth=0.6, alpha=0.65)
    ax2.text(0.5, -0.22, "(b)", transform=ax2.transAxes, ha="center", va="top", fontsize=10.5)

    # Panel (c): Performance Ratio Plot (Pred / Exp vs Sample Index)
    idx = np.arange(1, len(y_true) + 1)
    pr = y_pred / np.maximum(y_true, 1e-6)
    pr_best = np.abs(pr - 1.0) <= ratio_tol
    pr_over = pr > (1.0 + ratio_tol)
    pr_under = pr < (1.0 - ratio_tol)

    ax3.scatter(idx[pr_over], pr[pr_over], color="#e60000", s=20, alpha=0.85, edgecolors="none", zorder=2)
    ax3.scatter(idx[pr_under], pr[pr_under], color="#0000cc", s=20, alpha=0.85, edgecolors="none", zorder=2)
    ax3.scatter(idx[pr_best], pr[pr_best], color="#006600", s=22, alpha=0.90, edgecolors="none", zorder=3)
    ax3.axhline(1.0, color="black", linestyle="--", linewidth=0.9, zorder=4)
    ax3.set_xlim(0, len(y_true) + 10)
    ax3.set_xticks(list(range(0, len(y_true) + 1, 50)))
    ax3.set_xlabel("Number of dataset", fontsize=10)
    ax3.set_ylabel("Pred./Exp.", fontsize=10)
    ax3.grid(True, linestyle=":", linewidth=0.6, alpha=0.65)
    ax3.text(0.5, -0.22, "(c)", transform=ax3.transAxes, ha="center", va="top", fontsize=10.5)


def _add_shared_diagnostic_legends(fig, y_pos: float = 0.035):
    """Adds the two paper-style shared legends below panels (a) and (c)."""
    left_handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#ff1493", markersize=8.5, label="Dataset above best-fitted line"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#009e3c", markersize=8.5, label="Dataset on best-fitted line"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#7b68ee", markersize=8.5, label="Dataset below best-fitted line"),
    ]
    right_handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#e60000", markersize=8.5, label="Over-fitted dataset"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#006600", markersize=8.5, label="Best-fitted dataset"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#0000cc", markersize=8.5, label="Under-fitted dataset"),
    ]
    fig.legend(handles=left_handles, loc="lower left", bbox_to_anchor=(0.07, y_pos), frameon=False, fontsize=9.5, handletextpad=0.4)
    fig.legend(handles=right_handles, loc="lower right", bbox_to_anchor=(0.94, y_pos), frameon=False, fontsize=9.5, handletextpad=0.4)


def plot_diagnostic_grids(y_true: np.ndarray, ml_preds: dict, analytical_preds: dict, plots_dir: str):
    """Generates Figs. 4-9 (ML 3-panel plots), Fig. 8 (XGB standalone), and Figs. 9-13 (Analytical)."""
    with plt.rc_context(PAPER_RC):
        # 1. Combined ML 3-panel grid (Figs. 4-9)
        fig_ml, axes_ml = plt.subplots(len(ml_preds), 3, figsize=(13.5, 3.45 * len(ml_preds)), facecolor="white")
        for i, (name, yp) in enumerate(ml_preds.items()):
            _draw_3panel_diagnostic(axes_ml[i], y_true, yp, name, hist_color="#00c853")
        fig_ml.subplots_adjust(left=0.07, right=0.98, top=0.97, bottom=0.105, hspace=0.44, wspace=0.28)
        _add_shared_diagnostic_legends(fig_ml, y_pos=0.022)
        fig_ml.text(
            0.5,
            0.006,
            "Figs. 4–9. Results of ML models (a) scatter plot, (b) frequency error plot, and (c) performance ratio plot.",
            ha="center",
            fontsize=10.5,
            fontweight="bold",
        )
        out_ml = os.path.join(plots_dir, "fig4_to_9_ml_models_diagnostics.png")
        plt.savefig(out_ml, dpi=300, bbox_inches="tight", facecolor="white")
        plt.close()
        print(f"  ✓ Saved {os.path.basename(out_ml)}")

        # 2. Standalone XGBoost 3-panel plot (Fig. 8)
        fig_xgb, axes_xgb = plt.subplots(1, 3, figsize=(13.5, 5.0), facecolor="white")
        _draw_3panel_diagnostic(axes_xgb, y_true, ml_preds["XGB"], "XGBoost", hist_color="#00c853")
        fig_xgb.subplots_adjust(left=0.07, right=0.98, top=0.95, bottom=0.40, wspace=0.28)
        _add_shared_diagnostic_legends(fig_xgb, y_pos=0.08)
        fig_xgb.text(
            0.5,
            0.015,
            "Fig. 8. Results of XGBoost model (a) scatter plot, (b) frequency error plot, and (c) performance ratio plot.",
            ha="center",
            fontsize=10.5,
            fontweight="bold",
        )
        out_xgb = os.path.join(plots_dir, "fig8_xgb_diagnostics.png")
        plt.savefig(out_xgb, dpi=300, bbox_inches="tight", facecolor="white")
        plt.close()
        print(f"  ✓ Saved {os.path.basename(out_xgb)}")

        # 3. Analytical & Design Guidelines 5-row grid (Cyan Histograms)
        fig_an, axes_an = plt.subplots(len(analytical_preds), 3, figsize=(13.5, 3.45 * len(analytical_preds)), facecolor="white")
        for i, (name, yp) in enumerate(analytical_preds.items()):
            _draw_3panel_diagnostic(axes_an[i], y_true, yp, name, hist_color="#00bcd4")
        fig_an.subplots_adjust(left=0.07, right=0.98, top=0.97, bottom=0.125, hspace=0.44, wspace=0.28)
        _add_shared_diagnostic_legends(fig_an, y_pos=0.025)
        fig_an.text(
            0.5,
            0.006,
            "Figs. 9–13. Results of design guidelines & analytical model (a) scatter plot, (b) frequency error plot, and (c) performance ratio plot.",
            ha="center",
            fontsize=10.5,
            fontweight="bold",
        )
        out_an = os.path.join(plots_dir, "fig9_to_13_analytical_diagnostics.png")
        plt.savefig(out_an, dpi=300, bbox_inches="tight", facecolor="white")
        plt.close()
        print(f"  ✓ Saved {os.path.basename(out_an)}")


def plot_fig14_radar_comparison(table3_df: pd.DataFrame, table4_df: pd.DataFrame, plots_dir: str):
    """Generates Fig. 14: 7-Panel Radar Comparison with Colored Vertex Dots, Black Best-Model Marker & Legend."""
    ml_all = table3_df[table3_df["Split"] == "All"][["Model", "R", "MAE", "MAPE", "RMSE", "NS", "a20_index", "SI"]]
    combined = pd.concat([table4_df[["Model", "R", "MAE", "MAPE", "RMSE", "NS", "a20_index", "SI"]], ml_all], ignore_index=True)

    model_styles = [
        ("ACI 440.2R-08", "ACI 440.2R-08", "#ff2e93"),
        ("SA", "SA", "#6a5acd"),
        ("ACI 440.1R-15", "ACI 440.1R-15", "#e60000"),
        ("Zhang et al.", "Zhang et al.", "#004d00"),
        ("CSA-S806", "CSA S806-12", "#0000cc"),
        ("LR", "LR", "#ffea00"),
        ("DT", "DT", "#00c800"),
        ("GBT", "GBT", "#0099cc"),
        ("RF", "RF", "#ff9900"),
        ("XGB", "XGB", "#7d5a8c"),
        ("ANN", "ANN", "#8d4e2a"),
    ]
    # Preserve deterministic order matching model_styles
    order_map = {m: i for i, (m, _, _) in enumerate(model_styles)}
    combined = combined.sort_values(by="Model", key=lambda s: s.map(order_map)).reset_index(drop=True)

    models = combined["Model"].tolist()
    n_models = len(models)
    angles = np.linspace(0, 2 * np.pi, n_models, endpoint=False).tolist()
    angles_closed = angles + angles[:1]

    metrics_cfg = [
        ("R", "R-value", "(a)", "#33e5ff", "max", (0.35, 1.08), [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]),
        ("MAE", "MAE  (kN)", "(b)", "#66e066", "min", (0.0, 18.5), [0, 5, 10, 15]),
        ("MAPE", "MAPE  (%)", "(c)", "#8090ff", "min", (0.0, 46.0), [0, 10, 20, 30, 40]),
        ("RMSE", "RMSE  (kN)", "(d)", "#3ad6b0", "min", (0.0, 23.0), [0, 5, 10, 15, 20]),
        ("NS", "NS", "(e)", "#b866ff", "max", (-0.50, 1.18), [-0.4, 0.0, 0.4, 0.8, 1.0]),
        ("a20_index", "a20-index", "(f)", "#ffe633", "max", (0.0, 1.12), [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]),
        ("SI", "SI", "(g)", "#ff6666", "min", (0.0, 0.58), [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]),
    ]

    with plt.rc_context(PAPER_RC):
        fig = plt.figure(figsize=(13.5, 13.5), facecolor="white")
        gs = GridSpec(3, 3, figure=fig, hspace=0.44, wspace=0.25, top=0.95, bottom=0.07, left=0.05, right=0.95)

        for idx, (col, label_txt, sub_lbl, fill_c, best_mode, (rmin, rmax), rticks) in enumerate(metrics_cfg):
            row, c_idx = divmod(idx, 3)
            ax = fig.add_subplot(gs[row, c_idx], polar=True)
            ax.set_theta_zero_location("N")
            ax.set_theta_direction(-1)
            ax.set_rlabel_position(346)

            vals = combined[col].values.astype(float)
            vals_closed = np.append(vals, vals[0])

            ax.plot(angles_closed, vals_closed, color="#d32f2f", linewidth=1.1, zorder=3)
            ax.fill(angles_closed, vals_closed, color=fill_c, alpha=0.65, zorder=2)

            ax.set_ylim(rmin, rmax)
            ax.set_yticks(rticks)
            ax.set_yticklabels([_fmt_num(t) if abs(t) >= 1 or t == 0 else f"{t:.1f}" for t in rticks], fontsize=8.5, zorder=6)
            ax.set_xticks(angles)
            ax.set_xticklabels([])
            ax.grid(True, color="#b0b0b0", linewidth=0.55)
            ax.spines["polar"].set_color("#888888")
            ax.spines["polar"].set_linewidth(0.75)

            # Colored model dots placed on the outer perimeter ring
            for ang, (_, _, dot_c) in zip(angles, model_styles):
                ax.plot(
                    ang,
                    rmax,
                    marker="o",
                    markersize=10.5,
                    color=dot_c,
                    markeredgecolor="black",
                    markeredgewidth=0.6,
                    clip_on=False,
                    zorder=8,
                )

            # Black square marker on the best-fitted model vertex
            best_idx = int(np.argmax(vals) if best_mode == "max" else np.argmin(vals))
            ax.plot(angles[best_idx], vals[best_idx], marker="s", markersize=6.8, color="black", zorder=10)

            # Metric color swatch + name + (a) sub-caption below wheel
            swatch_ax = ax.inset_axes([0.18, -0.20, 0.64, 0.10], transform=ax.transAxes)
            swatch_ax.axis("off")
            swatch_ax.add_patch(patches.Rectangle((0.02, 0.15), 0.24, 0.70, facecolor=fill_c, edgecolor="none"))
            swatch_ax.text(0.34, 0.48, label_txt, va="center", ha="left", fontsize=10.5)
            ax.text(0.5, -0.32, sub_lbl, transform=ax.transAxes, ha="center", va="top", fontsize=11.0)

        # Bottom-right 2-column legend in slots (2, 1:3)
        leg_ax = fig.add_subplot(gs[2, 1:3])
        leg_ax.axis("off")
        left_handles = [
            Line2D([0], [0], marker="o", color="w", markerfacecolor=c, markeredgecolor="black", markeredgewidth=0.6, markersize=11, label=disp)
            for _, disp, c in model_styles[:5]
        ] + [
            Line2D([0], [0], marker="s", color="w", markerfacecolor="black", markersize=8.5, label="Performance of the best fitted model")
        ]
        right_handles = [
            Line2D([0], [0], marker="o", color="w", markerfacecolor=c, markeredgecolor="black", markeredgewidth=0.6, markersize=11, label=disp)
            for _, disp, c in model_styles[5:]
        ]
        leg_ax.legend(handles=left_handles, loc="center left", bbox_to_anchor=(0.05, 0.45), frameon=False, fontsize=11.0, labelspacing=1.25, handletextpad=0.8)
        leg_ax.legend(handles=right_handles, loc="center left", bbox_to_anchor=(0.56, 0.50), frameon=False, fontsize=11.0, labelspacing=1.25, handletextpad=0.8)
        # Keep both legends visible on leg_ax
        leg1 = leg_ax.legend(handles=left_handles, loc="center left", bbox_to_anchor=(0.05, 0.45), frameon=False, fontsize=11.0, labelspacing=1.25, handletextpad=0.8)
        leg_ax.add_artist(leg1)
        leg_ax.legend(handles=right_handles, loc="center left", bbox_to_anchor=(0.56, 0.50), frameon=False, fontsize=11.0, labelspacing=1.25, handletextpad=0.8)

        fig.text(
            0.5,
            0.015,
            "Fig. 14. Performance comparison of ML models, design guidelines, and analytical model.",
            ha="center",
            fontsize=11.0,
            fontweight="bold",
        )
        out = os.path.join(plots_dir, "fig14_radar_comparison.png")
        plt.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
        plt.close()
        print(f"  ✓ Saved {os.path.basename(out)}")


def _draw_taylor_panel(ax, exp_sd: float, models_stats: list, colors: list, sub_lbl: str):
    """Draws a publication-grade quadrant polar Taylor Diagram matching Fig. 15."""
    max_sd = float(np.ceil(max(exp_sd * 1.45, max(s["SD"] for s in models_stats) * 1.2) / 4.0) * 4.0)
    ax.set_thetamin(0)
    ax.set_thetamax(90)
    ax.set_ylim(0, max_sd)

    rticks = list(range(0, int(max_sd) + 1, 4))
    ax.set_yticks(rticks)
    ax.set_yticklabels([str(t) for t in rticks], fontsize=9.0)

    r_ticks = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0]
    ax.set_xticks(np.arccos(r_ticks))
    ax.set_xticklabels([str(r) for r in r_ticks], fontsize=9.0)
    ax.grid(True, color="#cccccc", linewidth=0.6)

    # Red SD labels along left and bottom axes + R label along outer arc
    ax.text(0.5, -0.11, "SD", transform=ax.transAxes, ha="center", va="top", fontsize=10.5, fontweight="bold", color="#b71c1c")
    ax.text(-0.11, 0.5, "SD", transform=ax.transAxes, ha="right", va="center", rotation=90, fontsize=10.5, fontweight="bold", color="#b71c1c")
    ax.text(np.deg2rad(56), max_sd * 1.13, "R", ha="center", va="center", fontsize=11.0, fontweight="bold", color="black")

    # Purple dashed Reference SD arc & black star
    theta_arc = np.linspace(0, np.pi / 2, 240)
    ax.plot(theta_arc, np.full_like(theta_arc, exp_sd), color="#6a1b9a", linestyle="--", linewidth=1.3, zorder=3)
    ref_handle = Line2D([0], [0], marker="*", color="black", linestyle="None", markersize=9.5, label="Reference line")
    ax.plot(0.0, exp_sd, marker="*", markersize=11.5, color="black", linestyle="None", clip_on=False, zorder=8)

    # Solid dark-blue centered RMSE contour arcs around (exp_sd, 0)
    rs, ts = np.meshgrid(np.linspace(0, max_sd, 180), np.linspace(0, np.pi / 2, 180))
    rms_grid = np.sqrt(exp_sd ** 2 + rs ** 2 - 2 * exp_sd * rs * np.cos(ts))
    levels = list(range(4, int(max_sd) + 4, 4))
    cs = ax.contour(ts, rs, rms_grid, levels=levels, colors="#00008b", linestyles="solid", linewidths=1.2, zorder=2)
    ax.clabel(cs, inline=True, fontsize=8.5, fmt="%d")

    handles = [ref_handle]
    for idx, st in enumerate(models_stats):
        r_val = float(np.clip(st["R"], 0.0, 1.0))
        theta = np.arccos(r_val)
        c = colors[idx % len(colors)]
        ax.plot(theta, st["SD"], "o", markersize=7.5, color=c, markeredgecolor="black", markeredgewidth=0.5, zorder=7)
        handles.append(Line2D([0], [0], marker="o", color=c, linewidth=1.2, markersize=6.5, label=st["Model"]))

    leg = ax.legend(handles=handles, loc="upper right", bbox_to_anchor=(1.04, 1.04), fontsize=8.5, frameon=True, facecolor="white", edgecolor="#999999", handlelength=1.8)
    leg.get_frame().set_linewidth(0.7)
    ax.text(0.5, -0.20, sub_lbl, transform=ax.transAxes, ha="center", va="top", fontsize=11.5)


def plot_fig15_taylor_diagrams(exp_sd: float, table3_df: pd.DataFrame, table4_df: pd.DataFrame, plots_dir: str):
    """Generates Fig. 15: Two-Panel Taylor Plots (a) Analytical vs (b) ML Models."""
    with plt.rc_context(PAPER_RC):
        fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.4), subplot_kw={"projection": "polar"}, facecolor="white")

        an_stats = table4_df[["Model", "R", "SD"]].to_dict("records")
        ml_stats = table3_df[table3_df["Split"] == "All"][["Model", "R", "SD"]].to_dict("records")

        an_colors = ["#e60000", "#0000cc", "#007a33", "#d500f9", "#ffab00"]
        ml_colors = ["#e60000", "#0000cc", "#007a33", "#d500f9", "#ffab00", "#795548"]

        _draw_taylor_panel(axes[0], exp_sd, an_stats, an_colors, "(a)")
        _draw_taylor_panel(axes[1], exp_sd, ml_stats, ml_colors, "(b)")

        fig.subplots_adjust(left=0.06, right=0.97, top=0.91, bottom=0.22, wspace=0.28)
        fig.text(
            0.5,
            0.02,
            "Fig. 15. Taylor plot (a) design guidelines and analytical model, and (b) developed ML models.",
            ha="center",
            fontsize=11.0,
            fontweight="bold",
        )
        out = os.path.join(plots_dir, "fig15_taylor_plots.png")
        plt.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
        plt.close()
        print(f"  ✓ Saved {os.path.basename(out)}")


def plot_fig16_failure_mode_scatter(y_fn_true: np.ndarray, fn_preds: dict, plots_dir: str):
    """Generates Fig. 16: Scatter Plots of Predicted vs Experimental Failure Mode FN."""
    with plt.rc_context(PAPER_RC):
        fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.6), facecolor="white")
        axes_flat = axes.flatten()
        sub_letters = ["(a)", "(b)", "(c)", "(d)", "(e)", "(f)"]

        for ax, sub_lbl, (name, yp) in zip(axes_flat, sub_letters, fn_preds.items()):
            above = float(np.mean(yp > y_fn_true) * 100.0)
            on_line = float(np.mean(yp == y_fn_true) * 100.0)
            below = float(np.mean(yp < y_fn_true) * 100.0)

            ax.scatter(y_fn_true[yp > y_fn_true], yp[yp > y_fn_true], color="#ff1493", s=26, alpha=0.88, edgecolors="none", zorder=2, label=f"{above:05.2f}%")
            ax.scatter(y_fn_true[yp == y_fn_true], yp[yp == y_fn_true], color="#009e3c", s=30, alpha=0.92, edgecolors="none", zorder=3, label=f"{on_line:05.2f}%")
            ax.scatter(y_fn_true[yp < y_fn_true], yp[yp < y_fn_true], color="#7b68ee", s=26, alpha=0.88, edgecolors="none", zorder=2, label=f"{below:05.2f}%")
            ax.plot([0, 18], [0, 18], "k--", linewidth=0.9, zorder=4)

            ax.set_xlim(0, 18)
            ax.set_ylim(0, 18)
            ax.set_xticks(range(0, 19, 3))
            ax.set_yticks(range(0, 19, 3))
            ax.set_xlabel(r"$F_{N,exp}$", fontsize=10.5)
            ax.set_ylabel(r"$F_{N,pred}$", fontsize=10.5)
            leg = ax.legend(loc="upper left", fontsize=8.5, frameon=True, facecolor="white", edgecolor="#999999", handletextpad=0.3, borderpad=0.35, markerscale=1.1)
            leg.get_frame().set_linewidth(0.6)
            ax.grid(True, linestyle=":", linewidth=0.6, alpha=0.65)
            ax.text(0.5, -0.20, f"{sub_lbl} {name}", transform=ax.transAxes, ha="center", va="top", fontsize=11.0)

        fig.subplots_adjust(left=0.06, right=0.98, top=0.96, bottom=0.18, hspace=0.38, wspace=0.25)
        shared_handles = [
            Line2D([0], [0], marker="o", color="w", markerfacecolor="#ff1493", markersize=8.5, label="Above best-fitted line"),
            Line2D([0], [0], marker="o", color="w", markerfacecolor="#009e3c", markersize=8.5, label="Exact match (on line)"),
            Line2D([0], [0], marker="o", color="w", markerfacecolor="#7b68ee", markersize=8.5, label="Below best-fitted line"),
        ]
        fig.legend(handles=shared_handles, loc="lower center", bbox_to_anchor=(0.5, 0.055), ncol=3, frameon=False, fontsize=10.0)
        fig.text(
            0.5,
            0.015,
            "Fig. 16. Scatter plot of bond failures (a) LR, (b) DT, (c) GBT, (d) RF, (e) XGB, and (f) ANN.",
            ha="center",
            fontsize=11.0,
            fontweight="bold",
        )
        out = os.path.join(plots_dir, "fig16_failure_mode_scatter.png")
        plt.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
        plt.close()
        print(f"  ✓ Saved {os.path.basename(out)}")


def _beeswarm_offsets(x_vals: np.ndarray, nbins: int = 80, row_height: float = 0.36) -> np.ndarray:
    """Computes symmetric vertical beeswarm offsets matching SHAP summary_plot."""
    x_min, x_max = float(x_vals.min()), float(x_vals.max())
    if abs(x_max - x_min) < 1e-9:
        return np.zeros_like(x_vals)
    bins = np.linspace(x_min, x_max, nbins + 1)
    bin_ids = np.clip(np.digitize(x_vals, bins) - 1, 0, nbins - 1)
    y_offsets = np.zeros_like(x_vals, dtype=float)
    max_count = max(int(np.bincount(bin_ids).max()), 1)
    step = row_height / max(max_count / 2.0, 1.0)
    for b in range(nbins):
        idxs = np.where(bin_ids == b)[0]
        if len(idxs) <= 1:
            continue
        # Alternate +1, -1, +2, -2... centered on 0
        for rank, idx in enumerate(idxs):
            if rank == 0:
                y_offsets[idx] = 0.0
            else:
                sign = 1.0 if rank % 2 == 1 else -1.0
                layer = (rank + 1) // 2
                y_offsets[idx] = sign * min(layer * step, row_height)
    return y_offsets


def plot_fig17_shap_analysis(xgb_model, X_data: pd.DataFrame, plots_dir: str):
    """Generates Fig. 17: Authentic TreeSHAP Beeswarm Summary & Mean |SHAP| Importance Bar Plot."""
    dmat = xgb.DMatrix(X_data)
    contribs = xgb_model.get_booster().predict(dmat, pred_contribs=True)
    shap_vals = contribs[:, :-1]

    mean_abs_shap = np.mean(np.abs(shap_vals), axis=0)
    order = np.argsort(mean_abs_shap)  # Ascending so top feature is at top
    ordered_labels = [FEATURE_MATH_LABELS[FEATURE_COLUMNS[i]] for i in order]

    shap_cmap = LinearSegmentedColormap.from_list("shap_classic", ["#008bfb", "#7b3ec9", "#ff0051"])

    with plt.rc_context(PAPER_RC):
        fig, (ax1, ax2) = plt.subplots(
            1, 2, figsize=(13.5, 5.2), gridspec_kw={"width_ratios": [1.32, 1.0]}, facecolor="white"
        )

        # (a) Beeswarm SHAP Summary Plot
        for pos, feat_idx in enumerate(order):
            ax1.axhline(pos, color="#e0e0e0", linewidth=0.7, zorder=0)
            sv = shap_vals[:, feat_idx]
            fv = X_data.iloc[:, feat_idx].values.astype(float)
            fv_norm = (fv - fv.min()) / max(fv.max() - fv.min(), 1e-9)
            y_off = _beeswarm_offsets(sv, nbins=85, row_height=0.35)
            sc = ax1.scatter(sv, np.full_like(sv, pos) + y_off, c=fv_norm, cmap=shap_cmap, s=14, alpha=0.88, edgecolors="none", zorder=2)

        ax1.axvline(0.0, color="#666666", linewidth=0.9, zorder=1)
        ax1.set_yticks(range(len(ordered_labels)))
        ax1.set_yticklabels(ordered_labels, fontsize=11.5)
        ax1.set_xlabel("SHAP value (impact on model output)", fontsize=10.5)
        for spine in ["top", "right", "left"]:
            ax1.spines[spine].set_visible(False)
        ax1.tick_params(axis="y", length=0)

        cbar = plt.colorbar(sc, ax=ax1, ticks=[0, 1], aspect=32, pad=0.02)
        cbar.ax.set_yticklabels(["Low", "High"], fontsize=9.5)
        cbar.set_label("Feature value", fontsize=10.5, labelpad=-10)
        cbar.outline.set_visible(False)

        # (b) Mean |SHAP value| Horizontal Bar Chart
        ax2.barh(range(len(ordered_labels)), mean_abs_shap[order], color="#008bfb", edgecolor="none", height=0.68)
        ax2.set_yticks(range(len(ordered_labels)))
        ax2.set_yticklabels(ordered_labels, fontsize=11.5)
        ax2.set_xlabel("mean(|SHAP value|) (average impact on model output magnitude)", fontsize=10.0)
        for spine in ["top", "right"]:
            ax2.spines[spine].set_visible(False)
        ax2.tick_params(axis="y", length=0)

        fig.subplots_adjust(left=0.06, right=0.98, top=0.95, bottom=0.20, wspace=0.22)
        fig.text(
            0.5,
            0.03,
            "Fig. 17. Feature importance of the bond strength (XGBoost TreeSHAP).",
            ha="center",
            fontsize=11.0,
            fontweight="bold",
        )
        out = os.path.join(plots_dir, "fig17_shap_analysis.png")
        plt.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
        plt.close()
        print(f"  ✓ Saved {os.path.basename(out)}")


def plot_fig18_pdp_plots(xgb_model, X_data: pd.DataFrame, plots_dir: str):
    """Generates Fig. 18: 3x3 Partial Dependence Plots (PDP + ICE + Bottom Data Density Bars)."""
    X_float = X_data.astype(float)
    pdp_results = {}
    y_min_global, y_max_global = np.inf, -np.inf

    for col in FEATURE_COLUMNS:
        res = partial_dependence(
            xgb_model, X_float, features=[col], kind="both", percentiles=(0.0, 1.0), grid_resolution=40
        )
        ice_lines = res["individual"][0]
        pdp_avg = res["average"][0]
        pdp_results[col] = (res["grid_values"][0], ice_lines, pdp_avg)
        y_min_global = min(y_min_global, float(ice_lines.min()))
        y_max_global = max(y_max_global, float(ice_lines.max()))

    y_lo = max(0.0, np.floor(y_min_global / 10.0) * 10.0)
    y_hi = np.ceil(y_max_global / 10.0) * 10.0 + 5.0
    hist_max_height = (y_hi - y_lo) * 0.13

    with plt.rc_context(PAPER_RC):
        fig, axes = plt.subplots(3, 3, figsize=(13.5, 11.2), facecolor="white")
        axes_flat = axes.flatten()

        for ax, col in zip(axes_flat, FEATURE_COLUMNS):
            grid_vals, ice_lines, pdp_avg = pdp_results[col]
            col_vals = X_float[col].values

            # Data density bars along bottom axis matching Fig. 18
            if col in ("FRP_BT", "FRP_ST"):
                uniq, cnts = np.unique(col_vals, return_counts=True)
                heights = (cnts / max(cnts.max(), 1)) * hist_max_height
                bar_w = 0.08 if col == "FRP_BT" else 0.18
                ax.bar(uniq, heights, width=bar_w, bottom=y_lo, color="#d0d0d0", edgecolor="none", zorder=1)
            else:
                hist_cnts, bin_edges = np.histogram(col_vals, bins=24)
                centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
                widths = (bin_edges[1] - bin_edges[0]) * 0.85
                heights = (hist_cnts / max(hist_cnts.max(), 1)) * hist_max_height
                ax.bar(centers, heights, width=widths, bottom=y_lo, color="#d5d5d5", edgecolor="none", zorder=1)

            # ICE curves + Average PDP
            for row_idx in range(0, len(ice_lines), 3):
                ax.plot(grid_vals, ice_lines[row_idx], color="#5b9bd5", alpha=0.22, linewidth=0.55, zorder=2)
            ax.plot(grid_vals, pdp_avg, color="#0b5394", linewidth=2.0, zorder=4)

            ax.set_ylim(y_lo, y_hi)
            ax.set_ylabel(r"$P_u$ (kN)", fontsize=10.0)
            for spine in ["top", "right"]:
                ax.spines[spine].set_visible(False)
            ax.text(0.5, -0.18, FEATURE_UNITS_LABELS[col], transform=ax.transAxes, ha="center", va="top", fontsize=10.5)

        fig.subplots_adjust(left=0.06, right=0.98, top=0.96, bottom=0.09, hspace=0.38, wspace=0.26)
        fig.text(
            0.5,
            0.015,
            "Fig. 18. Partial dependence plot of the bond strength.",
            ha="center",
            fontsize=11.0,
            fontweight="bold",
        )
        out = os.path.join(plots_dir, "fig18_pdp_plots.png")
        plt.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
        plt.close()
        print(f"  ✓ Saved {os.path.basename(out)}")


def generate_specimen_schematic(plots_dir: str):
    """Generates clean engineering schematic of the NSM FRP-to-concrete joint (Fig. 19 visual)."""
    with plt.rc_context(PAPER_RC):
        fig, ax = plt.subplots(figsize=(10, 4.8), facecolor="white")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 5)
        ax.axis("off")

        concrete = patches.Rectangle((1.2, 0.6), 4.0, 2.8, linewidth=1.8, edgecolor="#424242", facecolor="#e0e0e0")
        ax.add_patch(concrete)
        ax.text(3.2, 0.85, r"Concrete Block ($f'_c$)", ha="center", fontsize=10, fontweight="bold", color="#212121")

        epoxy = patches.Rectangle((1.2, 2.3), 2.8, 0.8, linewidth=1.2, edgecolor="#880e4f", facecolor="#f8bbd0", alpha=0.85)
        ax.add_patch(epoxy)
        ax.text(2.6, 2.05, r"Epoxy Groove ($W_g \times D_g$)", ha="center", fontsize=9, fontweight="bold", color="#880e4f")

        frp_rod = patches.Rectangle((1.2, 2.58), 5.6, 0.24, linewidth=1.5, edgecolor="#1b5e20", facecolor="#4caf50")
        ax.add_patch(frp_rod)
        ax.text(5.32, 3.05, r"FRP Bar ($D_f, E_f, f_f$)", ha="left", fontsize=9.5, fontweight="bold", color="#1b5e20")

        ax.annotate("", xy=(1.2, 3.65), xytext=(4.0, 3.65), arrowprops=dict(arrowstyle="<->", color="blue", lw=1.6))
        ax.text(2.6, 3.8, r"Bonded Length ($L_b$)", ha="center", fontsize=10, fontweight="bold", color="blue")

        ax.annotate("", xy=(9.0, 2.7), xytext=(6.8, 2.7), arrowprops=dict(arrowstyle="->", color="#d50000", lw=3.0))
        ax.text(7.1, 3.05, r"Pull-out Load $P_u$ (kN)", ha="left", fontsize=10.5, fontweight="bold", color="#d50000")

        info_text = (
            "9 Dependent Input Parameters:\n"
            "1. Concrete Strength (f'c, MPa)\n"
            "2. Bonded Length (Lb, mm)\n"
            "3. FRP Bar Diameter (Df, mm)\n"
            "4. Elastic Modulus (Ef, GPa)\n"
            "5. Tensile Strength (ff, MPa)\n"
            "6. Groove Width (Wg, mm)\n"
            "7. Groove Depth (Dg, mm)\n"
            "8. FRP Bar Type (Basalt/Carbon/Glass)\n"
            "9. Bar Surface Type (1 to 7)"
        )
        ax.text(6.6, 0.55, info_text, fontsize=8.5, va="bottom", bbox=dict(boxstyle="round,pad=0.5", facecolor="#e3f2fd", edgecolor="#1565c0"))
        ax.set_title("Near-Surface Mounted (NSM) FRP Rod-to-Concrete Bond Specimen Schematic", fontsize=12, fontweight="bold")

        out = os.path.join(plots_dir, "fig19_nsm_specimen_schematic.png")
        plt.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
        plt.close()
        print(f"  ✓ Saved {os.path.basename(out)}")


def plot_fig20_table_s3_study_breakdown(df: pd.DataFrame, study_metrics: list, plots_dir: str):
    """Generates Fig. 20: Table S3 Per-Study Specimen Range & XGBoost Error Breakdown ([21]-[40])."""
    if not study_metrics:
        return
    sm_df = pd.DataFrame(study_metrics)
    labels = [f"{r} {s.split('(')[0].strip()}" for r, s in zip(sm_df["Ref_ID"], sm_df["Study"])]
    y_pos = np.arange(len(sm_df))

    with plt.rc_context(PAPER_RC):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 7.5), sharey=True, facecolor="white")

        for i, row in sm_df.iterrows():
            ax1.plot([row["Exp_Pu_Min"], row["Exp_Pu_Max"]], [i, i], color="#90caf9", linewidth=6, alpha=0.8, solid_capstyle="round")
        ax1.scatter(sm_df["Exp_Pu_Mean"], y_pos, color="#0d47a1", s=45, zorder=3, label="Experimental Mean Pu")
        ax1.scatter(sm_df["XGB_Pred_Mean"], y_pos, color="#ff6d00", marker="x", s=55, linewidths=2, zorder=4, label="XGBoost Predicted Mean Pu")
        ax1.set_yticks(y_pos)
        ax1.set_yticklabels([f"{lbl} (n={n})" for lbl, n in zip(labels, sm_df["N_total"])], fontsize=8.5, fontweight="bold")
        ax1.invert_yaxis()
        ax1.set_xlabel(r"Pull-out Bond Strength $P_u$ (kN)", fontsize=10.5)
        ax1.set_title("(a) Table S3 Experimental Pu Ranges & Mean Parity", fontsize=11, fontweight="bold")
        ax1.legend(loc="lower right", fontsize=8.5)
        ax1.grid(True, axis="x", linestyle="--", alpha=0.4)

        bar_h = 0.36
        ax2.barh(y_pos - bar_h / 2, sm_df["XGB_MAE"], height=bar_h, color="#00a86b", edgecolor="black", linewidth=0.6, label="XGBoost MAE (kN)")
        ax2.barh(y_pos + bar_h / 2, sm_df["XGB_RMSE"], height=bar_h, color="#5c6bc0", edgecolor="black", linewidth=0.6, label="XGBoost RMSE (kN)")
        ax2.set_xlabel("Error (kN)", fontsize=10.5)
        ax2.set_title("(b) Per-Study XGBoost Prediction Error ([21]–[40])", fontsize=11, fontweight="bold")
        ax2.legend(loc="lower right", fontsize=8.5)
        ax2.grid(True, axis="x", linestyle="--", alpha=0.4)

        plt.suptitle("Fig. 20: Table S3 Source Study Coverage & Per-Study XGBoost Accuracy ([21]–[40], N = 416)", fontsize=13, fontweight="bold", y=0.99)
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        out = os.path.join(plots_dir, "fig20_table_s3_study_breakdown.png")
        plt.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
        plt.close()
        print(f"  ✓ Saved {os.path.basename(out)}")


def generate_all_diagrams(summary: dict, splits: dict, ml_all_preds: dict, analytical_all_preds: dict, ml_fn_all_preds: dict):
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    models_dir = os.path.join(base_dir, "models")
    plots_dir = os.path.join(base_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    df = splits["df"]
    y_pu_all = df["Pu_kN"].values
    y_fn_all = df["FN"].values

    table3_df = pd.DataFrame(summary["table3_ml"])
    table4_df = pd.DataFrame(summary["table4_analytical"])
    xgb_model = joblib.load(os.path.join(models_dir, "pu_XGB.joblib"))

    print("\n🎨 Generating All Paper-Style Diagrams...")
    plot_fig1_variable_distributions(df, plots_dir)
    plot_fig2_categorical_contributions(df, plots_dir)
    plot_diagnostic_grids(y_pu_all, ml_all_preds, analytical_all_preds, plots_dir)
    plot_fig14_radar_comparison(table3_df, table4_df, plots_dir)
    plot_fig15_taylor_diagrams(summary["experimental_pu_sd"], table3_df, table4_df, plots_dir)
    plot_fig16_failure_mode_scatter(y_fn_all, ml_fn_all_preds, plots_dir)
    plot_fig17_shap_analysis(xgb_model, df[FEATURE_COLUMNS], plots_dir)
    plot_fig18_pdp_plots(xgb_model, df[FEATURE_COLUMNS], plots_dir)
    generate_specimen_schematic(plots_dir)
    plot_fig20_table_s3_study_breakdown(df, summary.get("table_s3_study_metrics", []), plots_dir)
    print("🎨 All diagrams successfully created!\n")
