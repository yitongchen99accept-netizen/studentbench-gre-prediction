#!/usr/bin/env python3
"""Export publication figures only from completed, audited real-data analyses.

Python/matplotlib draws every panel and export. Statistical source data and figure
QA accompany each figure; no example or simulated data are generated here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import struct
from datetime import datetime, timezone
from pathlib import Path

_mpl_cache = Path(__file__).resolve().parents[1] / ".runtime" / "matplotlib"
_mpl_cache.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_mpl_cache))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager, ticker
import numpy as np
import pandas as pd

MODELS = ("M0_baseline", "M1_behavior", "M2_student_text", "M3_sequence")
LABELS = {"M0_baseline": "M0  Baseline", "M1_behavior": "M1  Behavior",
          "M2_student_text": "M2  Student text", "M3_sequence": "M3  Sequence"}
COLORS = ("0.08", "0.38", "0.62", "0.18")
MARKERS = ("s", "o", "^", "D")
LINES = ("--", "-.", ":", "-")
WINDOWS = (5, 10, 20, 30)
WIDTH_MM = 183
DPI = 600
DRAWS = 2000


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def style():
    font_files = [Path("C:/Windows/Fonts") / name for name in ("times.ttf", "timesbd.ttf", "timesi.ttf", "timesbi.ttf")]
    for path in font_files:
        if path.exists():
            font_manager.fontManager.addfont(str(path))
    try:
        resolved = font_manager.findfont("Times New Roman", fallback_to_default=False)
        family = "Times New Roman"
    except ValueError:
        resolved = font_manager.findfont("DejaVu Serif")
        family = "DejaVu Serif"
    matplotlib.rcParams.update({
        "font.family": family, "font.size": 8, "axes.labelsize": 9,
        "axes.titlesize": 9, "axes.titleweight": "normal", "xtick.labelsize": 8,
        "ytick.labelsize": 8, "legend.fontsize": 8, "legend.frameon": False,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.7,
        "xtick.major.width": 0.7, "ytick.major.width": 0.7, "lines.linewidth": 1.05,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "savefig.facecolor": "white", "figure.facecolor": "white",
        "axes.unicode_minus": True,
    })
    return {"requested_family": "Times New Roman", "resolved_family": family,
            "resolved_regular_file": str(resolved), "fallback_used": family != "Times New Roman"}


def bootstrap(values, indices):
    values = np.asarray(values, dtype=float)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("A bootstrap requires finite, nonempty observations")
    means = values[indices].mean(axis=1)
    return float(values.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def wilson(successes, n):
    z = 1.959963984540054
    p = successes / n
    denominator = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return center - half, center + half


def source_data(frame, output, stem):
    path = output / f"SourceData_{stem}.csv"
    frame.to_csv(path, index=False)
    return path


def panel(ax, letter, title=None):
    ax.text(-0.07, 1.045, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")
    if title:
        ax.set_title(title, pad=10)


def export(fig, output, stem, height_mm, qa):
    fig.set_size_inches(WIDTH_MM / 25.4, height_mm / 25.4)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    canvas_width, canvas_height = fig.canvas.get_width_height()
    out_of_canvas = []
    for artist in fig.findobj(matplotlib.text.Text):
        if not artist.get_visible() or not artist.get_text():
            continue
        bounds = artist.get_window_extent(renderer)
        if bounds.width and bounds.height and (bounds.x0 < -1 or bounds.y0 < -1 or bounds.x1 > canvas_width + 1 or bounds.y1 > canvas_height + 1):
            out_of_canvas.append(artist.get_text())
    records = {}
    for ext in ("pdf", "svg", "png"):
        path = output / f"{stem}.{ext}"
        fig.savefig(path, dpi=DPI, facecolor="white")
        records[ext] = {"file": path.name, "sha256": sha256(path), "bytes": path.stat().st_size}
    png = (output / f"{stem}.png").read_bytes()
    pixels = struct.unpack(">II", png[16:24])
    svg = (output / f"{stem}.svg").read_text(encoding="utf-8")
    pdf = (output / f"{stem}.pdf").read_bytes()
    box = re.search(rb"/MediaBox\s*\[\s*([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*\]", pdf)
    media_box = [float(x) for x in box.groups()] if box else None
    pdf_width_mm = (media_box[2] - media_box[0]) / 72 * 25.4 if media_box else None
    entry = {"stem": stem, "width_mm": WIDTH_MM, "height_mm": height_mm,
             "png_dpi": DPI, "png_pixels": list(pixels), "editable_svg_text": "<text" in svg,
             "pdf_truetype_font_embedded": b"/FontFile2" in pdf,
             "pdf_media_box_points": media_box, "pdf_width_mm_verified": pdf_width_mm,
             "out_of_canvas_text": out_of_canvas, "exports": records,
             "automated_pass": not out_of_canvas and "<text" in svg and b"/FontFile2" in pdf
                 and pdf_width_mm is not None and abs(pdf_width_mm - WIDTH_MM) < 0.01}
    prior=qa.get("prior_visual_reviews",{}).get(stem,{})
    entry["visual_inspection_status"]="passed" if prior.get("status")=="passed" and prior.get("png_sha256")==records["png"]["sha256"] else "pending"
    if entry["visual_inspection_status"]=="passed":
        entry["visual_inspection_note"]="Previous direct PNG review remains applicable: exported PNG SHA-256 is identical."
    qa["figures"].append(entry)
    plt.close(fig)


def fixed_mae_data(pred, metrics, seed):
    fixed = pred[pred.validation.eq("fixed_holdout")]
    # Preserve analysis output order and int32 resampling, matching statistical tables.
    ids = fixed.student_id.drop_duplicates().tolist()
    indices = np.random.default_rng(seed).integers(0, len(ids), size=(DRAWS, len(ids)), dtype=np.int32)
    rows = []
    for model in MODELS:
        for window in WINDOWS:
            group = fixed[fixed.model.eq(model) & fixed.window_minutes.eq(window)].set_index("student_id").reindex(ids)
            if group.predicted_posttest.isna().any() or len(group) != len(ids):
                raise ValueError("Unpaired fixed-holdout predictions")
            error = np.abs(group.actual_posttest - group.predicted_posttest).to_numpy()
            estimate, low, high = bootstrap(error, indices)
            recorded = metrics[metrics.validation.eq("fixed_holdout") & metrics.model.eq(model) & metrics.window_minutes.eq(window)]
            if len(recorded) != 1 or not np.isclose(recorded.mae.iloc[0], estimate, atol=1e-12):
                raise ValueError("Prediction-derived MAE differs from model metrics")
            rows.append({"window_minutes": window, "model": model, "n": len(ids), "mae": estimate,
                         "mae_ci_low": low, "mae_ci_high": high, "bootstrap_draws": DRAWS,
                         "ci_method": "paired session percentile bootstrap; fitted models fixed"})
    return pd.DataFrame(rows)


def figure_one(data, output, qa):
    stem = "Figure_1_Early_MAE"
    source_data(data, output, stem)
    fig, ax = plt.subplots()
    fig.subplots_adjust(left=0.115, right=0.97, bottom=0.17, top=0.79)
    for i, model in enumerate(MODELS):
        sub = data[data.model.eq(model)].sort_values("window_minutes")
        x = sub.window_minutes.to_numpy() + (i - 1.5) * 0.22
        ax.errorbar(x, sub.mae, yerr=np.vstack([sub.mae - sub.mae_ci_low, sub.mae_ci_high - sub.mae]),
                    color=COLORS[i], marker=MARKERS[i], linestyle=LINES[i], capsize=2.4,
                    markersize=4.2, label=LABELS[model])
    ax.set_xticks(WINDOWS)
    ax.set_xlim(3.5, 31.5)
    ax.set_xlabel("Elapsed tutoring time (minutes)", labelpad=8)
    ax.set_ylabel("Test mean absolute error (score points)", labelpad=8)
    ax.yaxis.set_major_locator(ticker.MaxNLocator(5))
    ax.grid(axis="y", color="0.9", linewidth=0.5)
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.54, 0.97), ncols=2,
               columnspacing=2.2, handlelength=3)
    ax.text(0.99, 0.98, f"Same held-out sessions: n = {int(data.n.iloc[0])}",
            transform=ax.transAxes, ha="right", va="top", fontsize=8)
    export(fig, output, stem, 102, qa)


def figure_two(comparisons, output, qa):
    rows = []
    pairs = list(zip(MODELS[1:], MODELS[:-1]))
    for model, reference in pairs:
        rows.append(comparisons[comparisons.model.eq(model) & comparisons.reference_model.eq(reference)])
    data = pd.concat(rows, ignore_index=True)
    if len(data) != 12:
        raise ValueError("Expected 12 consecutive feature-block comparisons")
    stem = "Figure_2_Incremental_Value"
    source_data(data, output, stem)
    fig, axes = plt.subplots(1, 3, sharex=True, sharey=True)
    fig.subplots_adjust(left=0.105, right=0.975, bottom=0.22, top=0.79, wspace=0.23)
    limits = [data.paired_boot_ci_low.min() - 0.025, data.paired_boot_ci_high.max() + 0.025]
    for i, ((model, reference), ax) in enumerate(zip(pairs, axes)):
        sub = data[data.model.eq(model) & data.reference_model.eq(reference)].sort_values("window_minutes")
        ax.axhline(0, color="0.25", linewidth=0.7, linestyle="--")
        ax.errorbar(sub.window_minutes, sub.mae_difference,
                    yerr=np.vstack([sub.mae_difference - sub.paired_boot_ci_low, sub.paired_boot_ci_high - sub.mae_difference]),
                    color="0.1", marker=MARKERS[i+1], linestyle="-", markersize=4, capsize=2.7)
        ax.set_xticks(WINDOWS)
        ax.set_ylim(limits)
        ax.set_xlabel("Tutoring time (min)", labelpad=7)
        panel(ax, "abc"[i], ["M1 − M0: behavior", "M2 − M1: student text", "M3 − M2: sequence"][i])
    axes[0].set_ylabel("Change in test MAE (score points)", labelpad=8)
    fig.text(0.54, 0.93, "Negative change indicates improved prediction", ha="center", fontsize=9)
    export(fig, output, stem, 95, qa)


def logo_mae_data(pred, seed):
    logo = pred[pred.validation.str.startswith("leave_out__") & pred.window_minutes.eq(30)]
    presets = sorted(logo.ai_model_preset_id.unique())
    if len(presets) != 14:
        raise ValueError("The full 14-preset leave-out study is required")
    rows = []
    for instrument in ("gre_quant", "gre_verbal"):
        for preset in presets:
            base = logo[logo.instrument_id.eq(instrument) & logo.ai_model_preset_id.eq(preset)]
            ids = base.student_id.drop_duplicates().tolist()
            indices = np.random.default_rng(seed).integers(0, len(ids), size=(DRAWS, len(ids)), dtype=np.int32) if ids else None
            for model in MODELS:
                sub = base[base.model.eq(model)].set_index("student_id").reindex(ids)
                if len(ids):
                    estimate, low, high = bootstrap(np.abs(sub.actual_posttest - sub.predicted_posttest), indices)
                else:
                    estimate = low = high = math.nan
                rows.append({"instrument_id": instrument, "ai_model_preset_id": preset, "model": model,
                             "window_minutes": 30, "n": len(ids), "mae": estimate, "mae_ci_low": low,
                             "mae_ci_high": high, "plotted": model in (MODELS[0], MODELS[3]),
                             "bootstrap_draws": DRAWS, "structurally_absent": not bool(ids)})
    return pd.DataFrame(rows)


def figure_three(data, output, qa):
    stem = "Figure_3_Cross_Model_Generalization"
    source_data(data, output, stem)
    presets = sorted(data.ai_model_preset_id.unique())
    fig, axes = plt.subplots(1, 2, sharex=True, sharey=True)
    fig.subplots_adjust(left=0.285, right=0.98, bottom=0.105, top=0.88, wspace=0.18)
    xmax = float(data.mae_ci_high.max()) + 1.1
    for col, (instrument, title) in enumerate((("gre_quant", "GRE Quant"), ("gre_verbal", "GRE Verbal"))):
        ax = axes[col]
        for i, model in ((0, MODELS[0]), (3, MODELS[3])):
            sub = data[data.instrument_id.eq(instrument) & data.model.eq(model)].set_index("ai_model_preset_id").reindex(presets)
            ok = sub.n.gt(0).to_numpy()
            y = np.arange(len(presets))[ok] + (-0.14 if i == 0 else 0.14)
            means = sub.mae.to_numpy()[ok]
            ax.errorbar(means, y, xerr=np.vstack([means-sub.mae_ci_low.to_numpy()[ok], sub.mae_ci_high.to_numpy()[ok]-means]),
                        color=COLORS[i], marker=MARKERS[i], linestyle="none", capsize=1.8, markersize=3.7,
                        label=LABELS[model])
        base = data[data.instrument_id.eq(instrument) & data.model.eq(MODELS[0])].set_index("ai_model_preset_id")
        for y, preset in enumerate(presets):
            n = int(base.loc[preset, "n"])
            if n:
                ax.text(0.98, y, f"{n}", transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=7, color="0.4")
            else:
                ax.text(0.52, y, "Not observed", transform=ax.get_yaxis_transform(), ha="center", va="center", fontsize=7, color="0.5")
        ax.text(0.98, 1.01, "n", transform=ax.transAxes, ha="right", color="0.4", fontsize=7)
        ax.set_xlim(0, xmax)
        ax.set_xticks(np.arange(0, math.ceil(xmax)+1, 2))
        ax.set_xlabel("MAE (score points)", labelpad=7)
        ax.set_yticks(np.arange(len(presets)), presets, fontsize=7.5)
        ax.set_ylim(len(presets)-0.5, -0.5)
        ax.grid(axis="x", color="0.9", linewidth=0.5)
        panel(ax, "ab"[col], title)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.64, 0.985), ncols=2,
               handlelength=1.3, columnspacing=2)
    export(fig, output, stem, 161, qa)


def coverage_data(pred):
    pred = pred.copy()
    pred["validation_group"] = np.where(pred.validation.eq("fixed_holdout"), "Fixed holdout", "Pooled leave-preset-out")
    rows = []
    for (validation, window, model), group in pred.groupby(["validation_group", "window_minutes", "model"], sort=True):
        if group.student_id.duplicated().any():
            raise ValueError("Duplicate session within coverage group")
        covered = (group.actual_posttest.ge(group.conformal_lower) & group.actual_posttest.le(group.conformal_upper))
        count, n = int(covered.sum()), len(group)
        low, high = wilson(count, n)
        rows.append({"validation_group": validation, "window_minutes": window, "model": model, "n": n,
                     "covered": count, "coverage_90": count/n, "coverage_ci_low": low, "coverage_ci_high": high,
                     "mean_interval_width": float((group.conformal_upper-group.conformal_lower).mean()),
                     "ci_method": "Wilson 95%; descriptive conditional on fitted models"})
    return pd.DataFrame(rows)


def figure_four(data, output, qa):
    stem = "Figure_4_Interval_Coverage"
    source_data(data, output, stem)
    fig, axes = plt.subplots(2, 2, sharex=True, sharey=True)
    fig.subplots_adjust(left=0.1, right=0.98, bottom=0.14, top=0.84, hspace=0.44, wspace=0.23)
    ymin = min(0.80, max(0, math.floor((data.coverage_ci_low.min()-0.02)*20)/20))
    for i, model in enumerate(MODELS):
        ax = axes.flat[i]
        for j, validation in enumerate(("Fixed holdout", "Pooled leave-preset-out")):
            sub = data[data.model.eq(model) & data.validation_group.eq(validation)].sort_values("window_minutes")
            ax.errorbar(sub.window_minutes.to_numpy()+(j-0.5)*0.24, sub.coverage_90,
                        yerr=np.vstack([sub.coverage_90-sub.coverage_ci_low, sub.coverage_ci_high-sub.coverage_90]),
                        color=("0.1", "0.55")[j], marker=("o", "s")[j], linestyle=("-", "--")[j],
                        markersize=3.7, capsize=2, label=f"{validation} (n = {int(sub.n.iloc[0])})")
        ax.axhline(0.9, color="0.25", linestyle=":", linewidth=0.9)
        ax.set_ylim(ymin, 1.0)
        ax.set_xticks(WINDOWS)
        ax.yaxis.set_major_formatter(ticker.PercentFormatter(xmax=1, decimals=0))
        panel(ax, "abcd"[i], LABELS[model])
        if i >= 2:
            ax.set_xlabel("Tutoring time (min)", labelpad=6)
        if i % 2 == 0:
            ax.set_ylabel("Empirical coverage", labelpad=6)
    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.55, 0.985),
               ncols=2, columnspacing=1.8)
    export(fig, output, stem, 123, qa)


def supplementary_diagnostics(pred, output, qa, seed):
    data = pred[pred.window_minutes.eq(30) & pred.model.isin((MODELS[0], MODELS[3]))].copy()
    data["validation_group"] = np.where(data.validation.eq("fixed_holdout"), "Fixed holdout", "Pooled leave-preset-out")
    stem = "Figure_S1_Error_Distribution"
    hist_rows = []
    fig, axes = plt.subplots(1, 2, sharex=True, sharey=True)
    fig.subplots_adjust(left=0.1, right=0.975, bottom=0.22, top=0.78, wspace=0.2)
    bins = np.arange(-27, 28, 1)
    for j, validation in enumerate(("Fixed holdout", "Pooled leave-preset-out")):
        ax = axes[j]
        for i in (0, 3):
            sub = data[data.validation_group.eq(validation) & data.model.eq(MODELS[i])]
            residuals = (sub.predicted_posttest-sub.actual_posttest).to_numpy()
            counts, edges = np.histogram(residuals, bins=bins)
            density = counts/len(sub)/np.diff(edges)
            ax.stairs(density, edges, color=COLORS[i], linestyle=LINES[i], linewidth=1.2, label=LABELS[MODELS[i]])
            hist_rows.extend({"validation_group": validation, "model": MODELS[i], "n": len(sub),
                              "bin_left": a, "bin_right": b, "count": int(c), "density": d}
                             for a,b,c,d in zip(edges[:-1],edges[1:],counts,density))
        ax.axvline(0, linestyle=":", color="0.4", linewidth=0.8)
        ax.set_xlim(-27, 27)
        ax.set_xticks([-20, -10, 0, 10, 20])
        ax.set_xlabel("Predicted − observed posttest (points)", labelpad=6)
        panel(ax, "ab"[j], validation)
    axes[0].set_ylabel("Probability density")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.54, 0.99), ncols=2)
    source_data(pd.DataFrame(hist_rows), output, stem)
    export(fig, output, stem, 91, qa)

    stem = "Figure_S2_Predicted_Observed_Diagnostics"
    curve_rows = []
    fig, axes = plt.subplots(1, 2, sharex=True, sharey=True)
    fig.subplots_adjust(left=0.105, right=0.975, bottom=0.2, top=0.79, wspace=0.21)
    for j, validation in enumerate(("Fixed holdout", "Pooled leave-preset-out")):
        ax = axes[j]
        for i in (0, 3):
            sub = data[data.validation_group.eq(validation) & data.model.eq(MODELS[i])].copy()
            sub["diagnostic_bin"] = pd.qcut(sub.predicted_posttest, 10, labels=False, duplicates="drop")
            rows = []
            for bin_no, group in sub.groupby("diagnostic_bin"):
                values = group.actual_posttest.to_numpy()
                indices = np.random.default_rng(seed).integers(0,len(values),size=(DRAWS,len(values)),dtype=np.int32)
                center, low, high = bootstrap(values, indices)
                rows.append({"validation_group": validation, "model": MODELS[i], "bin": int(bin_no),
                             "n": len(group), "mean_prediction": float(group.predicted_posttest.mean()),
                             "mean_observed": center, "observed_ci_low": low, "observed_ci_high": high})
            curve_rows.extend(rows)
            curve = pd.DataFrame(rows)
            ax.errorbar(curve.mean_prediction, curve.mean_observed,
                        yerr=np.vstack([curve.mean_observed-curve.observed_ci_low,curve.observed_ci_high-curve.mean_observed]),
                        color=COLORS[i], marker=MARKERS[i], linestyle=LINES[i], markersize=3, capsize=1.8,
                        label=LABELS[MODELS[i]])
        ax.plot([0,27],[0,27],color="0.65",linestyle=":",linewidth=0.8,zorder=0)
        ax.set_xlim(0,27)
        ax.set_ylim(0,27)
        ax.set_xticks([0,5,10,15,20,25])
        ax.set_xlabel("Mean predicted posttest (points)",labelpad=6)
        panel(ax,"ab"[j],validation)
    axes[0].set_ylabel("Mean observed posttest (points)")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="upper center",bbox_to_anchor=(0.54,0.99),ncols=2)
    source_data(pd.DataFrame(curve_rows),output,stem)
    export(fig,output,stem,99,qa)


def advanced_figure(advanced, output, qa):
    marker = advanced / "run_manifest.json"
    if not marker.exists() or json.loads(marker.read_text(encoding="utf-8")).get("completed") is not True:
        qa["advanced_figure_status"] = "Not drawn: completed advanced manifest unavailable at figure run"
        return False
    data = pd.read_csv(advanced / "model_metrics.csv")
    data = data[data.validation.eq("fixed_holdout") & data.window_minutes.eq(30)].copy()
    stem = "Figure_S3_Advanced_Model_Comparison"
    source_data(data,output,stem)
    fig,axes=plt.subplots(1,4,sharey=True,sharex=True)
    fig.subplots_adjust(left=0.085,right=0.985,bottom=0.25,top=0.73,wspace=0.22)
    families=("Ridge","ElasticNet","LightGBM","CatBoost")
    for i,(family,ax) in enumerate(zip(families,axes)):
        for j,representation in enumerate(("none","tfidf","embedding")):
            sub=data[data.family.eq(family)&data.representation.eq(representation)]
            x=np.array([MODELS.index(m) for m in sub.model])+(j-1)*0.09
            ax.errorbar(x,sub.mae,yerr=np.vstack([sub.mae-sub.mae_ci_low,sub.mae_ci_high-sub.mae]),
                        marker=("o","s","^")[j],color=("0.1","0.4","0.65")[j],linestyle="none",
                        markersize=3.5,capsize=2,label={"none":"No student text","tfidf":"Train-fold TF-IDF","embedding":"Frozen MiniLM"}[representation])
        ax.set_xticks(np.arange(4),["M0","M1","M2","M3"])
        ax.set_xlim(-0.35,3.35)
        ax.set_xlabel("Feature block",labelpad=6)
        panel(ax,"abcd"[i],family)
        ax.grid(axis="y",color="0.9",linewidth=0.5)
    axes[0].set_ylabel("Test MAE (score points)",labelpad=7)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="upper center",bbox_to_anchor=(0.54,0.99),ncols=3,
               columnspacing=1.5,handlelength=1.3)
    export(fig,output,stem,88,qa)
    qa["advanced_figure_status"]="Completed; advanced estimators use separately declared identical three-fold training CV"
    qa["input_sha256"][str(advanced / "model_metrics.csv")]=sha256(advanced / "model_metrics.csv")
    return True


def subgroup_coverage_figure(pred, output, qa):
    """Expose subgroup miscoverage that a pooled 90% estimate can conceal."""
    selected=pred[pred.validation.str.startswith("leave_out__") & pred.window_minutes.eq(30) & pred.model.eq(MODELS[3])]
    presets=sorted(selected.ai_model_preset_id.unique())
    rows=[]
    for instrument in ("gre_quant","gre_verbal"):
        for preset in presets:
            sub=selected[selected.instrument_id.eq(instrument)&selected.ai_model_preset_id.eq(preset)]
            n=len(sub)
            covered=int((sub.actual_posttest.ge(sub.conformal_lower)&sub.actual_posttest.le(sub.conformal_upper)).sum())
            low,high=wilson(covered,n) if n else (math.nan,math.nan)
            rows.append({"instrument_id":instrument,"ai_model_preset_id":preset,"model":MODELS[3],
                         "window_minutes":30,"n":n,"covered":covered,"coverage_90":covered/n if n else math.nan,
                         "coverage_ci_low":low,"coverage_ci_high":high,
                         "mean_interval_width":float((sub.conformal_upper-sub.conformal_lower).mean()) if n else math.nan,
                         "structurally_absent":not bool(n),"ci_method":"Wilson 95%; descriptive conditional on fitted leave-out model"})
    data=pd.DataFrame(rows)
    stem="Figure_S4_Subgroup_Interval_Coverage"
    source_data(data,output,stem)
    fig,axes=plt.subplots(1,2,sharex=True,sharey=True)
    fig.subplots_adjust(left=0.285,right=0.98,bottom=0.105,top=0.88,wspace=0.18)
    xmin=max(0,min(0.65,math.floor((data.coverage_ci_low.min()-0.025)*20)/20))
    for j,(instrument,title) in enumerate((("gre_quant","GRE Quant"),("gre_verbal","GRE Verbal"))):
        ax=axes[j]
        sub=data[data.instrument_id.eq(instrument)].set_index("ai_model_preset_id").reindex(presets)
        ok=sub.n.gt(0).to_numpy()
        means=sub.coverage_90.to_numpy()[ok]
        ax.errorbar(means,np.arange(len(presets))[ok],
                    xerr=np.vstack([means-sub.coverage_ci_low.to_numpy()[ok],sub.coverage_ci_high.to_numpy()[ok]-means]),
                    color="0.15",marker="D",linestyle="none",capsize=2,markersize=3.8)
        ax.axvline(0.9,color="0.5",linestyle=":",linewidth=0.9)
        for y,preset in enumerate(presets):
            n=int(sub.loc[preset,"n"])
            if n:
                ax.text(0.98,y,str(n),transform=ax.get_yaxis_transform(),ha="right",va="center",fontsize=7,color="0.4")
            else:
                ax.text(0.45,y,"Not observed",transform=ax.get_yaxis_transform(),ha="center",va="center",fontsize=7,color="0.5")
        ax.text(0.98,1.01,"n",transform=ax.transAxes,ha="right",color="0.4",fontsize=7)
        ax.set_xlim(xmin,1.06)
        ax.set_xticks([v for v in (0.6,0.7,0.8,0.9,1.0) if v>=xmin])
        ax.xaxis.set_major_formatter(ticker.PercentFormatter(xmax=1,decimals=0))
        ax.set_yticks(np.arange(len(presets)),presets,fontsize=7.5)
        ax.set_ylim(len(presets)-0.5,-0.5)
        ax.set_xlabel("Empirical 90% interval coverage",labelpad=7)
        panel(ax,"ab"[j],title)
    fig.text(0.64,0.97,"30-minute M3 predictions; unseen tutor presets",ha="center",fontsize=9)
    export(fig,output,stem,161,qa)


def captions(output, manifest, advanced_drawn):
    n=manifest["n_test"]
    text=f"""# Figure captions and statistical notes

All figures concern out-of-sample posttest prediction, not causal effects of tutor
or student behavior. The statistical unit is an anonymous tutoring session;
cross-session identity cannot be fully resolved. M0 includes pretest score,
discipline and assessment order; M1 adds observed early behavior; M2 adds student
text encoded by train-fold TF-IDF; M3 adds temporal/sequence summaries. The main
figures use Ridge with four candidate penalty settings, selected by four-fold
training-only CV. The common fixed split has {manifest['n_train']} training,
{manifest['n_calibration']} independent calibration and {n} final test sessions.
All 5/10/20/30-minute comparisons retain the same split. Confidence intervals are
pointwise and unadjusted across the planned comparisons. Source Data CSVs and the
plotting script accompany the exports. Bootstrap intervals condition on fitted
models; they do not include training-set or unresolved person-level dependence.

## Figure 1 | Early availability of posttest prediction information

Lead-in: The complete time course shows the prediction error of every prespecified
feature block, including windows or additions that do not improve prediction.

Mean absolute error (MAE) of the four Ridge models on the same {n} final test
sessions at each early window. Points are observed MAE; error bars are percentile
95% confidence intervals from 2,000 paired session bootstrap resamples, with the
same resampled IDs used across models and windows. Small horizontal offsets aid
legibility and do not alter the stated prediction times. Lower MAE is better.
Source data: `SourceData_Figure_1_Early_MAE.csv`.

## Figure 2 | Incremental validity of consecutive feature blocks

Lead-in: Consecutive block comparisons separate the contribution of behavior,
student text and sequence summaries within the same estimator family.

Panels a–c show M1−M0, M2−M1 and M3−M2 differences in absolute test error, averaged
over the same {n} paired sessions at each time window. Negative values indicate
lower MAE for the later feature block. Error bars are the analysis pipeline's
2,000-draw paired bootstrap percentile 95% intervals. The dashed zero line is the
null difference. Intervals crossing zero are retained; no significance stars or
family-wise discovery claims are used. Source data:
`SourceData_Figure_2_Incremental_Value.csv`.

## Figure 3 | Generalization to unseen AI tutor presets at 30 minutes

Lead-in: Tutor-preset leave-out validation tests transfer beyond the tutor presets
represented in model training and calibration.

Panels a and b show GRE Quant and GRE Verbal session MAE, respectively. Each target
preset is completely excluded from training, tuning and interval calibration.
M0 and M3 are displayed for legibility; source data include all four feature
blocks. Points show mean absolute error and horizontal error bars show 2,000-draw
session bootstrap percentile 95% intervals, conditional on the fitted leave-out
model. The right-hand n column gives the number of target-preset sessions within
each discipline. All 14 distinct preset labels are retained, including separate
Sonnet versions; absent discipline/preset combinations are marked 'Not observed'.
The study contains 2,139 target sessions in total across the 14 disjoint test
presets. These transfer results do not imply exchangeability or a theoretical
coverage guarantee under distribution shift. Source data:
`SourceData_Figure_3_Cross_Model_Generalization.csv`.

## Figure 4 | Empirical coverage of nominal 90% prediction intervals

Lead-in: Prediction intervals are checked both on the common fixed test set and
under tutor-preset distribution shift.

Panels a–d correspond to M0–M3. At each window, the figure compares {n} fixed
holdout predictions with 2,139 pooled leave-one-preset-out predictions. Points
show the fraction of observed posttest scores inside the split-conformal
interval; error bars are binomial Wilson 95% intervals. The dotted line marks
nominal 90% coverage. Each interval uses an independent calibration split and the
finite-sample absolute-residual order statistic, then intersects with known score
support [0, 27]. Leave-out fits share training sessions, so the pooled Wilson
intervals are descriptive and omit dependence between fitted models. Coverage
under an unseen preset is empirical, not theoretically guaranteed. Source data
also report average interval widths:
`SourceData_Figure_4_Interval_Coverage.csv`.

## Supplementary Figure 1 | Signed prediction errors at 30 minutes

Fixed-holdout and pooled leave-preset-out error densities for M0 and M3. Signed
error equals predicted minus observed posttest score; the full possible [−27, 27]
range is retained. Histograms use common one-point bins and integrate to one
within each model/validation sample. These are descriptive distributions without
inferential bands. Source data: `SourceData_Figure_S1_Error_Distribution.csv`.

## Supplementary Figure 2 | Predicted-versus-observed diagnostic curves

Thirty-minute M0 and M3 predictions are partitioned into up to 10 quantile bins
within each validation sample and model; ties can reduce the number of bins.
Points show the mean prediction and mean observed score per bin. Error bars are
2,000-draw session bootstrap percentile 95% intervals for each observed bin mean;
the dotted line indicates equality. This post-hoc diagnostic does not recalibrate
or refit any model. Source data include the n of every bin:
`SourceData_Figure_S2_Predicted_Observed_Diagnostics.csv`.
"""
    if advanced_drawn:
        text+="""
## Supplementary Figure 3 | Advanced estimator and text-representation comparison

Thirty-minute held-out MAE for Ridge, Elastic Net, LightGBM and CatBoost across all
feature blocks and the prespecified no-text, TF-IDF and frozen MiniLM conditions.
The externally pretrained `all-MiniLM-L6-v2` encoder remains frozen and uses the
first 256 tokens of each available student-text prefix; exact revision, weight
hashes and truncation counts are provided in the embedding manifest.
Within the advanced experiment, every estimator uses the same three-fold training
CV and four candidate settings, with the original fixed session split and MAE
selection loss. Points show MAE; error bars show 2,000-draw session bootstrap
percentile 95% intervals. Empty text conditions for M0/M1 are structural, not
omitted results. These separately tuned three-fold Ridge fits are distinct from
the four-fold Ridge fits in the main figures. No family or representation was
selected using the held-out test scores. Source data:
`SourceData_Figure_S3_Advanced_Model_Comparison.csv`.
"""
    text+="""
## Supplementary Figure 4 | Discipline-by-preset interval coverage

Thirty-minute M3 interval coverage for every target tutor preset, separately in
GRE Quant and GRE Verbal. Points are observed coverage and error bars are Wilson
95% intervals; n is the number of target-preset sessions in that discipline. The
dotted line marks nominal 90% coverage. Structurally absent cells are retained.
These descriptive conditional intervals do not correct for multiple subgroup
comparisons or shared training samples. The plot diagnoses potential group-level
miscoverage; it does not establish equal performance or fairness. Source data
also provide each group's mean interval width:
`SourceData_Figure_S4_Subgroup_Interval_Coverage.csv`.
"""
    (output/"Figure_Captions_EN.md").write_text(text,encoding="utf-8")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs",default="outputs")
    parser.add_argument("--processed",default="processed")
    parser.add_argument("--results",default="results")
    parser.add_argument("--include-advanced",action="store_true")
    args=parser.parse_args()
    inputs=Path(args.outputs)
    output=Path(args.results)
    output.mkdir(parents=True,exist_ok=True)
    manifest_path=inputs/"model_run_manifest.json"
    if not manifest_path.exists():
        raise SystemExit("STOP: wait for the completed baseline model_run_manifest.json; checkpoints are not final")
    manifest=json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("analysis_mode")!="official_complete_main_ai_cohort" or not manifest.get("logo_performed"):
        raise SystemExit("STOP: figures require the complete official real-data holdout and leave-preset-out runs")
    qa_data=json.loads((Path(args.processed)/"qa_summary.json").read_text(encoding="utf-8"))
    if qa_data.get("assessment_audit_passed") is not True:
        raise SystemExit("STOP: completed real-data scoring QA required")
    pred=pd.read_csv(inputs/"predictions.csv",dtype={"student_id":"string"})
    metrics=pd.read_csv(inputs/"model_metrics.csv")
    comparisons=pd.read_csv(inputs/"paired_mae_comparisons.csv")
    if len(metrics)!=240 or len(pred)!=16*(2139+manifest["n_test"]):
        raise SystemExit("STOP: expected 240 completed Ridge tasks and all paired prediction rows")
    seed=int(manifest["seed"])
    prior_reviews={}
    if (output/"Figure_QA.json").exists():
        prior=json.loads((output/"Figure_QA.json").read_text(encoding="utf-8"))
        prior_reviews={item["stem"]:{"status":item.get("visual_inspection_status"),"png_sha256":item["exports"]["png"]["sha256"]}
                       for item in prior.get("figures",[])}
    qa={"created_utc":datetime.now(timezone.utc).isoformat(),"backend":"Python/matplotlib Agg only",
        "font":style(),"bootstrap_draws":DRAWS,"seed":seed,
        "plotting_script_sha256":sha256(__file__),"prior_visual_reviews":prior_reviews,
        "input_sha256":{str(inputs/name):sha256(inputs/name) for name in ("model_run_manifest.json","model_metrics.csv","predictions.csv","paired_mae_comparisons.csv")},
        "figures":[],"visual_inspection_status":"pending independent inspection of exported PNGs",
        "statistical_scope":"pointwise, unadjusted estimates conditional on fitted models; sessions are not verified unique people"}
    one=fixed_mae_data(pred,metrics,seed)
    figure_one(one,output,qa)
    figure_two(comparisons,output,qa)
    figure_three(logo_mae_data(pred,seed),output,qa)
    figure_four(coverage_data(pred),output,qa)
    supplementary_diagnostics(pred,output,qa,seed)
    subgroup_coverage_figure(pred,output,qa)
    advanced_drawn=advanced_figure(inputs/"advanced",output,qa) if args.include_advanced else False
    captions(output,manifest,advanced_drawn)
    qa["all_automated_checks_passed"]=all(x["automated_pass"] for x in qa["figures"])
    qa["visual_inspection_status"]="passed" if all(x.get("visual_inspection_status")=="passed" for x in qa["figures"]) else "pending independent inspection of new or changed PNGs"
    qa["source_data_sha256"]={p.name:sha256(p) for p in sorted(output.glob("SourceData_Figure_*.csv"))}
    (output/"Figure_QA.json").write_text(json.dumps(qa,indent=2,ensure_ascii=False),encoding="utf-8")
    print(json.dumps({"figure_count":len(qa["figures"]),"automated_checks_passed":qa["all_automated_checks_passed"],"font":qa["font"]},indent=2))
    if not qa["all_automated_checks_passed"]:
        raise SystemExit("STOP: figure export QA requires review; inspect Figure_QA.json")


if __name__=="__main__":
    main()
