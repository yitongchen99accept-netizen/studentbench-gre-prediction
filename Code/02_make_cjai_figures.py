#!/usr/bin/env python3
"""Draw CJAI figures from aggregate verified appendices; original project is read-only."""
from __future__ import annotations
import sys
sys.dont_write_bytecode = True
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct

BASE = Path(__file__).resolve().parents[1]
CACHE = BASE / "color_figures" / ".matplotlib_cache"
CACHE.mkdir(parents=True, exist_ok=True)
os.environ["MPLCONFIGDIR"] = str(CACHE)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager, ticker
import numpy as np
import pandas as pd

MODELS = ("M0_baseline", "M1_behavior", "M2_student_text", "M3_sequence")
NAMES = {MODELS[0]: "M0: Baseline", MODELS[1]: "M1: Early Behavior",
         MODELS[2]: "M2: Student Text", MODELS[3]: "M3: Sequence"}
COLORS = ("#2156A5", "#C65310", "#00836F", "#873D98")
MARKERS = ("s", "o", "^", "D")
LINES = ("--", "-.", ":", "-")
WINDOWS = (5, 10, 20, 30)
WIDTH_MM = 183
DPI = 600
REQUIRED = ("A01_All_Baseline_Recomputed_Metrics.csv", "A02_All_Advanced_Recomputed_Metrics.csv",
            "A03_Primary_Fixed_Holdout_Contrasts.csv", "A05_Leave_Preset_Out_Metrics.csv",
            "A06_Leave_Preset_Out_Paired_Contrasts.csv", "A09_Calibration_Subgroups.csv")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def normalize(frame):
    frame = frame.copy()
    for target, alternatives in {
        "window_minutes": ("window",),
        "preset": ("held_out_ai_model_preset_id", "held_out_preset", "ai_model_preset_id"),
    }.items():
        if target not in frame:
            for alternative in alternatives:
                if alternative in frame:
                    frame[target] = frame[alternative]
                    break
    return frame


def configure_font():
    for name in ("arial.ttf", "arialbd.ttf", "ariali.ttf", "arialbi.ttf"):
        path = Path("C:/Windows/Fonts") / name
        if path.exists():
            font_manager.fontManager.addfont(str(path))
    try:
        path = font_manager.findfont("Arial", fallback_to_default=False)
        family = "Arial"
    except ValueError:
        family = "DejaVu Sans"
        path = font_manager.findfont(family)
    matplotlib.rcParams.update({"font.family": family, "font.size": 8, "axes.labelsize": 9,
        "axes.titlesize": 10, "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.7, "lines.linewidth": 1.1, "xtick.major.width": 0.7,
        "ytick.major.width": 0.7, "pdf.fonttype": 42, "ps.fonttype": 42,
        "svg.fonttype": "none", "savefig.facecolor": "white", "figure.facecolor": "white"})
    return {"family": family, "regular_font_file": str(path), "minimum_figure_font_pt": 8,
            "fallback_used": family != "Arial", "rationale": "APA figure text convention; figure captions supplied separately"}


def panel(ax, label, title=None, x=-0.075, y=1.05):
    ax.text(x, y, label, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")
    if title:
        ax.set_title(title, pad=11)


def source(frame, output, stem, stream):
    # Explicit rejection prevents accidental publication of person/session identifiers.
    if any("student_id" in c or "student_text" in c or "session_id" in c for c in frame.columns):
        raise ValueError("Publication SourceData must be aggregate and contain no session IDs or student text")
    frame = frame.copy()
    frame["interval_stream"] = stream
    path = output / f"SourceData_{stem}.csv"
    frame.to_csv(path, index=False)
    return path


def save(fig, output, stem, height, qa):
    fig.set_size_inches(WIDTH_MM/25.4, height/25.4)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    width, canvas_height = fig.canvas.get_width_height()
    outside, undersized = [], []
    for text in fig.findobj(matplotlib.text.Text):
        if not text.get_visible() or not text.get_text():
            continue
        bounds = text.get_window_extent(renderer)
        if bounds.width and bounds.height and (bounds.x0 < -1 or bounds.y0 < -1 or bounds.x1 > width+1 or bounds.y1 > canvas_height+1):
            outside.append(text.get_text())
        if text.get_fontsize() < 8:
            undersized.append(text.get_text())
    artifacts = {}
    for extension in ("pdf", "png", "svg"):
        path = output / f"{stem}.{extension}"
        fig.savefig(path, dpi=DPI, facecolor="white")
        artifacts[extension] = {"name": path.name, "sha256": digest(path), "bytes": path.stat().st_size}
    pdf = (output/f"{stem}.pdf").read_bytes()
    svg = (output/f"{stem}.svg").read_text(encoding="utf-8")
    png = (output/f"{stem}.png").read_bytes()
    box = re.search(rb"/MediaBox\s*\[\s*([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*\]",pdf)
    pdf_width = (float(box[3])-float(box[1]))/72*25.4 if box else None
    prior = qa.get("prior_reviews",{}).get(stem,{})
    inspected = prior.get("sha256") == artifacts["png"]["sha256"] and prior.get("status") == "passed"
    row = {"stem": stem, "width_mm": WIDTH_MM, "height_mm": height, "png_dpi": DPI,
           "png_pixels": list(struct.unpack(">II",png[16:24])), "pdf_width_mm": pdf_width,
           "embedded_truetype": b"/FontFile2" in pdf, "editable_svg_text": "<text" in svg,
           "out_of_canvas_text": outside, "text_below_8pt": undersized, "artifacts": artifacts,
           "visual_review": "passed" if inspected else "pending direct inspection of this actual PNG"}
    row["cjai_media_dimensions_and_size_pass"]=(row["png_pixels"][0]>=1600 and artifacts["png"]["bytes"]<=10_000_000)
    row["automated_pass"] = (not outside and not undersized and row["embedded_truetype"]
        and row["editable_svg_text"] and pdf_width is not None and abs(pdf_width-WIDTH_MM)<0.01
        and row["cjai_media_dimensions_and_size_pass"])
    qa["figures"].append(row)
    plt.close(fig)


def early_mae(table, output, qa):
    data = table[table.validation.eq("fixed_holdout")].copy()
    if len(data) != 16:
        raise ValueError("Figure 1 requires all 16 primary Ridge window/feature fits")
    columns = ["window_minutes","model","n","mae","mae_ci_low","mae_ci_high"]
    for c in ("original_mae_ci_low","original_mae_ci_high","new_resampling_mae_ci_low","new_resampling_mae_ci_high"):
        if c in data:
            columns.append(c)
    stem = "Figure_1_Early_Prediction_Error"
    source(data[columns],output,stem,"new 5000-draw MAE CI; original primary CI separately retained if supplied")
    fig,ax=plt.subplots()
    fig.subplots_adjust(left=.115,right=.975,bottom=.18,top=.79)
    for i,model in enumerate(MODELS):
        sub=data[data.model.eq(model)].sort_values("window_minutes")
        ax.errorbar(sub.window_minutes.to_numpy()+(i-1.5)*.3,sub.mae,
            yerr=np.vstack([sub.mae-sub.mae_ci_low,sub.mae_ci_high-sub.mae]),
            color=COLORS[i],marker=MARKERS[i],linestyle=LINES[i],capsize=2.2,markersize=4,label=NAMES[model])
    ax.set_xticks(WINDOWS)
    ax.set_xlim(3.5,31.5)
    ax.set_xlabel("Elapsed Tutoring Time (Minutes)",labelpad=8)
    ax.set_ylabel("Held-Out MAE (Score Points)",labelpad=8)
    ax.yaxis.set_major_locator(ticker.MaxNLocator(5))
    ax.grid(axis="y",color=".9",linewidth=.5)
    ax.text(.99,.98,f"Same held-out sessions: n = {int(data.n.iloc[0])}",transform=ax.transAxes,ha="right",va="top",fontsize=8)
    fig.legend(*ax.get_legend_handles_labels(),loc="upper center",bbox_to_anchor=(.55,.975),ncols=2,columnspacing=2,handlelength=3)
    save(fig,output,stem,105,qa)


def increments(table, output, qa):
    pairs=((MODELS[1],MODELS[0]),(MODELS[2],MODELS[1]),(MODELS[3],MODELS[2]),(MODELS[3],MODELS[0]))
    data=pd.concat([table[table.model.eq(m)&table.reference_model.eq(r)] for m,r in pairs],ignore_index=True)
    if len(data)!=16 or data[["original_ci_low","original_ci_high"]].isna().any().any():
        raise ValueError("All 16 original paired contrasts are required for Figure 2")
    cols=["window_minutes","model","reference_model","n","mae_difference","original_ci_low","original_ci_high"]
    stem="Figure_2_Incremental_Prediction_Value"
    source(data[cols],output,stem,"original 2000-draw paired percentile primary-contrast CI")
    fig,axes=plt.subplots(2,2,sharex=True,sharey=True)
    fig.subplots_adjust(left=.12,right=.975,bottom=.13,top=.88,hspace=.5,wspace=.25)
    low,high=data.original_ci_low.min()-.02,data.original_ci_high.max()+.02
    for i,((model,reference),ax) in enumerate(zip(pairs,axes.flat)):
        sub=data[data.model.eq(model)&data.reference_model.eq(reference)].sort_values("window_minutes")
        ax.axhline(0,color=".4",linestyle="--",linewidth=.8)
        ax.errorbar(sub.window_minutes,sub.mae_difference,
            yerr=np.vstack([sub.mae_difference-sub.original_ci_low,sub.original_ci_high-sub.mae_difference]),
            color=COLORS[MODELS.index(model)],marker=MARKERS[MODELS.index(model)],linestyle="-",capsize=2.3,markersize=4)
        ax.set_xticks(WINDOWS)
        ax.set_ylim(low,high)
        ax.set_xlim(3.5,31.5)
        panel(ax,"ABCD"[i],["M1 − M0: Early Behavior","M2 − M1: Student Text","M3 − M2: Sequence","M3 − M0: Full Increment"][i])
        if i>=2:
            ax.set_xlabel("Tutoring Time (Minutes)",labelpad=6)
        if i%2==0:
            ax.set_ylabel("Change in MAE (Score Points)",labelpad=6)
    fig.text(.55,.975,"Negative Change Favors the Augmented Predictor",ha="center",fontsize=10)
    save(fig,output,stem,150,qa)


def preset_transfer(metrics, contrasts, output, qa):
    data=metrics[metrics.window_minutes.eq(30)&metrics.model.isin((MODELS[0],MODELS[3]))].copy()
    delta=contrasts[contrasts.window_minutes.eq(30)].copy()
    if data.preset.nunique()!=14 or len(data)!=28 or len(delta)!=14:
        raise ValueError("Figure 3 requires all 14 distinct unseen presets and both model levels")
    presets=sorted(data.preset.unique())
    merged=data.merge(delta[["preset","mae_difference","new_resampling_ci_low","new_resampling_ci_high"]],on="preset",validate="many_to_one")
    stem="Figure_3_Unseen_Preset_Transfer"
    source(merged[["preset","model","window_minutes","n","mae","mae_ci_low","mae_ci_high","mae_difference","new_resampling_ci_low","new_resampling_ci_high"]],output,stem,"new 5000-draw session-bootstrap transfer metric and paired-difference CIs")
    fig,axes=plt.subplots(1,2,gridspec_kw={"width_ratios":[1,1]},sharey=True)
    fig.subplots_adjust(left=.30,right=.975,bottom=.11,top=.88,wspace=.22)
    for i,model in ((0,MODELS[0]),(3,MODELS[3])):
        sub=data[data.model.eq(model)].set_index("preset").reindex(presets)
        axes[0].errorbar(sub.mae,np.arange(14)+(-.14 if i==0 else .14),
            xerr=np.vstack([sub.mae-sub.mae_ci_low,sub.mae_ci_high-sub.mae]),color=COLORS[i],
            marker=MARKERS[i],linestyle="none",markersize=4,capsize=2,label=NAMES[model])
    d=delta.set_index("preset").reindex(presets)
    axes[1].axvline(0,color=".45",linestyle="--",linewidth=.8)
    axes[1].errorbar(d.mae_difference,np.arange(14),
        xerr=np.vstack([d.mae_difference-d.new_resampling_ci_low,d.new_resampling_ci_high-d.mae_difference]),
        color=COLORS[3],marker="D",linestyle="none",markersize=4,capsize=2)
    for y,preset in enumerate(presets):
        axes[1].text(.99,y,f"{int(d.loc[preset,'n'])}",transform=axes[1].get_yaxis_transform(),ha="right",va="center",fontsize=8,color=".35")
    axes[1].text(.99,1.012,"n",transform=axes[1].transAxes,ha="right",fontsize=8,color=".35")
    delta_limits=(float(d.new_resampling_ci_low.min())-.04,float(d.new_resampling_ci_high.max())+.35)
    axes[1].set_xlim(delta_limits)
    axes[1].set_xticks([x for x in (-.5,0,.5,1.,1.5,2.) if delta_limits[0]<=x<=delta_limits[1]])
    axes[0].set_xlim(0,data.mae_ci_high.max()+.15)
    axes[0].set_yticks(np.arange(14),presets,fontsize=8)
    axes[0].set_ylim(13.6,-.6)
    axes[0].set_xlabel("MAE (Score Points)",labelpad=8)
    axes[1].set_xlabel("Paired M3 − M0 MAE (Points)",labelpad=8)
    panel(axes[0],"A","Prediction Error")
    panel(axes[1],"B","Increment Under Transfer")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="upper center",bbox_to_anchor=(.64,.985),ncols=2,columnspacing=1.5,handlelength=1.3)
    save(fig,output,stem,165,qa)


def subgroup_grid(table):
    data=table[table.validation.eq("leave_preset_out_pooled")&table.model.eq(MODELS[3])&table.grouping.eq("instrument_x_preset")].copy()
    if "instrument_id" not in data or data.instrument_id.isna().any():
        data["instrument_id"]=data["group"].str.split("__",n=1).str[0]
    if "ai_model_preset_id" not in data or data.ai_model_preset_id.isna().any():
        data["ai_model_preset_id"]=data["group"].str.split("__",n=1).str[1]
    if not np.allclose(data.width_fraction_27,data.mean_interval_width/27,atol=1e-12):
        raise ValueError("Width fractions do not match the known 27-point score support")
    return data


def uncertainty(table, output, qa):
    observed=subgroup_grid(table)
    observed=observed[observed.window_minutes.eq(30)].copy()
    if len(observed)!=26:
        raise ValueError("Figure 4 requires exactly 26 observed discipline-by-preset cells")
    presets=sorted(observed.ai_model_preset_id.unique())
    grid=pd.MultiIndex.from_product([("gre_quant","gre_verbal"),presets],names=["instrument_id","ai_model_preset_id"])
    data=observed.set_index(["instrument_id","ai_model_preset_id"]).reindex(grid).reset_index()
    data["structurally_absent"]=data.n.isna()
    data["n"]=data.n.fillna(0).astype(int)
    data["window_minutes"]=30
    data["model"]=MODELS[3]
    stem="Figure_4_Coverage_and_Interval_Utility"
    source(data[["instrument_id","ai_model_preset_id","window_minutes","model","n","coverage_90","coverage_ci_low","coverage_ci_high","mean_interval_width","width_fraction_27","structurally_absent"]],output,stem,"Wilson 95% coverage CI; mean width/27 descriptive; no assumed utility threshold")
    fig=plt.figure()
    top=fig.add_axes([.115,.72,.86,.205])
    axes=[fig.add_axes([.30,.09,.30,.47]),fig.add_axes([.665,.09,.31,.47])]
    for i,instrument in enumerate(("gre_quant","gre_verbal")):
        sub=observed[observed.instrument_id.eq(instrument)]
        top.errorbar(sub.width_fraction_27,sub.coverage_90,
            yerr=np.vstack([sub.coverage_90-sub.coverage_ci_low,sub.coverage_ci_high-sub.coverage_90]),
            color=("#1465A4","#BF4A16")[i],marker=("o","^")[i],linestyle="none",capsize=2,markersize=4,
            alpha=.8,label=("GRE Quant","GRE Verbal")[i])
    top.axhline(.9,color=".35",linestyle="--",linewidth=.8)
    top.set_xlabel("Mean Interval Width / 27-Point Score Range",labelpad=6)
    top.set_ylabel("Empirical Coverage",labelpad=6)
    top.yaxis.set_major_formatter(ticker.PercentFormatter(xmax=1,decimals=0))
    top.set_ylim(min(.67,observed.coverage_ci_low.min()-.02),1.02)
    xmin,xmax=observed.width_fraction_27.min()-.025,observed.width_fraction_27.max()+.025
    top.set_xlim(xmin,xmax)
    panel(top,"A","Coverage and Width at 30 Minutes",x=-.07,y=1.055)
    top.legend(loc="upper right",ncols=2)
    low_groups=[("gemma-4-31b-high",(-34,-8),.115),("opus-5-high",(18,-20),.43),("gemini-3.5-flash-low",(25,13),.68)]
    for number,(preset,offset,legend_x) in enumerate(low_groups,1):
        row=observed[observed.instrument_id.eq("gre_quant")&observed.ai_model_preset_id.eq(preset)].iloc[0]
        top.annotate(f"[{number}]",xy=(row.width_fraction_27,row.coverage_90),
            xytext=offset,textcoords="offset points",fontsize=8,ha="center",va="center",
            bbox={"facecolor":"white","edgecolor":"none","pad":.6},
            arrowprops={"arrowstyle":"-","color":".5","linewidth":.6})
        fig.text(legend_x,.65,f"[{number}] Quant: {preset}\n(n = {int(row.n)})",fontsize=8,ha="left",va="center")
    ymin=max(.0,min(.65,math.floor((observed.coverage_ci_low.min()-.025)*20)/20))
    for i,(instrument,ax) in enumerate(zip(("gre_quant","gre_verbal"),axes)):
        sub=data[data.instrument_id.eq(instrument)].set_index("ai_model_preset_id").reindex(presets)
        ok=sub.n.gt(0).to_numpy()
        means=sub.coverage_90.to_numpy()[ok]
        ax.errorbar(means,np.arange(14)[ok],
            xerr=np.vstack([means-sub.coverage_ci_low.to_numpy()[ok],sub.coverage_ci_high.to_numpy()[ok]-means]),
            color=("#1465A4","#BF4A16")[i],marker=("o","^")[i],linestyle="none",markersize=3.8,capsize=2)
        ax.axvline(.9,color=".55",linestyle=":",linewidth=.8)
        ax.axvline(1.025,color=".85",linewidth=.5)
        for y,preset in enumerate(presets):
            row=sub.loc[preset]
            if row.n:
                ax.text(1.07,y,f"{int(row.n)}",fontsize=8,ha="center",va="center",color=".35")
                ax.text(1.16,y,f"{row.width_fraction_27:.3f}",fontsize=8,ha="center",va="center",color=".35")
            else:
                ax.text(.81,y,"Not Observed",fontsize=8,ha="center",va="center",color=".5")
        ax.text(1.07,-.83,"n",fontsize=8,ha="center",va="bottom",color=".35")
        ax.text(1.16,-.83,"Width\n/ 27",fontsize=8,ha="center",va="bottom",color=".35")
        ax.set_xlim(ymin,1.21)
        ax.set_xticks([v for v in (.6,.7,.8,.9,1.0) if v>=ymin])
        ax.xaxis.set_major_formatter(ticker.PercentFormatter(xmax=1,decimals=0))
        ax.spines["bottom"].set_bounds(ymin,1.0)
        ax.set_ylim(13.6,-.6)
        ax.set_yticks(np.arange(14))
        if i==0:
            ax.set_yticklabels(presets,fontsize=8)
        else:
            ax.tick_params(axis="y",labelleft=False)
        ax.set_xlabel("Empirical Coverage",labelpad=7)
        panel(ax,"BC"[i],("GRE Quant","GRE Verbal")[i],x=-.10,y=1.09)
    save(fig,output,stem,225,qa)


def advanced_all_windows(table, output, qa):
    data=table[table.validation.eq("fixed_holdout")].copy()
    if len(data)!=96:
        raise ValueError("The complete 96-condition advanced comparison is required")
    stem="Figure_S1_All_Advanced_Conditions"
    source(data[["family","representation","model","window_minutes","n","mae","mae_ci_low","mae_ci_high"]],output,stem,"new 5000-draw MAE intervals; all advanced conditions retained")
    fig,axes=plt.subplots(2,2,sharex=True,sharey=True)
    fig.subplots_adjust(left=.10,right=.985,bottom=.12,top=.78,hspace=.45,wspace=.23)
    families=("Ridge","ElasticNet","LightGBM","CatBoost")
    conditions=((MODELS[0],"none","s",COLORS[0]),(MODELS[1],"none","o",COLORS[1]),
                (MODELS[2],"tfidf","^",COLORS[2]),(MODELS[2],"embedding","v",COLORS[2]),
                (MODELS[3],"tfidf","D",COLORS[3]),(MODELS[3],"embedding",">",COLORS[3]))
    for panel_id,(window,ax) in enumerate(zip(WINDOWS,axes.flat)):
        for j,(model,representation,marker,color) in enumerate(conditions):
            sub=data[data.window_minutes.eq(window)&data.model.eq(model)&data.representation.eq(representation)].set_index("family").reindex(families)
            ax.errorbar(np.arange(4)+(j-2.5)*.11,sub.mae,
                yerr=np.vstack([sub.mae-sub.mae_ci_low,sub.mae_ci_high-sub.mae]),color=color,marker=marker,
                linestyle="none",markersize=3.5,capsize=1.8,label=f"{model[:2]}: "+{"none":"No Text","tfidf":"TF-IDF","embedding":"Frozen Embedding"}[representation])
        ax.set_xticks(np.arange(4),["Ridge","Elastic Net","LightGBM","CatBoost"])
        ax.set_xlim(-.5,3.5)
        ax.grid(axis="y",color=".91",linewidth=.5)
        panel(ax,"ABCD"[panel_id],f"{window} Minutes")
        if panel_id%2==0:
            ax.set_ylabel("Held-Out MAE (Score Points)",labelpad=7)
    fig.legend(*axes.flat[0].get_legend_handles_labels(),loc="upper center",bbox_to_anchor=(.55,.98),ncols=3,
        handlelength=1.1,columnspacing=1.4,labelspacing=1)
    save(fig,output,stem,160,qa)


def score_diagnostics(original, output, qa):
    path=original/"Figures/SourceData_Figure_S2_Score_Calibration_Diagnostics.csv"
    data=pd.read_csv(path)
    stem="Figure_S2_Score_Calibration_Diagnostics"
    columns=["validation_group","model","bin","n","mean_prediction","mean_observed"]
    source(data[columns],output,stem,"descriptive original diagnostic bin means only; no inferential intervals drawn")
    fig,axes=plt.subplots(1,2,sharex=True,sharey=True)
    fig.subplots_adjust(left=.115,right=.98,bottom=.19,top=.79,wspace=.23)
    for j,validation in enumerate(("Fixed holdout","Pooled leave-preset-out")):
        ax=axes[j]
        for i in (0,3):
            sub=data[data.validation_group.eq(validation)&data.model.eq(MODELS[i])].sort_values("bin")
            ax.plot(sub.mean_prediction,sub.mean_observed,color=COLORS[i],marker=MARKERS[i],
                linestyle=LINES[i],markersize=4,label=NAMES[MODELS[i]])
        ax.plot([0,27],[0,27],color=".65",linestyle=":",linewidth=.9,zorder=0)
        ax.set_xlim(0,27)
        ax.set_ylim(0,27)
        ax.set_xticks([0,5,10,15,20,25])
        ax.set_xlabel("Mean Predicted Score",labelpad=7)
        panel(ax,"AB"[j],("Fixed Holdout","Pooled Unseen Presets")[j])
    axes[0].set_ylabel("Mean Observed Score",labelpad=7)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="upper center",bbox_to_anchor=(.55,.99),ncols=2)
    qa["inputs"][str(path.relative_to(original.parent))]=digest(path)
    save(fig,output,stem,105,qa)


def all_window_group_utility(table, output, qa):
    data=subgroup_grid(table)
    if len(data)!=104:
        raise ValueError("All four-window, 26-cell subgroup utility summaries are required")
    stem="Figure_S3_All_Window_Group_Utility"
    source(data[["instrument_id","ai_model_preset_id","window_minutes","model","n","coverage_90","coverage_ci_low","coverage_ci_high","mean_interval_width","width_fraction_27"]],output,stem,"Wilson subgroup coverage intervals retained in SourceData; heatmaps descriptive")
    groups=sorted(set(zip(data.instrument_id,data.ai_model_preset_id)))
    labels=[]
    matrices=[]
    for metric in ("coverage_90","width_fraction_27"):
        matrix=data.pivot(index=["instrument_id","ai_model_preset_id"],columns="window_minutes",values=metric).reindex(groups)
        matrices.append(matrix.loc[:,list(WINDOWS)].to_numpy(float))
    for instrument,preset in groups:
        n=int(data[data.instrument_id.eq(instrument)&data.ai_model_preset_id.eq(preset)].n.iloc[0])
        labels.append(f"{'Q' if instrument=='gre_quant' else 'V'}: {preset} (n = {n})")
    fig,axes=plt.subplots(1,2,sharey=True)
    fig.subplots_adjust(left=.375,right=.985,bottom=.14,top=.91,wspace=.30)
    for i,(ax,matrix) in enumerate(zip(axes,matrices)):
        image=ax.imshow(matrix,aspect="auto",cmap=("Blues_r","YlOrBr")[i],
            vmin=min(.75,float(matrix.min())) if i==0 else float(matrix.min())-.01,
            vmax=1 if i==0 else float(matrix.max())+.01)
        for y in range(matrix.shape[0]):
            for x in range(4):
                value=matrix[y,x]
                rgba=image.cmap(image.norm(value))
                brightness=.299*rgba[0]+.587*rgba[1]+.114*rgba[2]
                ax.text(x,y,f"{value*100:.1f}" if i==0 else f"{value:.3f}",ha="center",va="center",
                    fontsize=8,color="white" if brightness<.5 else "black")
        ax.set_xticks(np.arange(4),WINDOWS)
        ax.set_xlabel("Tutoring Time (Minutes)",labelpad=7)
        ax.set_yticks(np.arange(len(groups)))
        if i==0:
            ax.set_yticklabels(labels,fontsize=8)
        else:
            ax.tick_params(axis="y",labelleft=False)
        ax.spines["top"].set_visible(False)
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_visible(False)
        panel(ax,"AB"[i],("Coverage (%)","Mean Width / 27")[i],x=-.12,y=1.025)
    save(fig,output,stem,215,qa)



def main():
    output = BASE / 'color_figures'
    frames = [normalize(pd.read_csv(BASE/'Statistical_Appendix'/n)) for n in REQUIRED]
    qa = {'inputs': {}, 'figures': [], 'font':configure_font()}
    early_mae(frames[0],output,qa)
    increments(frames[2],output,qa)
    preset_transfer(frames[3],frames[4],output,qa)
    uncertainty(frames[5],output,qa)
    advanced_all_windows(frames[1],output,qa)
    score_diagnostics(BASE,output,qa)
    all_window_group_utility(frames[5],output,qa)
    for row in qa['figures']:
        print(row['stem'],row['automatic_QA'] if 'automatic_QA' in row else row['automated_pass'],row['out_of_canvas_text'])
if __name__=='__main__':
    main()

