#!/usr/bin/env python3
"""Publication-oriented grayscale summary plots of *observed* analysis outputs."""
from pathlib import Path
import argparse
import matplotlib.pyplot as plt
import pandas as pd

COLORS = {"M0_baseline":"#111111", "M1_behavior":"#555555", "M2_student_text":"#888888", "M3_sequence":"#BBBBBB"}
MARKERS = {"M0_baseline":"o", "M1_behavior":"s", "M2_student_text":"^", "M3_sequence":"D"}

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", default="outputs")
    args = p.parse_args()
    dest = Path(args.output)
    rows = pd.read_csv(dest / "model_metrics.csv")
    if rows.empty:
        raise RuntimeError("No actual model results; never plot fabricated estimates")
    for outcome, ylabel, filename in [
        ("mae", "Held-out MAE (GRE score points)", "Figure_1_Early_Prediction_MAE.png"),
        ("coverage_90", "Observed 90% interval coverage", "Figure_2_Conformal_Coverage.png"),
    ]:
        fig, ax = plt.subplots(figsize=(7.8, 4.8))
        fixed = rows[rows.validation == "fixed_holdout"]
        for kind, part in fixed.groupby("model"):
            part = part.sort_values("window_minutes")
            ax.plot(part.window_minutes, part[outcome], label=kind,
                    color=COLORS.get(kind,"black"), marker=MARKERS.get(kind,"o"), lw=1.6)
        if outcome == "coverage_90":
            ax.axhline(0.90, linestyle="--", linewidth=0.9, color="black", label="Nominal 90%")
            ax.set_ylim(0, 1.02)
        ax.set_xlabel("Minutes since assigned AI-tutoring start")
        ax.set_ylabel(ylabel)
        ax.set_xticks(sorted(fixed.window_minutes.unique()))
        ax.legend(frameon=False, fontsize=8)
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(dest / filename, dpi=320, facecolor="white")
        fig.savefig(dest / filename.replace(".png", ".pdf"), facecolor="white")
        plt.close(fig)
    print("Figures saved to", dest.resolve())
if __name__ == "__main__":
    main()
