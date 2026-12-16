# Incremental Predictive Value of AI Tutoring Interaction Data for GRE Posttest Total Scores: A Cross-Preset Benchmark

This repository contains the feature extraction, model fitting and statistical analysis scripts for the StudentBench GRE study. The seven color figures can be regenerated from aggregate data alone.

## Public files

| Folder | Contents |
| --- | --- |
| [Tables](Tables/) | Tables 1–5 at manuscript precision, with Table 4 in two panels, and supplementary tables S1–S13 |
| [Figures](Figures/) | Seven color figures and their aggregate source CSVs |
| [Statistical appendix](Statistical_Appendix/) | Model metrics, paired contrasts and sensitivity summaries |
| [Code](Code/) | Color plotting script and statistical analysis scripts |
| [Prediction pipeline](Prediction_Pipeline/) | Data acquisition, preprocessing, models, tests and configuration |

For a quick check, run `python verify_release.py` from this directory using Python 3.12. It checks the release file hashes and key aggregate counts without downloading any participant data. The manuscript tables retain rounded display values. Use the statistical appendix for numerical checks.

## Reproduce Figures 1–4 and S1–S3

In a fresh Python 3.12 environment, run these commands from the repository root.

```sh
python -m pip install -r requirements-figures.txt
python Code/02_make_cjai_figures.py
```

The color plotting script writes PNG (600 dpi), PDF, SVG and source CSV files under `color_figures/`. It reads six aggregate tables from `Statistical_Appendix/` and the binned calibration data from `Figures/`. The reported model comparisons, windows, marker shapes and intervals are unchanged. Rendering uses Arial when available and DejaVu Sans otherwise. Font metrics may vary across systems.

## Reconstruct the primary analysis

Use a separate Python 3.12.10 environment with Git and Git LFS. Use a fresh working directory for analysis. Run the following commands from this checkout. The dataset download requires network access and sufficient local storage.

```sh
cd Prediction_Pipeline
python -m pip install -r requirements.txt
python scripts/download_dataset.py --transport git --full --output data/studentbench_official
python scripts/build_features.py --data data/studentbench_official
python scripts/train_models.py --logo --seed 20261103
```

The version manifest is `requirements.lock.txt`. For the primary models the recorded versions were NumPy 2.4.4, SciPy 1.17.1, pandas 3.0.2 and scikit-learn 1.9.1. Set OMP_NUM_THREADS, OPENBLAS_NUM_THREADS and MKL_NUM_THREADS to 2 before starting Python to reproduce the thread limits. The data source is [Handshake AI Research, StudentBench](https://huggingface.co/datasets/handshake-ai-research/studentbench/tree/304c8d63c726e72b60510bba3a44454fc0726721). Follow the source terms and credit the dataset creators.

Check `outputs/session_split.csv` for 1,283 training, 428 calibration and 428 test sessions. The fixed split uses test seed 20261103 and calibration seed 20261104. Check the 30-minute mean absolute errors in `outputs/model_metrics.csv` against A01. M0 and M3 give 3.0650 and 3.1086 points on the fixed test set. For A07, pool the 14 held-out presets by session. The corresponding errors are 3.2271 and 3.3249.

## Extended analyses and scope

The executable grids and model definitions are in `Prediction_Pipeline/scripts/`. See `docs/STATISTICAL_ANALYSIS_PLAN_FIXED.md` and `docs/ROBUSTNESS_PLAN.md` inside that directory. For the extended analyses, run prepare_frozen_encoder.py before advanced_analysis.py and use robustness_analysis.py for sensitivity analyses. The encoder revision and weight checksum are in `docs/FROZEN_ENCODER_PIN.json`.

The archived reporting and provenance scripts in `Code/` expect the original project layout, locally generated fitted records and additional audit archives. The original orchestration scripts also expect the upstream StudentBench verification code. These external dependencies are unnecessary for the standalone color plotting command. The original paper's strict numerical checks remain separate from the GRE prediction study.

Do not publish local dialogue, session identifiers, individual predictions, fitted models, weights, caches or system logs. This repository includes aggregate results and code only.
