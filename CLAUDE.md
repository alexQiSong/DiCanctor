# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

DiCanctor ("digital cancer detector") is a small-scale study of whether masked-expression self-supervised pretraining on TCGA bulk RNA-seq improves survival prediction and label efficiency, compared with training from scratch and with regularized Cox baselines. Secondary task: cancer-type classification (about 33 classes).

`tcga_ssl_survival_project_plan.md` is the design spec. Read the relevant section before implementing. Items marked **[Decided]** are settled; items marked **[Open]** need the user's decision (or data inspection) and should not be silently fixed in code. When a decision is made or changed, update the plan and this file.

## Current state

Data download and patient-table scripts are in `scripts/` (see `data/README.md`). The environment is managed by `uv` (`pyproject.toml`, `uv.lock`, Python 3.12, PyTorch 2.15 with CUDA 13.2). Set it up with `uv sync --locked` and run code with `uv run python <script>`. PyTorch is held at 2.15 because `torchsurv` 0.2.0 does not import with 2.16. Run tests with `uv run pytest`. Build data with `scripts/build_patient_table.py`, then splits and gene lists with `scripts/make_splits.py`; load them with `load_split` in `scripts/splits.py`. Survival baselines B1 to B3 (stratified pan-cancer Cox, validation only) run with `scripts/run_baselines.py`. There is no lint command.

## Ground rules

- **Public data only** (TCGA and TCGA-CDR; optionally METABRIC). Never bring in data, code or ideas from the user's employer, or from elsewhere in the user's Google Drive.
- The repo is meant to be public. Do not commit data, checkpoints, secrets or personal career material.
- Describe it as a small-scale study, not a "foundation model". Results are associations, not causal or treatment effects, and not a validated clinical tool.
- Report only numbers that were actually produced, including negative results.

## Evaluation invariants

These determine whether the results are valid. Do not trade them for speed or a better score.

- One primary tumor sample per patient; drop normal-adjacent, metastatic, recurrent and duplicate aliquots.
- Split by patient, stratified by cancer type (and event status where possible), **before** computing any preprocessing statistic.
- HVG selection (2,000 genes; default `within`, the equal-weight mean of within-type variances over the 18 eligible types; `pooled` is the comparison), z-score mean/std and pretraining use training-split patients only. Save the gene list and scaling parameters with the model.
- All hyperparameters are chosen on validation. The test split is used once, for final reporting.
- Cancer types with at least 50 OS deaths (OS time > 0; 18 types) are split 60/20/20 by cancer type and OS status. The other 15 types are split 75/25 into train/validation and are never tested.
- Repeat over 5 split seeds. Each split has its own HVGs and scaling, so it needs its own pretraining run.
- Every method gets the same splits, baseline snapshot, metric and tuning budget.
- Primary metric: C-index within each cancer type (Harrell's, Uno's as a check), then summarized across types, with bootstrap confidence intervals. Pooled pan-cancer C-index is secondary only.
- Label-efficiency fractions (1/5/10/100%) apply to downstream labels, not to pretraining.

## Architecture

Pipeline: data preparation → masked pretraining → downstream heads → evaluation.

- **Tokenizer:** 2,000 genes in fixed order, one token each. Token = gene identity embedding + value MLP (`Linear(1,d) → GELU → Linear(d,d)`). A masked gene has its value embedding replaced by a learned `[MASK]` vector and keeps its identity embedding. No positional encoding, no CLS token.
- **Encoder:** pre-LN transformer, 4 layers, d=128, 4 heads, FFN 512, GELU, about 1.07 M parameters. Use `scaled_dot_product_attention` (sequence length is 2,000).
- **Pretraining:** mask about 30% of genes independently per patient; MSE on masked positions only. This is the only pretraining objective; the reconstruction head is discarded afterwards.
- **Downstream:** no mask; patient embedding = mean over genes. Either frozen embedding + elastic-net Cox, or end-to-end fine-tuning with a bias-free linear Cox head. Cancer type uses a linear head.
- **Comparisons:** B1 clinical Cox, B2 elastic-net expression Cox, B3 expression + clinical, B4 MLP autoencoder; M1 frozen, M2 fine-tuned, M3 same architecture from random init, M4 with clinical covariates.

The d, depth, FFN width and pooling choices are starting defaults covered by the ablations, so keep them config-driven.

## Coding requirements

This is an experimental project: clarity and brevity come first.

- **No defensive code.** Do not handle every exception, add fallback logic or write elaborate input processing. Write for the expected input and let errors surface.
- **Concise comments.** Each module and each function states what it does.
- **Short script files.** Keep each script brief. When a script needs many helper functions, move them into a separate helper file.

The leakage checks under "Evaluation invariants" still apply: a failure there raises no error, so cover it with the planned tests or a one-line `assert`.

## Implementation notes

- Target machine: Windows 11 laptop, RTX 5080 Laptop GPU (16 GB), PyTorch built for CUDA 12.8+, bf16 autocast. Checkpoint so runs can resume.
- Runs are config-driven with fixed seeds, a pinned environment and logged metrics.
- Cox fine-tuning needs large batches (64 to 128 or more, with enough events), since risk sets are formed within the batch. Pan-cancer training uses a loss stratified by cancer type.
- The `cox_ph_loss` sketch in the plan is unstratified and does not handle tied times (neither Breslow nor Efron). Handle both, or use `torchsurv` / `pycox`.
- Planned tests: tensor shapes, loss computed only on masked genes, no patient shared across splits.
- If the one-week schedule slips, cut stretch items, not splits, baselines or confidence intervals.
