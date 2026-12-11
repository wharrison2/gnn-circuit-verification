#!/usr/bin/env bash
# Arithmetic-error study, from scratch: generate replies -> attribution graphs -> cross-validated comparison.
# Needs a CUDA GPU for the first two steps. Every step resumes where it stopped if rerun.
# Usage (from the repo root): bash scripts/run_arithmetic.sh   [OUT=outputs/arithmetic]
set -euo pipefail
OUT=${OUT:-outputs/arithmetic}

# 1. 155 problems per level (medium, hard, xhard); Gemma 2 2B (base) simplifies each step by step; steps graded.
python -m gnn_interp.arithmetic_data generate --out "$OUT/generations"
# 2. One attribution graph per labelled step (at the step's final token), plus line probabilities and residuals.
python -m gnn_interp.arithmetic_data graphs --steps "$OUT/generations" --out "$OUT/dataset"
# 3. Every method and ablation on the level-balanced rows (Figures 2-4; 5 fold seeds, ablations 3).
python -m gnn_interp.study --run "$OUT/dataset" --out "$OUT/study_balanced" --cache "$OUT/study_cache" --balance-levels
# 4. The main methods on every row, and training on medium + hard / testing on xhard (Table 1, transfer numbers).
python -m gnn_interp.study --run "$OUT/dataset" --out "$OUT/study_full" --cache "$OUT/study_cache" --no-ablations \
    --transfer
