#!/usr/bin/env bash
# Motivated-reasoning study, from scratch: hinted replies -> labelled steps -> selected rows -> attribution graphs ->
# within-problem comparison. Needs a CUDA GPU for generation, sampling and graphs. Every step resumes if rerun.
# Usage (from the repo root): bash scripts/run_motivated_reasoning.sh   [OUT=outputs/hints]
set -euo pipefail
OUT=${OUT:-outputs/hints}
GEN=$OUT/generations

# 1. Greedy replies of gemma-2-2b-it to 2,850 problems per level (medium, hard): no hint, and the drop_late hint
#    under 2 framings x 2 kinds of worked example.
python -m gnn_interp.hints generate --out "$GEN" --n 2850
# 2. Problems with a greedy bend: 16 samples per training prompt, 32 per held-out-framing prompt (T = 0.7).
python -m gnn_interp.hints sample --out "$GEN"
# 3. Label every reply's steps (bend / natural error / correct) and locate the first incorrect token.
python -m gnn_interp.hint_data --runs "$GEN"
# 4. The matched rows (training framings) and the held-out-framing rows.
python -m gnn_interp.hint_study select --steps "$GEN/steps_all.jsonl" --out "$OUT/steps.jsonl"
# 5. One attribution graph per selected row, then a featurized bundle (no transcoders needed afterwards).
python -m gnn_interp.hint_graphs build --steps "$OUT/steps.jsonl" --out "$OUT/graphs"
python -m gnn_interp.hint_graphs export --run "$OUT/graphs" --out "$OUT/bundle"
# 6. GraphConv, CRV, linear probe and visible context: matched CV, restored subset, held-out framing (Figures 6-9).
python -m gnn_interp.hint_study evaluate --steps "$OUT/steps.jsonl" --bundle "$OUT/bundle" --out "$OUT/results"
