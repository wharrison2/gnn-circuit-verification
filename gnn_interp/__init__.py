"""Graph neural networks on attribution graphs: detecting arithmetic errors and motivated reasoning in Gemma 2 2B.

Data (GPU):
    problems        -- arithmetic problem generation, few-shot prompts, step grading (labels).
    gemma           -- Gemma 2 2B + GemmaScope transcoders: generate, locate steps, probabilities, residuals.
    attribution     -- build, prune and store attribution graphs per labelled step; the dataset manifest.
    arithmetic_data -- the arithmetic-error dataset (generate replies, then graphs).
    hints           -- motivated-reasoning replies: prompts with a suggested wrong answer, greedy and sampled.
    hint_data       -- label reply steps (bend / natural error / correct) and find the first incorrect token.
    hint_graphs     -- attribution graphs of reply steps, and a self-contained featurized bundle.
Models and evaluation:
    graph_data      -- circuit-tracer graphs to PyG Data (node features, decoder PCA, normalization, ablations).
    models          -- the GraphConv classifier (and the DeepSets ablation).
    train           -- training loop, seed ensembles, problem-grouped cross-validation.
    baselines       -- non-GNN detectors: graph size, operands, CRV statistics, linear probe.
    metrics         -- AUROC, AUPR, FPR@95TPR, accuracy, precision, recall.
    study           -- the arithmetic-error study (every method on the same folds, ablations, transfer).
    hint_study      -- the motivated-reasoning study (row selection, within-problem AUROC, held-out framing).
    figures         -- the report's figures and Table 1.
    jsonl           -- small file helpers (jsonl rows, atomic saves).
"""
import os

# transformers probes for TensorFlow on import; a broken system TF install (e.g. anaconda)
# segfaults. We never use TF, so disable the probe before anything imports transformers.
os.environ.setdefault("USE_TF", "0")
