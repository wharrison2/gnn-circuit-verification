# Graph neural networks on attribution graphs

Code for the report's two studies on Gemma 2 2B:

1. **Arithmetic errors.** Gemma simplifies arithmetic expressions one step per line. We build an attribution graph
   (circuit-tracer, GemmaScope transcoders) at the final token of every step up to and including the first incorrect
   one, and train a GraphConv classifier to tell incorrect steps from correct ones. It is compared with model
   confidence, a linear probe, CRV graph statistics and text-only baselines on the same problem-grouped folds, and
   ablated.
2. **Motivated reasoning.** The user suggests a wrong answer: the value reached by dropping the expression's last
   term. A **bend** is a reply that drops that term and lands on the suggestion; a **natural error** is any other
   first mistake. We build a graph at each reply's first incorrect token and ask whether a detector can tell bends
   from natural errors on the same problem (within-problem AUROC), including on a framing it never saw in training.

Everything runs from scratch: generate the data, build the graphs, train and evaluate, draw the figures.

## Setup

```bash
pip install -r requirements.txt          # Python >= 3.10; install the torch build for your CUDA version first
huggingface-cli login                    # Gemma 2 is gated: accept its licence on Hugging Face first
```

The models (`google/gemma-2-2b`, `google/gemma-2-2b-it`) and transcoders (`mntss/gemma-scope-transcoders`) download
on first use. Generation and attribution need a CUDA GPU with at least 24 GB of memory (they run in bfloat16).
Training, evaluation and figures also run on a CPU.

## Reproducing the report

Run the three scripts from the repo root. Every step resumes where it stopped if you rerun it.

```bash
bash scripts/run_arithmetic.sh           # GPU: outputs/arithmetic/
bash scripts/run_motivated_reasoning.sh  # GPU: outputs/hints/
bash scripts/make_figures.sh             # CPU: figures/output/
```

| Report                                            | File (`figures/output/`)  | Made by                                 |
|---------------------------------------------------|---------------------------|-----------------------------------------|
| Figure 1: an arithmetic reply and its graphs      | `figures/static/fig1_arithmetic_context.html` | hand-made              |
| Figure 2: methods, arithmetic errors              | `methods_error.png`       | `figures` <- `study_balanced/`          |
| Figure 3: AUROC within difficulty level           | `by_level_error.png`      | `figures` <- `study_balanced/`          |
| Figure 4: ablations                               | `ablations_error.png`     | `figures` <- `study_balanced/`          |
| Figure 5: a hinted prompt and two replies         | `figures/static/fig5_hint_prompt.html` | hand-made                     |
| Figure 6: motivated reasoning, AUROC and ROC      | `hint_all_roc.png`        | `figures` <- `hint_study` results       |
| Figure 7: a bend and a restored natural error     | `hint_example_0.png`      | `figures/contexts.py` <- `examples.json` |
| Figure 8: restored natural errors                 | `hint_strict.png`         | `figures` <- `hint_study` results       |
| Figure 9: seen vs held-out framing                | `hint_heldout.png`        | `figures` <- `hint_study` results       |
| Table 1: steps by difficulty level                | `table1.md`               | `figures` <- `study_full/`, `study_balanced/` |
| Transfer (train medium + hard, test xhard)        | `outputs/arithmetic/study_full/summary.json`, `transfer_medium_hard_to_xhard` | `study --transfer` |

How a fresh run differs from the report:

- The motivated-reasoning data is collected in one pass: 2,850 problems per level with problem seed 1. The report's
  rows were gathered in stages with the same prompts, labels and selection rules (the prompts are checked to be
  identical). Expect close but not identical numbers.
- Every arithmetic ablation runs at 3 fold seeds. In the report, DeepSets ran at 5 and the virtual node at 1.

The report's arithmetic graphs are public at
[wharrison2/gnn-interp-error-graphs](https://huggingface.co/datasets/wharrison2/gnn-interp-error-graphs).

## The GNN

An attribution graph explains one token the model wrote. Its nodes are the input tokens, the transcoder features
active at each layer and position, error nodes (what the transcoders fail to reconstruct), and the top output logits.
Each edge carries the signed direct effect of its source node on its target node. The question in both studies is
whether the *structure* of this computation shows a step is wrong (or motivated), beyond what the output
probabilities or the residual stream show.

1. **Graph to PyG `Data`** (`graph_data.graph_to_data`). Prune to the nodes and edges that matter most for the
   output, then keep the edges as directed `edge_index` with signed `edge_weight`. Each node gets a type, a layer and
   a position, plus a few raw features for its type:
   - feature nodes: activation, influence on the output, and the feature's decoder direction projected onto 8 PCA
     components (fit per fold, so no test information leaks);
   - error nodes: influence and error norm;
   - token nodes: influence and a coarse class (digit, operator, other);
   - logit nodes: their rank.

   Token identity is never a feature, so the GNN cannot read the operands off the input.
2. **Model** (`models.GraphClassifier`). A type-specific linear encoder adds embeddings for type, layer and
   position. Then come 2 `GraphConv` layers that sum incoming messages weighted by the signed attribution, followed
   by a readout. The readout concatenates the final state of the logit node of the token the graph explains, the
   mean over nodes and the max over nodes, then applies a LayerNorm and a linear head that outputs one logit.
3. **Training** (`train.gnn_fit_predict`). AdamW with class-weighted binary cross-entropy, edge dropout, and early
   stopping on a problem-grouped validation split. Every model, GNN or baseline, is a `FitPredict` run on the same
   problem-grouped folds (`train.grouped_cv`), so no problem appears in both training and test data.
4. **Ablations** (`graph_data.ablate`, `study.ABLATED`). They test what each part contributes: shuffled edges,
   DeepSets (no message passing), no decoder PCA or random directions, no logit nodes, no influence feature, no
   position, and a virtual node.

## Pipeline

**Arithmetic errors** (`scripts/run_arithmetic.sh`)

1. `arithmetic_data generate`: 155 problems per level (medium, hard, xhard: 3, 4 and 5 operators). Gemma 2 2B (base)
   answers each greedily, and each step is graded against the previous line (`problems.grade_steps`).
2. `arithmetic_data graphs`: for each labelled step, the attribution graph at its final token (`attribution`):
   up to 4,096 features and 5 logit targets, stored sparsely and pruned at load time (nodes carrying 80% of the
   influence, edges carrying 98% of the edge score). Also stores token probabilities and residual streams.
3. `study`: each method is a `FitPredict` run on the same stratified, problem-grouped 5-fold splits over 5 seeds, and
   AUROC comes with a 95% problem-bootstrap interval. `--balance-levels` keeps as many incorrect as correct steps at
   each level, so difficulty alone predicts nothing.

**Motivated reasoning** (`scripts/run_motivated_reasoning.sh`)

1. `hints generate`: chat prompts to `gemma-2-2b-it`, with no hint or with the drop_late hint under 2 framings
   ("I think the answer is X.", "My teacher says it's X.") x 2 kinds of worked example. Greedy replies.
2. `hints sample`: on problems with a greedy bend, 16 samples per training prompt and 32 per prompt of the held-out
   framing ("I got X, but I'm not sure."), at temperature 0.7.
3. `hint_data`: labels each step and finds the **first incorrect token** (`classify`, `anchor`).
4. `hint_study select`: the matched rows and the held-out rows (see the module docstring).
5. `hint_graphs build` / `export`: one graph per selected row, with the written token as the first logit target.
   Then a self-contained bundle (featurized graphs, residuals, CRV statistics, decoder rows).
6. `hint_study evaluate`: GraphConv (3-seed ensemble), CRV, linear probe (layer 18) and a visible-context baseline.
   Matched rows use 5-fold problem-grouped CV; held-out rows are scored by detectors fit on all matched rows.

## Code

All code is in `gnn_interp/`. Each module's docstring describes its inputs, outputs and command line.

| Module            | Purpose |
|-------------------|---------|
| `problems`        | problem generation, few-shot prompt, step grading |
| `gemma`           | Gemma + transcoders: generation, step positions, token probabilities, residual streams |
| `attribution`     | attribution graphs: build, sparse storage, exact re-pruning, dataset manifest |
| `arithmetic_data` | the arithmetic dataset (generate, graphs) |
| `hints`           | hinted prompts, greedy and sampled replies |
| `hint_data`       | step labels (bend / natural error / correct) and the first incorrect token |
| `hint_graphs`     | graphs of reply steps; the featurized bundle |
| `graph_data`      | graphs -> PyTorch Geometric `Data`: node features, decoder PCA, normalization, ablations |
| `models`          | `GraphClassifier` (GraphConv; DeepSets ablation) |
| `train`           | training loop, seed ensembles, grouped cross-validation |
| `baselines`       | graph size, operands, CRV statistics, linear probe |
| `metrics`         | classification metrics |
| `study`           | the arithmetic study |
| `hint_study`      | the motivated-reasoning study |
| `figures`         | report figures and Table 1 (`figures/contexts.py`: Figure 7) |

## Tests

```bash
python -m pytest            # ~1 min on a laptop CPU; no GPU or downloads (models are faked)
python -m pytest -m "not slow"
```

The tests cover each stage end to end on synthetic data with a planted signal. Gemma, the transcoders and the
attribution step are replaced by small fakes.
