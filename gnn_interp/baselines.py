"""Non-GNN baselines, each a ``train.FitPredict`` factory over a list of PyG ``Data`` (or a feature matrix).

Features are extracted once into a matrix; every factory then only slices rows by index, so ``grouped_cv`` runs
all baselines on identical problem-grouped folds. Positive class = label 1.

    graph_size  logistic regression on the pruned graph's node and edge counts
    operands    difficulty features of the step's text (operands, digit counts, operators; never the answer) + GBM
    crv         CRV (Zhao et al. 2026): hand-built statistics of the attribution graph + gradient boosting
    probe       ``probe_model``: logistic regression on the residual stream (``study`` picks the layer)

The confidence baselines need no fitting (``study.fixed_scores``).
"""
from __future__ import annotations

import re

import networkx as nx
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .graph_data import ERROR, FEATURE, LOGIT, TOKEN
from .train import FitPredict


# --------------------------------------------------------------------------------------------
# Shared wrappers
# --------------------------------------------------------------------------------------------

def _labels(data_list) -> np.ndarray:
    return np.array([d.y.item() for d in data_list]).astype(int)


def matrix_fit_predict(X: np.ndarray, y: np.ndarray, make_model) -> FitPredict:
    """FitPredict over precomputed rows ``X``: fit ``make_model(seed)`` on train rows, return P(y=1).

    Columns with no value (all NaN) in the train rows are dropped: they carry no information, and
    scikit-learn >= 1.9 gradient boosting raises on them.
    """
    def fit_predict(train_idx, test_idx, seed):
        keep = ~np.isnan(X[train_idx]).all(0)
        model = make_model(seed).fit(X[train_idx][:, keep], y[train_idx])
        return model.predict_proba(X[test_idx][:, keep])[:, 1]
    return fit_predict


def _logreg(seed: int):
    return make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000,
                                                              random_state=seed))


def _gbm(seed: int):
    # no internal early stopping: its random validation split would not be grouped by problem
    return HistGradientBoostingClassifier(class_weight="balanced", early_stopping=False, random_state=seed)


def logreg_on_columns(data_list, columns) -> FitPredict:
    """Logistic regression on ``columns(d) -> sequence of floats`` computed per graph."""
    X = np.array([np.asarray(columns(d), dtype=float) for d in data_list])
    return matrix_fit_predict(X, _labels(data_list), _logreg)


# --------------------------------------------------------------------------------------------
# 1. Graph size
# --------------------------------------------------------------------------------------------

def graph_size_baseline(data_list) -> FitPredict:
    """Logistic regression on (log) node and edge counts of the pruned graph."""
    return logreg_on_columns(data_list, lambda d: np.log1p([d.num_nodes, d.edge_index.shape[1]]))


# --------------------------------------------------------------------------------------------
# 2. Operands (text-only difficulty control)
# --------------------------------------------------------------------------------------------

_NUM = re.compile(r"(?<![\d.])-?\d+(?:\.\d+)?")  # "12-3" -> 12, 3 (not -3)
_ARITH = r"[\d.+\-*/×÷() ]*"  # arithmetic characters (no newline)
_LEAD, _TRAIL = re.compile("^" + _ARITH), re.compile(_ARITH + "$")


def _clean(text: str) -> str:
    """Thousands separators removed (``619,108`` -> ``619108``, as the grader reads them) and ``−`` as ``-``."""
    return re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text).replace("−", "-")


def _numbers(text: str, k: int) -> list[float]:
    """First ``k`` numbers in ``text``, NaN-padded."""
    nums = [float(s) for s in _NUM.findall(text)][:k]
    return nums + [np.nan] * (k - len(nums))


def _carry(a: float, b: float, op: str) -> float:
    """1 if a digit-wise ``a + b`` carries / ``a - b`` borrows (non-negative integers), else 0; NaN otherwise."""
    if op not in "+-" or np.isnan(a) or np.isnan(b) or a % 1 or b % 1 or a < 0 or b < 0:
        return np.nan
    a, b = int(a), int(b)
    c = anyc = 0  # running carry / borrow, and whether one ever occurred
    while a or b:
        x, y = a % 10, b % 10
        c = int(x + y + c >= 10) if op == "+" else int(x - y - c < 0)
        anyc |= c
        a, b = a // 10, b // 10
    return float(anyc)


def difficulty_features(line: str, prev_line: str = "", step_idx: int = 0, k: int = 4) -> np.ndarray:
    """Problem-difficulty features that never see the step's answer.

    Uses only the expression before the step's last ``=`` (in ``prev_line`` + ``line``, so a step ``= 42 + 5``
    reads its operands from ``prev_line``): the first ``k`` operands and their digit
    lengths, operator counts (+ - * /), carry / borrow flag of the first binary operation, the number
    of operations remaining on the right of the ``=`` (count only, not its numbers), and ``step_idx``.
    """
    line, prev_line = _clean(line), _clean(prev_line)
    parts = (prev_line + "\n" + line).split("=")
    lhs = _TRAIL.search(parts[-2].strip()).group() if len(parts) > 1 else line
    rhs = _LEAD.search(parts[-1].strip()).group() if len(parts) > 1 else ""
    nums = _numbers(lhs, k)
    ops = lhs.replace("×", "*").replace("÷", "/")
    counts = [len(re.findall(r"(?<=[\d)\s])\s*" + re.escape(o) + r"(?=\s*[\d(])", ops)) for o in "+-*/"]
    first_op = next((o for o in "+-" if o in ops and counts["+-".index(o)] == sum(counts)), "")
    return np.array(nums + [len(str(abs(int(x)))) if not np.isnan(x) and x % 1 == 0 else np.nan for x in nums] +
                    counts + [_carry(nums[0], nums[1], first_op) if first_op else np.nan,
                              len(re.findall(r"(?<=[\d)\s])\s*[-+*/×÷]\s*(?=[\d(])", rhs)), step_idx], dtype=float)


def operand_baseline(data_list) -> FitPredict:
    """Difficulty control (``difficulty_features``, no answer, no graph) + GBM.

    The real confound control: does problem difficulty alone predict the model's errors?
    """
    # line_idx (hint bundles): the line's place in the reply; step_idx there only indexes the problem's records
    X = np.array([difficulty_features(d.line, getattr(d, "prev_line", ""), getattr(d, "line_idx", getattr(d, "step_idx", 0)))
                  for d in data_list])
    return matrix_fit_predict(X, _labels(data_list), _gbm)


# --------------------------------------------------------------------------------------------
# 3. CRV-style graph statistics
# --------------------------------------------------------------------------------------------

def _stats(v) -> list[float]:
    """[mean, max, std] of a 1-d tensor (zeros if empty)."""
    return [v.mean().item(), v.max().item(), v.std(unbiased=False).item()] if len(v) else [0.0] * 3


def logit_stats(d) -> list[float]:
    """Top-token probability and entropy of the (renormalised) top-k logit distribution."""
    p = d.logit_probs[0].double()
    q = p / p.sum().clamp_min(1e-12)
    return [p[0].item(), -(q * q.clamp_min(1e-12).log()).sum().item()]


def topo_features(d, n_sample: int = 50, seed: int = 0) -> list[float]:
    """Topological statistics of the pruned directed graph (CRV App. C.1), 8 values:

    density; degree centrality (mean, max; in + out degree / (n - 1)); betweenness centrality (mean,
    max; edge length 1 / |weight|); number of weakly connected components; average shortest path
    length in the largest weakly connected component (undirected, hops); shortest directed path
    (hops) from any input-token node to any logit node (NaN if none).

    For speed, betweenness uses ``n_sample`` sampled source nodes (``nx`` k-sampling, fixed ``seed``,
    an approximation) and the average path length averages BFS distances from ``n_sample`` sampled
    nodes (seeded).
    """
    n = d.num_nodes
    G = nx.DiGraph()
    G.add_nodes_from(range(n))
    src, dst = d.edge_index.tolist()
    G.add_weighted_edges_from(((u, v, 1 / max(abs(w), 1e-12)) for u, v, w in zip(src, dst, d.edge_weight.tolist())
                               if u != v), weight="length")
    deg = np.array([deg for _, deg in G.degree()]) / max(n - 1, 1)
    bc = np.array(list(nx.betweenness_centrality(G, k=min(n_sample, n), weight="length", seed=seed).values()))
    comps = list(nx.weakly_connected_components(G))
    big = G.subgraph(max(comps, key=len)).to_undirected()
    rng = np.random.default_rng(seed)
    nodes = list(big)
    srcs = rng.choice(nodes, min(n_sample, len(nodes)), replace=False)
    dists = [x for s in srcs for x in nx.single_source_shortest_path_length(big, int(s)).values() if x > 0]
    t = d.node_type.tolist()
    ends = {i for i, k in enumerate(t) if k == LOGIT}
    hops = nx.multi_source_dijkstra_path_length(G, {i for i, k in enumerate(t) if k == TOKEN}, weight="hop")
    return [nx.density(G), deg.mean(), deg.max(), bc.mean(), bc.max(), len(comps),
            float(np.mean(dists)) if dists else np.nan,
            float(min((hops[i] for i in ends if i in hops), default=np.nan))]


def crv_features(d, n_layers: int = 26, with_logit_stats: bool = True) -> np.ndarray:
    """Hand-built CRV-style statistics of one graph.

    CRV's feature list (Zhao et al., arXiv 2510.09312, App. C.1): node-type counts; activation and
    influence statistics; per-layer feature counts; edge-weight statistics; global topology (density,
    degree and betweenness centrality, connected components, path lengths; ``topo_features``); and,
    optionally, logit statistics (top-token probability, entropy). Ours, per piece:

    Per node type: count. Feature nodes: stats of activation and influence, counts per layer
    (``n_layers + 2`` bins: embedding, layers, logits). Error nodes: stats of influence and
    error norm. Token nodes: influence stats. Edges: the max |raw weight| (``w_scale``), then per
    source node type count, mean signed weight and stats of |weight|, and the in-weight of the top-1
    logit node (weights scaled to max |w| = 1). Then ``topo_features`` (NaN where undefined), and
    optionally ``logit_stats``.
    """
    t, x, w = d.node_type, d.x, d.edge_weight
    f = [(t == k).sum().item() for k in (FEATURE, ERROR, TOKEN, LOGIT)]
    feat, err, tok = (x[t == k] for k in (FEATURE, ERROR, TOKEN))
    f += _stats(feat[:, 0]) + _stats(feat[:, 1]) + _stats(err[:, 0]) + _stats(err[:, 1]) + _stats(tok[:, 0])
    layers = d.layer_idx[t == FEATURE].clamp(max=n_layers + 1)
    f += np.bincount(layers.numpy(), minlength=n_layers + 2).tolist()
    f.append(d.w_scale.item())
    src_type = t[d.edge_index[0]]
    for k in (FEATURE, ERROR, TOKEN):
        wk = w[src_type == k]
        f += [len(wk), wk.mean().item() if len(wk) else 0.0] + _stats(wk.abs())
    into_anchor = w[d.edge_index[1] == d.anchor_index[0]]
    f += [into_anchor.abs().sum().item(), into_anchor.sum().item(), len(into_anchor)]
    f += topo_features(d)
    if with_logit_stats:
        f += logit_stats(d)
    return np.array(f, dtype=float)


def crv_matrix(data_list, with_logit_stats: bool = True, n_layers: int = 26) -> np.ndarray:
    return np.stack([crv_features(d, n_layers, with_logit_stats) for d in data_list])


def crv_matrix_fit_predict(X: np.ndarray, y: np.ndarray) -> FitPredict:
    """Gradient boosting (``_gbm``) on a precomputed ``crv_matrix`` (slow on large graphs: build it once)."""
    return matrix_fit_predict(X, y, _gbm)


# --------------------------------------------------------------------------------------------
# 4. Residual-stream probe
# --------------------------------------------------------------------------------------------

def probe_model(C: float = 0.01):
    """``make_model`` of the residual probe: standardised, class-balanced L2 logistic regression."""
    return lambda seed: make_pipeline(StandardScaler(),
                                      LogisticRegression(C=C, class_weight="balanced", max_iter=2000))
