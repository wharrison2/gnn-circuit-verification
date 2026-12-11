"""The arithmetic-error study: GraphConv vs baselines and ablations, every method on the same problem-grouped folds.

    python -m gnn_interp.study --run outputs/arithmetic/dataset --out outputs/arithmetic/study_balanced --balance-levels
    python -m gnn_interp.study --run outputs/arithmetic/dataset --out outputs/arithmetic/study_full --transfer \
        --no-ablations

``--run`` is an ``arithmetic_data graphs`` directory (``manifest.jsonl``, ``graphs/``, ``records/`` with line
probabilities, ``resid/``). Rows: the labelled computing steps (restatements and repeated lines are left out), one
graph each at the step's final token. Each method is a ``train.FitPredict``; ``train.grouped_cv`` runs them all on
the same folds per seed (5-fold, stratified, grouped by problem; 5 fold seeds, 3 for the ablations):

    confidence  conf_final (1 - probability of the line's final token), conf_min (1 - probability of its
                least-confident token); no training
    text        operands: difficulty features + GBM (no answer, no graph)
    probe       logistic regression on the residual stream at the graph's last input (layer ``PROBE_LAYER``)
    graph stats graph_size; crv: CRV-style statistics + gradient boosting
    gnn         graphconv: decoder-PCA node features fit per fold
    stack       conf_min+graphconv: logistic regression on both out-of-fold scores
    ablations   deepsets (no message passing), with and without decoder PCA; graphconv with shuffled edges, without
                decoder PCA, with random decoder directions, without logit nodes, without influence columns, without
                layer/position embeddings, with a virtual node

``--balance-levels`` keeps as many incorrect as correct steps at each difficulty level (``balanced_rows``), so the
level predicts nothing. ``--transfer`` also trains on medium + hard and tests on xhard. Each method's folds are
checkpointed in ``cv/<method>-<config hash>.jsonl``, so an interrupted run resumes; the loaded rows and their CRV
statistics are cached in ``--cache`` (default ``--out``). Writes ``summary.json`` (updated
after each method) and ``oof.jsonl`` (per row: seed-averaged out-of-fold score of every method).
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import hashlib
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from torch_geometric.data import Data

from . import baselines, gemma, graph_data, jsonl
from .arithmetic_data import LEVELS
from .train import TrainConfig, ensemble, gnn_fit_predict, grouped_cv, summarize

N_PCA, PROBE_LAYER = 8, 18  # probe layer: the best one in a pilot sweep over layers
LEVEL_OF_OPS = {v["n_ops"]: k for k, v in LEVELS.items()}
MAIN = ("conf_final", "conf_min", "operands", "probe", "graph_size", "crv", "graphconv", "conf_min+graphconv")
ABLATED = ("deepsets", "deepsets_no_pca", "graphconv_shuffled_edges", "graphconv_no_pca", "graphconv_random_pca",
           "graphconv_no_logits", "graphconv_no_influence", "graphconv_no_position", "graphconv_vn")
# ABLATED run at --ablation-seeds; the figures compare each with graphconv averaged over the same fold seeds
TRANSFER = ("conf_min", "operands", "probe", "crv", "graphconv")


@dataclass
class StudyData:
    """The study's rows and per-row inputs of the baselines."""

    data: list          # PyG ``Data`` (``graph_data.load_dataset``), pruned at the study's thresholds
    y: np.ndarray       # label (arithmetic: 1 = incorrect step)
    groups: np.ndarray  # problem IDs: folds never split a problem
    level: np.ndarray
    p_final: np.ndarray  # probability of the token the graph explains
    p_min: np.ndarray    # lowest probability over the line's tokens
    resid: np.ndarray    # (n, n_layers + 1, d_model) residual stream at the graph's last input position
    info: dict | None = None  # extra per-row fields (motivated-reasoning rows: ``hint_study``)
    crv: np.ndarray | None = None  # precomputed ``crv_matrix`` (optional)


def resid_at(sd: StudyData, layer: int) -> np.ndarray:
    """(n, d) float32 residual stream at hidden-state index ``layer`` (0 = embeddings)."""
    return sd.resid[:, layer].astype(np.float32)


def balanced_rows(sd: StudyData, seed: int = 0) -> np.ndarray:
    """Sorted row indices with equally many incorrect and correct steps at each level: every row of the
    level's rarer label and a random sample of the other's."""
    rng = np.random.default_rng(seed)
    keep = []
    for lv in np.unique(sd.level):
        by_label = [np.flatnonzero((sd.level == lv) & (sd.y == v)) for v in (0, 1)]
        n = min(map(len, by_label))
        keep += [rng.choice(idx, n, replace=False) for idx in by_label]
    return np.sort(np.concatenate(keep))


def subset(sd: StudyData, rows) -> StudyData:
    """``sd`` restricted to ``rows`` (the graphs are shared, not copied)."""
    rows = np.asarray(rows)
    take = lambda a: None if a is None else np.asarray(a)[rows]  # noqa: E731
    return dataclasses.replace(sd, data=[sd.data[i] for i in rows], y=sd.y[rows], groups=sd.groups[rows],
                               level=sd.level[rows], p_final=sd.p_final[rows], p_min=sd.p_min[rows],
                               resid=sd.resid[rows], crv=take(sd.crv),
                               info=None if sd.info is None else {k: take(v) for k, v in sd.info.items()})


def level_of(problem_id: str) -> str:
    """Difficulty level from a problem ID (``op{n_ops}_...``)."""
    return LEVEL_OF_OPS[int(problem_id.split("_")[0][2:])]


def load_study(run: Path, token_classes: torch.Tensor, anchor: str = "final", node_threshold: float = 0.8,
               edge_threshold: float = 0.98) -> StudyData:
    """Rows of an ``arithmetic_data graphs`` directory at ``anchor``, with line probabilities and residuals."""
    data = graph_data.load_dataset(run / "manifest.jsonl", run / "records", token_classes, N_PCA,
                                   node_threshold=node_threshold, edge_threshold=edge_threshold, anchor=anchor)
    recs, resids, p_final, p_min, resid = {}, {}, [], [], []
    for d in data:
        pid = d.problem_id
        if pid not in recs:
            recs[pid] = torch.load(run / "records" / f"{pid}.pt", weights_only=False)
            r = torch.load(run / "resid" / f"{pid}.pt", weights_only=False)
            resids[pid] = {(int(i), a): k for k, (i, a, _) in enumerate(r["keys"])}, r["resid"]
        lp = recs[pid]["steps"][d.step_idx]["line_probs"]
        p_final.append(lp[-1])
        p_min.append(min(lp))
        index, r = resids[pid]
        resid.append(r[index[(d.step_idx, anchor)]])
    groups = np.array([d.problem_id for d in data])
    return StudyData(data, np.array([int(d.y.item()) for d in data]), groups,
                     np.array([level_of(p) for p in groups]), np.array(p_final), np.array(p_min),
                     torch.stack(resid).numpy())


def token_classes(cache: Path) -> torch.Tensor:
    """``gemma.token_class_table`` for Gemma's tokenizer (no model load), cached in ``cache``."""
    if cache.exists():
        return torch.load(cache)
    from transformers import AutoTokenizer

    table = gemma.token_class_table(AutoTokenizer.from_pretrained(gemma.MODEL_NAME))
    torch.save(table, cache)
    return table


def _plain(d: Data) -> tuple[dict, dict]:
    """``d``'s fields as (numpy arrays, other values), for worker processes. Tensors would cross as one
    shared-memory file descriptor each, and ~900 graphs exceed the open-file limit; arrays are pickled."""
    items = d.to_dict().items()
    return {k: v.numpy() for k, v in items if torch.is_tensor(v)}, {k: v for k, v in items if not torch.is_tensor(v)}


def _crv_features_plain(fields: tuple[dict, dict]) -> np.ndarray:
    arrays, other = fields
    return baselines.crv_features(Data(**{k: torch.from_numpy(v) for k, v in arrays.items()}, **other))


def crv_matrix(data, cache: Path | None = None, processes: int = 1) -> np.ndarray:
    """``baselines.crv_features`` per row (logit statistics in the last 2 columns), in ``processes`` worker
    processes and cached: its network statistics take ~16 s per graph at the default pruning."""
    if cache is not None and cache.exists():
        X = np.load(cache)
        if len(X) == len(data):
            return X
    if processes > 1:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(processes, mp_context=mp.get_context("spawn")) as ex:
            X = np.stack(list(ex.map(_crv_features_plain, map(_plain, data), chunksize=4)))
    else:
        X = np.stack([baselines.crv_features(d) for d in data])
    if cache is not None:
        np.save(cache, X)
    return X


class CachedFetch:
    """Memoise a decoder fetcher: every fold's PCA reuses the same decoder vectors."""

    def __init__(self, fetch):
        self.fetch, self.cache = fetch, {}

    def __call__(self, layer, ids) -> torch.Tensor:
        layer, ids = int(layer), [int(i) for i in ids]
        missing = [i for i in ids if (layer, i) not in self.cache]
        if missing:
            self.cache.update({(layer, i): v for i, v in zip(missing, self.fetch(layer, torch.tensor(missing)))})
        return torch.stack([self.cache[(layer, i)] for i in ids])


# --------------------------------------------------------------------------------------------
# Methods
# --------------------------------------------------------------------------------------------

def fixed_scores(p: np.ndarray):
    """A FitPredict without training: the given P(incorrect) per row."""
    return lambda train_idx, test_idx, seed: p[test_idx]


def _logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def stacked(y: np.ndarray, columns):
    """Logistic regression on logit-scaled score columns (arrays, or ``{seed: oof array}`` from ``grouped_cv``)."""
    def fit_predict(train_idx, test_idx, seed):
        X = np.column_stack([_logit(c[seed] if isinstance(c, dict) else c) for c in columns])
        clf = LogisticRegression(class_weight="balanced", max_iter=1000).fit(X[train_idx], y[train_idx])
        return clf.predict_proba(X[test_idx])[:, 1]
    return fit_predict


def _with_y(d, y: int):
    out = copy.copy(d)
    out.y = torch.tensor([float(y)])
    return out


def gnn_method(sd: StudyData, conv: str, cfg: TrainConfig, fetch, n_model_layers: int = 26, max_pos: int = 64,
               pca: str | None = "fit", ablation: str | None = None, val_frac: float = 0.15, **model_kw):
    """``train.gnn_fit_predict`` over the study rows. ``pca``: "fit" (decoder PCA per fold), "random" (random
    directions) or None (columns left at zero). ``ablation``: a ``graph_data.ablate`` mode for every graph
    ("drop_logits" switches the readout to mean + max). ``model_kw``: extra ``GraphClassifier`` arguments
    (``n_conv``, ``virtual_node``)."""
    data = sd.data
    if ablation:
        data = [graph_data.ablate(d, ablation, seed=i) for i, d in enumerate(data)]
    kwargs = dict(type_dims=graph_data.type_dims(N_PCA), conv=conv, n_model_layers=n_model_layers, max_pos=max_pos,
                  readout="pool" if ablation == "drop_logits" else "all", **model_kw)
    decoder_pca = None if pca is None else graph_data.DecoderPCA(N_PCA, random_baseline=pca == "random")
    return gnn_fit_predict(data, kwargs, cfg, val_frac, pca=decoder_pca, fetch=fetch if decoder_pca else None)


def method_specs(sd: StudyData, cfg: TrainConfig, fetch, crv_X: np.ndarray, n_model_layers: int = 26,
                 max_pos: int = 64, n_ensemble: int = 1) -> dict:
    """Name -> (zero-argument builder of the FitPredict, its config for the checkpoint hash). GNNs average
    ``n_ensemble`` seeds per fold. operands needs the step text (``d.line``)."""
    y = sd.y
    gnn = dict(cfg=asdict(cfg), n_pca=N_PCA) | ({"ensemble": n_ensemble} if n_ensemble > 1 else {})
    g = lambda conv, **kw: lambda: ensemble(  # noqa: E731
        gnn_method(sd, conv, cfg, fetch, n_model_layers, max_pos, **kw), n_ensemble)
    specs = {
        "conf_final": (lambda: fixed_scores(1 - sd.p_final), {}),
        "conf_min": (lambda: fixed_scores(1 - sd.p_min), {}),
        "probe": (lambda: baselines.matrix_fit_predict(resid_at(sd, PROBE_LAYER), y, baselines.probe_model()),
                  {"layer": PROBE_LAYER, "C": 0.01}),
        "graph_size": (lambda: baselines.graph_size_baseline(sd.data), {}),
        "crv": (lambda: baselines.crv_matrix_fit_predict(crv_X, y), {}),
        "graphconv": (g("graphconv"), gnn),
        "deepsets": (g("deepsets"), gnn),
        "deepsets_no_pca": (g("deepsets", pca=None), gnn),
        "graphconv_shuffled_edges": (g("graphconv", ablation="shuffle_edges"), gnn),
        "graphconv_no_pca": (g("graphconv", pca=None), gnn),
        "graphconv_random_pca": (g("graphconv", pca="random"), gnn),
        "graphconv_no_logits": (g("graphconv", ablation="drop_logits"), gnn),
        "graphconv_no_influence": (g("graphconv", ablation="drop_influence"), gnn),
        "graphconv_no_position": (g("graphconv", ablation="drop_position"), gnn),
        "graphconv_vn": (g("graphconv", virtual_node=True), gnn),
    }
    if all(hasattr(d, "line") for d in sd.data):
        specs["operands"] = (lambda: baselines.operand_baseline(sd.data), {})
    return specs


# --------------------------------------------------------------------------------------------
# Metrics and the run
# --------------------------------------------------------------------------------------------

def auroc(y, p) -> float:
    y = np.asarray(y)
    return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan")


def bootstrap_auroc(y, p, groups, n_boot: int = 1000, seed: int = 0) -> list[float]:
    """95% interval of AUROC, resampling problems (not rows) with replacement."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    rows = {g: np.flatnonzero(groups == g) for g in uniq}
    vals = [auroc(y[idx], p[idx]) for idx in
            (np.concatenate([rows[g] for g in rng.choice(uniq, len(uniq))]) for _ in range(n_boot))]
    return [float(v) for v in np.nanpercentile(vals, [2.5, 97.5])]


def method_summary(rows: list[dict], oof: dict, sd: StudyData) -> tuple[dict, np.ndarray]:
    """Fold metrics, and AUROC of the seed-averaged out-of-fold scores: pooled (with a bootstrap CI over problems)
    and per level. Returns (summary, averaged scores of every row)."""
    p = np.mean([oof[s] for s in sorted(oof)], 0)
    out = {"folds": summarize(rows), "auroc_per_seed": [auroc(sd.y, oof[s]) for s in sorted(oof)],
           "auroc": auroc(sd.y, p), "auroc_ci95": bootstrap_auroc(sd.y, p, sd.groups),
           "by_level": {lv: auroc(sd.y[sd.level == lv], p[sd.level == lv]) for lv in np.unique(sd.level)}}
    return out, p


def transfer(fit_predicts: dict, sd: StudyData, seeds, train_levels=("medium", "hard"), test_level="xhard") -> dict:
    """Train on ``train_levels``, test on ``test_level``: AUROC per method (mean and std over seeds)."""
    tr, te = np.flatnonzero(np.isin(sd.level, train_levels)), np.flatnonzero(sd.level == test_level)
    out = {}
    for name, fp in fit_predicts.items():
        a = [auroc(sd.y[te], fp(tr, te, s)) for s in seeds]
        out[name] = {"auroc": float(np.mean(a)), "std": float(np.std(a)), "n_test": len(te)}
        print(f"transfer {name}: {out[name]}", flush=True)
    return out


def _checkpoint(out: Path, name: str, n_rows: int, n_folds: int, spec: dict) -> Path:
    """The method's fold checkpoint, keyed by its configuration (a changed configuration starts afresh)."""
    key = {"method": name, "n_rows": n_rows, "n_folds": n_folds, **spec}
    return out / "cv" / f"{name}-{hashlib.sha1(json.dumps(key, sort_keys=True).encode()).hexdigest()[:8]}.jsonl"


def run_study(sd: StudyData, out: Path, methods, seeds, ablation_seeds, cfg: TrainConfig, fetch,
              crv_X: np.ndarray, n_folds: int = 5, do_transfer: bool = False, n_model_layers: int = 26,
              max_pos: int = 64, meta: dict | None = None) -> dict:
    """Run ``methods`` (names from ``method_specs``; stacking needs graphconv first) and write the outputs."""
    out.mkdir(parents=True, exist_ok=True)
    (out / "cv").mkdir(exist_ok=True)
    specs = method_specs(sd, cfg, fetch, crv_X, n_model_layers, max_pos)
    if unknown := [m for m in methods if m not in specs and m != "conf_min+graphconv"]:
        raise ValueError(f"unknown or unavailable methods {unknown}; available: {sorted(specs)}")
    summary = {"meta": {**(meta or {}), "n_rows": len(sd.y), "n_incorrect": int(sd.y.sum()),
                        "n_problems": len(np.unique(sd.groups)),
                        "rows_by_level": {lv: int((sd.level == lv).sum()) for lv in np.unique(sd.level)}},
               "methods": {}}
    oofs, averaged = {}, {}
    for name in methods:
        t = time.perf_counter()
        seeds_m = ablation_seeds if name in ABLATED else seeds
        if name == "conf_min+graphconv":
            if "graphconv" not in oofs:
                raise ValueError("conf_min+graphconv stacks graphconv's out-of-fold scores: run graphconv first")
            fp, spec = stacked(sd.y, [1 - sd.p_min, oofs["graphconv"]]), {"needs": "graphconv"}
        else:
            build, spec = specs[name]
            fp = build()
        ckpt = _checkpoint(out, name, len(sd.y), n_folds, spec)
        rows, oofs[name] = grouped_cv(sd.y, sd.groups, fp, n_folds, seeds_m, ckpt)
        summary["methods"][name], averaged[name] = method_summary(rows, oofs[name], sd)
        m = summary["methods"][name]
        m["seconds"] = time.perf_counter() - t
        print(f"{name}: AUROC {m['auroc']:.3f} ({m['seconds']:.0f} s)", flush=True)
        jsonl.save_text(out / "summary.json", json.dumps(summary, indent=2, default=float))
    if do_transfer:
        summary["transfer_medium_hard_to_xhard"] = transfer({n: specs[n][0]() for n in TRANSFER if n in specs}, sd,
                                                            seeds)
    with open(out / "oof.jsonl", "w") as f:
        for i in range(len(sd.y)):
            f.write(json.dumps({"problem_id": sd.groups[i], "step_idx": int(getattr(sd.data[i], "step_idx", -1)),
                                "level": sd.level[i], "y": int(sd.y[i]), "p_final": float(sd.p_final[i]),
                                "p_min": float(sd.p_min[i]), **{n: float(p[i]) for n, p in averaged.items()}}) + "\n")
    jsonl.save_text(out / "summary.json", json.dumps(summary, indent=2, default=float))
    return summary


def default_fetch() -> CachedFetch:
    """Decoder fetcher from the GemmaScope transcoders (downloaded on first use; read lazily from disk)."""
    return CachedFetch(graph_data.decoder_fetcher(gemma.load_transcoders("cpu")))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True, help="an `arithmetic_data graphs` output directory")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cache", type=Path, help="where the loaded rows and CRV statistics are cached (default --out); "
                    "share it between runs on the same dataset")
    ap.add_argument("--methods", nargs="+", help=f"default: {' '.join(MAIN + ABLATED)}")
    ap.add_argument("--no-ablations", action="store_true")
    ap.add_argument("--balance-levels", action="store_true",
                    help="as many incorrect as correct steps at each level (balanced_rows)")
    ap.add_argument("--transfer", action="store_true", help="also train on medium+hard, test on xhard")
    ap.add_argument("--seeds", type=int, default=5, help="fold seeds")
    ap.add_argument("--ablation-seeds", type=int, default=3, help="fold seeds of the ablations")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--processes", type=int, default=8, help="for the CRV statistics")
    ap.add_argument("--max-epochs", type=int, default=TrainConfig.max_epochs)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    cfg = TrainConfig(device="cuda" if torch.cuda.is_available() else "cpu", max_epochs=a.max_epochs)
    cache = a.cache or a.out
    cache.mkdir(parents=True, exist_ok=True)
    if (cache / "study_data.pt").exists():
        sd = torch.load(cache / "study_data.pt", weights_only=False)
    else:
        sd = load_study(a.run, token_classes(cache / "token_classes.pt"))
        jsonl.save_atomic(sd, cache / "study_data.pt")
    sd.crv = crv_matrix(sd.data, cache / "crv.npy", a.processes)  # every row's statistics (cached), then subset
    if a.balance_levels:
        sd = subset(sd, balanced_rows(sd))
    methods = a.methods or list(MAIN + (() if a.no_ablations else ABLATED))
    meta = {"balanced_levels": a.balance_levels, "seeds": a.seeds, "ablation_seeds": a.ablation_seeds,
            "folds": a.folds, "device": cfg.device}
    run_study(sd, a.out, methods, range(a.seeds), range(a.ablation_seeds), cfg, default_fetch(), sd.crv, a.folds,
              a.transfer, meta=meta)


if __name__ == "__main__":
    main()
