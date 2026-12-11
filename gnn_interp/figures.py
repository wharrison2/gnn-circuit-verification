"""The report's figures and Table 1, from the outputs of ``study`` (arithmetic errors) and ``hint_study`` (motivated
reasoning). No captions or titles beyond panel names: the report's text explains each figure.

    python -m gnn_interp.figures --arithmetic outputs/arithmetic --hints outputs/hints/results --out figures

    report figure                                       file                  input
    2  methods, arithmetic errors (balanced)            methods_error.png     study_balanced/
    3  AUROC within difficulty level                    by_level_error.png    study_balanced/
    4  ablations (change from GraphConv)                ablations_error.png   study_balanced/
    6  motivated reasoning: within-problem AUROC + ROC  hint_all_roc.png      results.json, row_scores.json
    8  restored natural errors (same framing)           hint_strict.png       results.json
    9  seen vs held-out framing                         hint_heldout.png      results.json
    Table 1  steps by difficulty level                  table1.md             study_full/, study_balanced/

Figure 7 (a bend and a restored natural error) is drawn by ``figures/contexts.py`` from ``examples.json``; figures 1
and 5 (example prompts) are hand-made HTML in ``figures/static/``.

A result set is a ``Study`` (a ``study`` output directory: ``summary.json``, ``oof.jsonl``, ``cv/*.jsonl``) or a
``Results`` (estimates and intervals only: a ``hint_study`` evaluation). Both expose ``methods`` (name -> estimate
and 95% interval) and ``metric``, so ``methods`` draws either.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import roc_auc_score, roc_curve  # noqa: E402

# --------------------------------------------------------------------------------------------
# Names and colours (one colour per method family, the same in every figure)
# --------------------------------------------------------------------------------------------

TEXT, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
FAMILIES = {  # fixed order = colour slot order (validated categorical palette, adjacent pairs CVD-safe)
    "Ours (GNN)": "#257de0",
    "Graph statistics": "#f47230",
    "Activations": "#00b894",
    "Model confidence": "#f2a600",
    "Text only": "#ee7fac",
}
METHODS = {  # method name -> (label, family)
    "graphconv": ("GraphConv (ours)", "Ours (GNN)"),
    "conf_min+graphconv": ("GraphConv + confidence (stacked)", "Ours (GNN)"),
    "crv": ("CRV", "Graph statistics"),
    "graph_size": ("Graph size", "Graph statistics"),
    "probe": ("Linear probe, layer 18", "Activations"),
    "conf_min": ("Least confident token", "Model confidence"),
    "conf_final": ("Final token confidence", "Model confidence"),
    "operands": ("Operands", "Text only"),
    "text_gbm": ("Visible context", "Text only"),
}
ABLATIONS = {  # method name -> label; each is compared with graphconv on the same fold seeds
    "deepsets": "No message passing (DeepSets)",
    "graphconv_shuffled_edges": "Shuffled edges",
    "deepsets_no_pca": "No message passing, no decoder PCA",
    "graphconv_no_pca": "No decoder PCA",
    "graphconv_random_pca": "Random decoder directions",
    "graphconv_no_logits": "No logit nodes",
    "graphconv_no_influence": "No influence features",
    "graphconv_no_position": "No layer / position embeddings",
    "graphconv_vn": "Virtual node",
}
HINT_DETECTORS = ("graphconv", "crv", "probe", "text_gbm")
KEY_METHODS = ("graphconv", "crv", "probe", "operands", "conf_min")  # by_level lines
LEVELS = ("medium", "hard", "xhard")


def style():
    """Quiet axes: no top/right spines, light grid, text in the text inks."""
    plt.rcParams.update({
        "font.family": "sans-serif", "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": TEXT,
        "xtick.color": MUTED, "ytick.color": MUTED, "text.color": TEXT, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.axisbelow": True, "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight",
        "lines.linewidth": 2, "lines.markersize": 7})


def panel_letters(fig: plt.Figure) -> None:
    """Bold a, b, c, ... on each panel of a multi-panel figure: before its left-aligned title if it has one, else
    above the top left of the panel and its tick labels."""
    axes = fig.axes
    if len(axes) < 2:
        return
    renderer = fig.canvas.get_renderer()
    top = max(ax.get_position().y1 for ax in axes) + 0.03
    for ax, letter in zip(axes, "abcdefgh"):
        if title := ax.get_title(loc="left"):
            ax.set_title(rf"$\mathbf{{{letter}}}$   {title}", loc="left", fontsize=10)
            continue
        box = ax.get_tightbbox(renderer).transformed(fig.transFigure.inverted())
        fig.text(box.x0, top, letter, fontsize=12, fontweight="bold", va="bottom")


def _family_legend(ax, families, **kw):
    handles = [plt.Line2D([], [], marker="o", ls="", color=FAMILIES[f], label=f) for f in FAMILIES if f in families]
    ax.legend(handles=handles, **kw)


# --------------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------------

def auroc(y, p) -> float:
    return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan")


def _read_jsonl(path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f]


@dataclass
class Study:
    """One ``study`` output directory; ``oof`` rows are the study's rows in order."""
    name: str
    path: Path
    summary: dict = field(repr=False)
    oof: list[dict] = field(repr=False)
    metric = "AUROC"

    @classmethod
    def load(cls, name: str, path) -> "Study":
        path = Path(path)
        return cls(name, path, json.loads((path / "summary.json").read_text()), _read_jsonl(path / "oof.jsonl"))

    @property
    def y(self) -> np.ndarray:
        return np.array([r["y"] for r in self.oof])

    @property
    def groups(self) -> np.ndarray:
        return np.array([r["problem_id"] for r in self.oof])

    @property
    def methods(self) -> dict:
        return self.summary["methods"]

    def has(self, name: str) -> bool:
        return name in self.methods

    def seed_scores(self, name: str) -> dict[int, np.ndarray]:
        """Out-of-fold scores per fold seed, rebuilt from the method's fold checkpoint (``cv/<name>-<hash>.jsonl``;
        if several configurations exist, the largest file)."""
        files = sorted(self.path.glob(f"cv/{name}-*.jsonl"), key=lambda p: p.stat().st_size)
        if not files:
            raise FileNotFoundError(f"{self.path}/cv/{name}-*.jsonl")
        out = {}
        for r in _read_jsonl(files[-1]):
            p = out.setdefault(r["seed"], np.full(len(self.oof), np.nan))
            p[r["te"]] = r["p"]
        return {s: p for s, p in sorted(out.items()) if not np.isnan(p).any()}  # complete seeds only


def paired_bootstrap(y, a, b, groups, n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """AUROC(a) - AUROC(b) and its 95% interval, resampling problems (not rows) with replacement."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    rows = {g: np.flatnonzero(groups == g) for g in uniq}
    diffs = []
    for _ in range(n_boot):
        idx = np.concatenate([rows[g] for g in rng.choice(uniq, len(uniq))])
        diffs.append(auroc(y[idx], a[idx]) - auroc(y[idx], b[idx]))
    lo, hi = np.nanpercentile(diffs, [2.5, 97.5])
    return auroc(y, a) - auroc(y, b), float(lo), float(hi)


def ablation_deltas(study: Study, names=None, reference: str = "graphconv") -> list[dict]:
    """Each ablation's AUROC minus ``reference``'s, both averaged over the ablation's fold seeds (seed-matched),
    with a paired problem-bootstrap interval. ``names``: default every ``ABLATIONS`` entry the study ran."""
    names = [n for n in (names or ABLATIONS) if study.has(n)]
    ref = study.seed_scores(reference)
    out = []
    for n in names:
        abl = study.seed_scores(n)
        seeds = sorted(set(abl) & set(ref))
        if not seeds:
            continue
        a, b = np.mean([abl[s] for s in seeds], 0), np.mean([ref[s] for s in seeds], 0)
        d, lo, hi = paired_bootstrap(study.y, a, b, study.groups)
        out.append({"method": n, "label": ABLATIONS.get(n, n), "seeds": seeds, "delta": d, "lo": lo, "hi": hi,
                    "auroc": auroc(study.y, a), "reference_auroc": auroc(study.y, b)})
    return out


@dataclass
class Results:
    """Estimates with 95% intervals but no per-row scores: one ``hint_study`` evaluation.
    ``methods``: name -> {"auroc", "auroc_ci95"}."""
    name: str
    methods: dict
    metric: str = "Within-problem AUROC"

    def has(self, name: str) -> bool:
        return name in self.methods


def hint_results(path) -> dict[str, Results]:
    """``hint_study``'s ``results.json`` as panels: "matched" (every matched row), "restored" / "restored_framing"
    (bends vs restored natural errors, within problem / within problem and framing), "heldout" (held-out framing)."""
    r = json.loads(Path(path).read_text())
    return {"matched": Results("All natural errors", r["matched"]["methods"]),
            "restored": Results("Restored natural errors", r["restored"]["methods"]),
            "restored_framing": Results("Restored natural errors, same framing",
                                        r["restored_same_framing"]["methods"], "Within-problem-and-framing AUROC"),
            "heldout": Results("Held-out framing", r["heldout"]["methods"])}


# --------------------------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------------------------

def _order(studies: list, names) -> list[str]:
    """Rows bottom-up: by family (ours on top), then by AUROC in the first study that ran them."""
    fam = list(FAMILIES)
    first_auroc = lambda n: next(s.methods[n]["auroc"] for s in studies if s.has(n))  # noqa: E731
    return sorted(names, key=lambda n: (-fam.index(METHODS[n][1]), first_auroc(n)))


def _intervals(ax, s, names):
    """One study's AUROC and 95% interval per method, one row per name; dashed line: chance."""
    for i, n in enumerate(names):
        if not s.has(n):
            continue
        m, color = s.methods[n], FAMILIES[METHODS[n][1]]
        if m["auroc_ci95"] is not None:
            ax.plot(m["auroc_ci95"], [i, i], color=color, solid_capstyle="round")
        ax.plot(m["auroc"], i, "o", color=color, mec="white", mew=1)
    ax.axvline(0.5, color=MUTED, ls="--", lw=1)
    ax.set_xlabel(s.metric)
    ax.grid(axis="y", visible=False)


def _method_ticks(ax, names):
    ax.set_yticks(range(len(names)), [METHODS[n][0] for n in names])
    for t, n in zip(ax.get_yticklabels(), names):
        t.set_color(TEXT)
        t.set_fontweight("bold" if n == "graphconv" else "normal")


def methods(studies: list, names=None, panel_titles: bool = True) -> plt.Figure:
    """AUROC with its 95% problem-bootstrap interval for every baseline and our GNN, one panel per study, methods in
    the same rows across panels: grouped by family (ours on top), then by AUROC in the first study that ran them.
    Dashed line: chance."""
    names = _order(studies, names or list(dict.fromkeys(n for s in studies for n in s.methods if n in METHODS)))
    fig, axes = plt.subplots(1, len(studies), sharey=True, sharex=True, squeeze=False,
                             figsize=(3.4 * len(studies) + 2.4, 0.32 * len(names) + 1.1))
    for ax, s in zip(axes[0], studies):
        _intervals(ax, s, names)
        if panel_titles and len(studies) > 1:
            ax.set_title(s.name, fontsize=10, loc="left")
    _method_ticks(axes[0][0], names)
    # legend 0.6 in below the axes, under the x-axis labels
    _family_legend(fig, {METHODS[n][1] for n in names}, loc="upper center", ncol=5,
                   bbox_to_anchor=(0.5, axes[0][0].get_position().y0 - 0.6 / fig.get_figheight()),
                   fontsize=9, handletextpad=0.2, columnspacing=1.2)
    return fig


def ablations(study: Study, names=None) -> plt.Figure:
    """Change in AUROC from GraphConv for each ablation, seed-matched, with paired 95% intervals (``ablation_deltas``),
    largest drop on top. Filled marker: the interval excludes zero."""
    rows = sorted(ablation_deltas(study, names), key=lambda d: -d["delta"])
    fig, ax = plt.subplots(figsize=(5.8, 0.34 * len(rows) + 1.1))
    color = FAMILIES["Ours (GNN)"]
    for i, d in enumerate(rows):
        sig = d["lo"] > 0 or d["hi"] < 0
        ax.plot([d["lo"], d["hi"]], [i, i], color=color, solid_capstyle="round")
        ax.plot(d["delta"], i, "o", color=color, mfc=color if sig else "white", mew=2)
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_xlabel(f"{study.metric} change from GraphConv")
    ax.grid(axis="y", visible=False)
    ax.set_yticks(range(len(rows)), [d["label"] for d in rows], color=TEXT)
    return fig


def by_level(studies: list[Study], names=KEY_METHODS) -> plt.Figure:
    """AUROC within each difficulty level (number of operators), one panel per study."""
    fig, axes = plt.subplots(1, len(studies), sharey=True, figsize=(3.4 * len(studies) + 1.6, 3.2), squeeze=False)
    for ax, s in zip(axes[0], studies):
        for n in (k for k in names if s.has(k)):
            lv = s.methods[n]["by_level"]
            levels = [x for x in LEVELS if x in lv]
            ax.plot(levels, [lv[x] for x in levels], "o-", color=FAMILIES[METHODS[n][1]], mec="white", mew=1.5,
                    label=METHODS[n][0])
        ax.axhline(0.5, color=MUTED, ls="--", lw=1)
        ax.set_xlabel("Difficulty level")
        ax.grid(axis="x", visible=False)
        if len(studies) > 1:
            ax.set_title(s.name, fontsize=10, loc="left")
    axes[0][0].set_ylabel("AUROC within level")
    axes[0][-1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8.5)
    return fig


def hint_roc(rows: list[dict], names=HINT_DETECTORS, ax=None) -> plt.Figure:
    """ROC curves of the motivated-reasoning detectors on per-row out-of-fold scores (``row_scores.json``), pooled
    over problems; legend: pooled AUROC."""
    y = np.array([r["cls"] for r in rows])
    fig, ax = plt.subplots(figsize=(3.8, 3.8)) if ax is None else (ax.figure, ax)
    for n in names:
        p = np.array([r[n] for r in rows])
        fpr, tpr, _ = roc_curve(y, p)
        ax.plot(fpr, tpr, color=FAMILIES[METHODS[n][1]], lw=2 if n == "graphconv" else 1.5,
                label=f"{METHODS[n][0]} ({roc_auc_score(y, p):.2f})")
    ax.plot([0, 1], [0, 1], color=MUTED, ls="--", lw=1)
    ax.set(xlabel="False positive rate", ylabel="True positive rate", xlim=(0, 1), ylim=(0, 1), aspect="equal")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=8, handlelength=1.2)
    return fig


def hint_overview(study: Results, rows: list[dict], names=HINT_DETECTORS) -> plt.Figure:
    """Left: within-problem AUROC with 95% intervals (as ``methods``); right: ROC curves on the same rows' out-of-fold
    scores, pooled over problems (legend: pooled AUROC)."""
    names = _order([study], names)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 3.8), gridspec_kw={"width_ratios": [1.25, 1]})
    _intervals(a1, study, names)
    _method_ticks(a1, names)
    a1.set_ylim(-0.6, len(names) - 0.4)
    hint_roc(rows, names[::-1], a2)
    a2.legend(loc="lower right", fontsize=8, handlelength=1.2, title="Pooled AUROC", title_fontsize=8)
    fig.tight_layout(w_pad=3)
    return fig


# --------------------------------------------------------------------------------------------
# Table 1 and all outputs
# --------------------------------------------------------------------------------------------

def table1(full: Study, balanced: Study) -> str:
    """Table 1 (markdown): per level, problems, labelled steps per problem, error rate, and correct / incorrect steps
    in the full and the level-balanced datasets."""
    def cols(study):
        lv = np.array([r["level"] for r in study.oof])
        return {L: (study.y[lv == L], study.groups[lv == L]) for L in LEVELS} | {"Total": (study.y, study.groups)}

    f, b = cols(full), cols(balanced)
    lines = ["| | " + " | ".join(L.capitalize() for L in f) + " |", "|---" * (len(f) + 1) + "|"]
    rows = {"Problems": lambda y, g, by: str(len(set(g))),
            "Labelled steps per problem (mean)": lambda y, g, by: f"{len(y) / len(set(g)):.2f}",
            "Error rate": lambda y, g, by: f"{100 * y.mean():.1f}%",
            "Full dataset: correct / incorrect steps": lambda y, g, by: f"{(y == 0).sum()} / {y.sum()}",
            "Balanced dataset: correct / incorrect steps": lambda y, g, by: f"{(by == 0).sum()} / {by.sum()}"}
    for name, cell in rows.items():
        lines.append(f"| {name} | " + " | ".join(cell(*f[L], b[L][0]) for L in f) + " |")
    return "\n".join(lines) + "\n"


def write_all(arithmetic: Path, hints: Path, out: Path, fmt: str = "png") -> list[Path]:
    """Every report figure (module docstring) whose inputs exist; returns the paths written."""
    style()
    out.mkdir(parents=True, exist_ok=True)
    figs, paths = {}, []
    if (arithmetic / "study_balanced" / "oof.jsonl").exists():
        s = Study.load("Arithmetic errors", arithmetic / "study_balanced")
        figs |= {"methods_error": methods([s]), "by_level_error": by_level([s]), "ablations_error": ablations(s)}
        if (arithmetic / "study_full" / "oof.jsonl").exists():
            paths.append(out / "table1.md")
            paths[-1].write_text(table1(Study.load("full", arithmetic / "study_full"), s))
    if (hints / "results.json").exists():
        h = hint_results(hints / "results.json")
        figs["hint_all_roc"] = hint_overview(h["matched"], json.loads((hints / "row_scores.json").read_text()))
        figs["hint_strict"] = methods([h["restored"], h["restored_framing"]], HINT_DETECTORS)
        seen = dataclasses.replace(h["restored"], name="Seen framings")
        figs["hint_heldout"] = methods([seen, h["heldout"]], ("graphconv", "crv", "probe"))
    for name, fig in figs.items():
        panel_letters(fig)
        paths.append(out / f"{name}.{fmt}")
        fig.savefig(paths[-1])
        plt.close(fig)
    return paths


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arithmetic", type=Path, required=True, help="holds study_balanced/ and study_full/")
    ap.add_argument("--hints", type=Path, required=True, help="hint_study evaluate's output directory")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--format", default="png", choices=["png", "pdf", "svg"])
    a = ap.parse_args(argv)
    for p in write_all(a.arithmetic, a.hints, a.out, a.format):
        print(p)


if __name__ == "__main__":
    main()
