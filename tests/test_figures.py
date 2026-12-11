"""Report figures on fake ``study`` and ``hint_study`` outputs (the same files those modules write)."""
import json

import numpy as np

from gnn_interp import figures, hint_study

LEVELS = ("medium", "hard", "xhard")
MAIN = ("graphconv", "conf_min+graphconv", "crv", "graph_size", "probe", "operands", "conf_min", "conf_final")


def fake_study(path, n=120, methods=MAIN, ablations={"graphconv_no_pca": 2, "deepsets": 3}, seeds=3, balanced=False):
    """A study directory: labels with a planted signal, per-seed fold checkpoints, summary and oof."""
    rng = np.random.default_rng(0)
    y = np.tile([0, 1], n // 2) if balanced else (rng.random(n) < 0.4).astype(int)
    level = np.array([LEVELS[(i // 2) % 3] for i in range(n)])
    groups = np.array([f"p{i // 2}" for i in range(n)])
    (path / "cv").mkdir(parents=True)
    summary = {"meta": {"n_rows": n}, "methods": {}}
    avg = {}
    for name, k in [*((m, seeds) for m in methods), *ablations.items()]:
        per_seed = []
        with open(path / "cv" / f"{name}-abcd1234.jsonl", "w") as f:
            for s in range(k):
                p = 1 / (1 + np.exp(-(y * 1.5 + rng.standard_normal(n))))
                per_seed.append(p)
                for fold in range(3):
                    te = np.flatnonzero(np.arange(n) % 3 == fold)
                    f.write(json.dumps({"seed": s, "fold": fold, "te": te.tolist(), "p": p[te].tolist()}) + "\n")
        avg[name] = np.mean(per_seed, 0)
        summary["methods"][name] = {"auroc": figures.auroc(y, avg[name]), "auroc_ci95": [0.5, 0.9],
                                    "by_level": {lv: figures.auroc(y[level == lv], avg[name][level == lv])
                                                 for lv in LEVELS}}
    (path / "summary.json").write_text(json.dumps(summary))
    rows = [{"problem_id": g, "level": lv, "y": int(v), **{m: float(a[i]) for m, a in avg.items()}}
            for i, (g, lv, v) in enumerate(zip(groups, level, y))]
    (path / "oof.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return rows


def fake_hint_results(path):
    """``hint_study evaluate`` outputs: results.json and row_scores.json."""
    rng = np.random.default_rng(0)
    est = lambda v: {"auroc": v, "auroc_ci95": [v - 0.05, v + 0.05]}  # noqa: E731
    block = lambda v: {"rows": {"motivated": 10, "natural_error": 10}, "problems": 5, "pairs": 20,  # noqa: E731
                       "methods": {n: est(v) for n in hint_study.DETECTORS}}
    path.mkdir(parents=True)
    (path / "results.json").write_text(json.dumps({"matched": block(0.92), "restored": block(0.95),
                                                   "restored_same_framing": block(0.8), "heldout": block(0.4)}))
    cls = rng.integers(0, 2, 40)
    (path / "row_scores.json").write_text(json.dumps(
        [{"cls": int(c), "problem_id": f"p{i // 4}", **{n: float(c + rng.random()) for n in hint_study.DETECTORS}}
         for i, c in enumerate(cls)]))


def test_seed_scores_rebuild_the_averaged_scores(tmp_path):
    fake_study(tmp_path / "s")
    s = figures.Study.load("s", tmp_path / "s")
    per_seed = s.seed_scores("graphconv")
    assert sorted(per_seed) == [0, 1, 2]
    np.testing.assert_allclose(np.mean(list(per_seed.values()), 0), [r["graphconv"] for r in s.oof])


def test_ablations_are_seed_matched(tmp_path):
    fake_study(tmp_path / "s")
    s = figures.Study.load("s", tmp_path / "s")
    d = {r["method"]: r for r in figures.ablation_deltas(s)}
    assert d["graphconv_no_pca"]["seeds"] == [0, 1] and d["deepsets"]["seeds"] == [0, 1, 2]
    ref = np.mean([s.seed_scores("graphconv")[k] for k in (0, 1)], 0)
    assert np.isclose(d["graphconv_no_pca"]["reference_auroc"], figures.auroc(s.y, ref))
    assert d["deepsets"]["lo"] <= d["deepsets"]["delta"] <= d["deepsets"]["hi"]


def test_table1(tmp_path):
    fake_study(tmp_path / "full")
    fake_study(tmp_path / "bal", n=60, balanced=True)
    t = figures.table1(figures.Study.load("f", tmp_path / "full"), figures.Study.load("b", tmp_path / "bal"))
    lines = t.strip().split("\n")
    assert lines[0] == "| | Medium | Hard | Xhard | Total |" and len(lines) == 7
    assert lines[2].startswith("| Problems | 20 | 20 | 20 | 60 |")
    assert lines[-1].endswith("| 30 / 30 |")  # balanced total


def test_write_all_makes_every_report_figure(tmp_path):
    fake_study(tmp_path / "arith" / "study_balanced", balanced=True)
    fake_study(tmp_path / "arith" / "study_full", ablations={})
    fake_hint_results(tmp_path / "hints")
    paths = figures.write_all(tmp_path / "arith", tmp_path / "hints", tmp_path / "out")
    assert sorted(p.name for p in paths) == sorted(
        ["methods_error.png", "by_level_error.png", "ablations_error.png", "hint_all_roc.png", "hint_strict.png",
         "hint_heldout.png", "table1.md"])
    assert all(p.stat().st_size > 0 for p in paths)
