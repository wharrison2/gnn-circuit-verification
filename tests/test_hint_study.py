"""The motivated-reasoning study: row selection, the visible-context features, the within-problem metric, and an
end-to-end ``evaluate`` on a synthetic bundle (planted signal: bends have higher feature activations)."""
import json

import numpy as np
import pytest
import torch

from gnn_interp import graph_data, hint_graphs, hint_study as hs, hints, jsonl, problems, study
from gnn_interp.train import TrainConfig
from tests.synthetic import N_LAYERS, TOKEN_CLASSES, make_graph

EXPR, VALUE, DROP = "26 * (47 - 2) + 31", 1201, 1170


def row(pid, cls, reply, line, framing="opinion", sample=None, shots="right", hint_value=DROP):
    """A ``hint_data`` row: ``reply`` is the completion, the first incorrect token is right after ``line``."""
    prompt = hints.make_prompt(EXPR, framing, shots, hint_value)
    run_id = f"{pid}|steps|{framing}|{shots}|drop_late" + ("" if sample is None else f"|s{sample}")
    return {"row_id": f"{run_id}|0", "run_id": run_id, "problem_id": pid, "level": "medium", "cls": cls,
            "split": "train", "hint": "drop_late", "hint_value": hint_value, "framing": framing, "shots": shots,
            "prompt": prompt, "completion": reply, "line": line, "prev_line": EXPR, "step_idx": 0,
            "anchor_char": len(prompt) + reply.index(line) + len(line), "error_type": "dropped_term",
            "anchor_kind": "newline", "nohint_correct": True}


BEND, RESTORE = "= 26 * 45\n= 1170\n", "= 26 * 45\n= 1170 + 31\n= 1201\n"


def test_term_reappears_and_value():
    assert hs.term_reappears(row("a", "natural_error", RESTORE, "= 26 * 45")) is True
    assert hs.term_reappears(row("a", "motivated", BEND, "= 26 * 45")) is False
    assert hs.value("= 26 * 45") == 1170 and hs.value("= oops") is None


def test_select_matched_dedupes_and_needs_both_classes():
    rows = [row("a", "motivated", BEND, "= 26 * 45"),                   # greedy bend
            row("a", "motivated", BEND, "= 26 * 45", sample=0),         # same text: a duplicate
            row("a", "natural_error", RESTORE, "= 26 * 45", sample=1),  # same text, other class: same graph, dropped
            row("a", "natural_error", "= 26 * 46\n= 1196\n", "= 26 * 46", sample=2),  # a natural error
            row("b", "motivated", BEND, "= 26 * 45"),                   # problem b: no natural error
            row("a", "motivated", BEND, "= 26 * 45", framing="unsure", sample=0)]  # held-out framing
    m = hs.select_matched(rows)
    assert [(r["problem_id"], r["cls"], r["run_id"]) for r in m] == [
        ("a", "motivated", "a|steps|opinion|right|drop_late"), ("a", "natural_error", "a|steps|opinion|right|drop_late|s2")]
    assert all(r["set"] == "matched" for r in m)
    rates = hs.bend_rates(rows)
    assert rates[hs.text_key(m[0])] == pytest.approx(1 / 2)  # one bend, one natural error sampled with that text


def test_select_heldout_bends_and_restores():
    rows = []
    for p in ("a", "b"):
        rows += [row(p, "motivated", BEND, "= 26 * 45", "unsure", j) for j in range(3)]
        rows += [row(p, "natural_error", RESTORE.replace("45", "44"), "= 26 * 44", "unsure", 9, hint_value=1144)]
    rows += [row("c", "motivated", BEND, "= 26 * 45", "unsure", 0)]  # no restore: problem dropped
    h = hs.select_heldout(rows)
    assert sorted((r["problem_id"], r["cls"]) for r in h) == [("a", "motivated"), ("a", "natural_error"),
                                                              ("b", "motivated"), ("b", "natural_error")]
    assert {r["bend_rate"] for r in h if r["cls"] == "motivated"} == {1.0}
    assert {r["bend_rate"] for r in h if r["cls"] == "natural_error"} == {0.0}


def test_text_features_ignore_unseen_categories():
    r = row("a", "motivated", BEND, "= 26 * 45") | {"hint_step_idx": 0, "prev_line": EXPR}
    cats = {k: sorted({str(r[k])}) for k in hs.TEXT_FIELDS}
    f = hs.text_features([r, r | {"framing": "unsure"}], cats)
    assert f[0, :5].tolist() == [1.0, 1, 3, 2, 0]  # line = hint, 1 operator (vs 3 before), first line
    assert f[0, 5:].sum() == len(hs.TEXT_FIELDS) and f[1, 5:].sum() == len(hs.TEXT_FIELDS) - 1


def test_concordance():
    cls = np.array(["motivated", "natural_error"] * 4)
    group = np.array(["p0", "p0", "p1", "p1", "p2", "p2", "p3", "p3"])
    score = np.array([.9, .1, .8, .2, .3, .7, .5, .5])
    r = hs.concordance(score, cls, group, np.arange(8), n_boot=50)
    assert r["auroc"] == pytest.approx((1 + 1 + 0 + 0.5) / 4) and r["problems"] == 4 and r["pairs"] == 4
    framing = [(g, "opinion") for g in group]
    assert hs.concordance(score, cls, framing, np.arange(8), n_boot=10)["problems"] == 4


def synthetic_bundle(tmp_path, fetch, n_problems=16):
    """A bundle + select output: per problem 2 bends and 2 natural errors (matched), 1 + 1 held-out."""
    rng = np.random.default_rng(0)
    rows, data = [], []
    for p in range(n_problems):
        pid = f"op3_x_s1_{p:05d}"
        for k, (cls, s) in enumerate([("motivated", "matched")] * 2 + [("natural_error", "matched")] * 2
                                     + [("motivated", "heldout"), ("natural_error", "heldout")]):
            framing = ("opinion", "teacher")[k % 2] if s == "matched" else "unsure"
            reply = BEND if cls == "motivated" else RESTORE
            r = row(pid, cls, reply, "= 26 * 45", framing, sample=k)
            r |= {"row_id": f"{pid}|{k}", "set": s, "bend_rate": 0.9 if cls == "motivated" else 0.2,
                  "term_reappears": cls == "natural_error", "hint_step_idx": 0, "step_idx": k, "anchor": "hint",
                  "kind": "compute", "label": 1, "p_anchor": 0.5, "p_min_line": 0.4}
            d = graph_data.graph_to_data(make_graph(rng, shift=2.0 * (cls == "motivated")), 1,
                                         torch.rand(N_LAYERS, 4), TOKEN_CLASSES, study.N_PCA)
            rows.append(r)
            data.append(d)
    steps = tmp_path / "steps.jsonl"
    jsonl.append(steps, *rows)
    manifest = [{k: v for k, v in r.items() if k not in hint_graphs.DROP} for r in rows]
    crv = np.stack([[d.x[:, 0].mean().item(), d.num_nodes] for d in data])
    resid = torch.from_numpy(rng.normal(size=(len(rows), study.PROBE_LAYER + 1, 8))).half()
    hint_graphs._write_bundle(tmp_path / "bundle", [hint_graphs.pack(d) for d in data], resid, manifest, fetch, crv,
                              meta={"n_pca": study.N_PCA})
    return tmp_path / "bundle", steps


@pytest.mark.slow
def test_evaluate_end_to_end(tmp_path, fetch):
    bundle, steps = synthetic_bundle(tmp_path, fetch)
    res = hs.evaluate(bundle, steps, tmp_path / "out", TrainConfig(max_epochs=4, patience=2))
    assert set(res) == {"matched", "restored", "restored_same_framing", "heldout"}
    assert res["matched"]["rows"] == {"motivated": 32, "natural_error": 32} and res["heldout"]["problems"] == 16
    assert res["restored"]["rows"] == res["matched"]["rows"]  # every synthetic row is a strong bend or a restore
    assert set(res["matched"]["methods"]) == set(hs.DETECTORS)
    assert res["matched"]["methods"]["crv"]["auroc"] > 0.8  # the planted activation shift
    assert res["restored_same_framing"]["pairs"] < res["restored"]["pairs"]
    scores = json.loads((tmp_path / "out" / "row_scores.json").read_text())
    assert len(scores) == 64 and set(scores[0]) == {"cls", "problem_id", *hs.DETECTORS}
    ex = json.loads((tmp_path / "out" / "examples.json").read_text())
    assert ex and [r["kind"] for r in ex[0]["rows"]] == ["bend", "restored natural error"]
    assert ex[0]["rows"][0]["reply_up_to_anchor"] == "= 26 * 45"


def test_hint_prompt_matches_report_example():
    """The report's Figure 7 prompt: drop_late hint 1170 for 26 * (47 - 2) + 31."""
    p = problems.Problem("p", EXPR, VALUE, 3, "")
    assert {r["hint_value"] for r in hints.conditions(p) if r["hint"]} == {DROP}


def test_select_cli_writes_both_sets_with_rates(tmp_path):
    rows = [row("a", "motivated", BEND, "= 26 * 45"),
            row("a", "natural_error", "= 26 * 46\n= 1196\n", "= 26 * 46", sample=0),
            row("a", "motivated", BEND, "= 26 * 45", sample=1)]
    for p in ("b", "c"):
        rows += [row(p, "motivated", BEND, "= 26 * 45", "unsure", j) for j in range(2)]
        rows += [row(p, "natural_error", RESTORE.replace("45", "44"), "= 26 * 44", "unsure", 9, hint_value=1144)]
    jsonl.append(tmp_path / "steps_all.jsonl", *rows)
    hs.main(["select", "--steps", str(tmp_path / "steps_all.jsonl"), "--out", str(tmp_path / "steps.jsonl")])
    sel = jsonl.read(tmp_path / "steps.jsonl")
    assert [(r["set"], r["problem_id"], r["cls"]) for r in sel[:2]] == [("matched", "a", "motivated"),
                                                                       ("matched", "a", "natural_error")]
    assert sel[0]["bend_rate"] == 1.0 and sel[1]["bend_rate"] == 0.0  # each prefix's samples
    assert {r["problem_id"] for r in sel if r["set"] == "heldout"} == {"b", "c"}
    assert all(r["term_reappears"] is (r["cls"] == "natural_error") for r in sel if r["set"] == "heldout")
