"""The arithmetic dataset pipeline with generation, the model and attribution faked (no GPU or downloads)."""
from types import SimpleNamespace

import pytest
import torch

from gnn_interp import arithmetic_data, attribution, gemma, graph_data, jsonl, problems
from tests.synthetic import N_LAYERS, N_POS, TOKEN_CLASSES, FakeLM, fake_build_graph, make_generation_dir


def test_generate_labels_and_resumes(tmp_path, monkeypatch):
    lines = [("= 5 + 1", 0), ("= 7", 1)]  # second step wrong for every problem with answer 6
    calls = []

    def fake_run_problems(model, prompts, out_dir, max_new_tokens):
        (pid, _), = prompts.items()
        calls.append(pid)
        steps = [{"pos": N_POS, "line": l, "prev_line": "2 + 3 + 1" if i == 0 else lines[0][0],
                  "error_norms": torch.rand(N_LAYERS, N_POS)} for i, (l, _) in enumerate(lines)]
        rec = {"problem_id": pid, "tokens": torch.zeros(N_POS + 1, dtype=torch.long), "n_prompt": 1, "steps": steps,
               "complete": True}
        out_dir.mkdir(parents=True, exist_ok=True)
        torch.save(rec, out_dir / f"{pid}.pt")
        return [rec]

    monkeypatch.setattr(gemma, "run_problems", fake_run_problems)
    monkeypatch.setattr(problems, "generate_problems", lambda n, seed, **kw: [
        problems.Problem(f"p{kw['n_ops']}_{i}", "2 + 3 + 1", 6, 2, "") for i in range(n)])
    model = SimpleNamespace(tokenizer=SimpleNamespace(decode=lambda ids: "= 5 + 1\n= 7\n\n"))
    s = arithmetic_data.generate(model, tmp_path, 3, levels=["medium", "hard"])
    assert s["medium"]["labelled_steps"] == 6 and s["medium"]["incorrect_steps"] == 3 and s["hard"]["problems"] == 3
    gens = jsonl.read(tmp_path / "generations.jsonl")
    assert len(gens) == 6 and gens[0]["answer"] == 6 and gens[0]["level"] == "medium"
    arithmetic_data.generate(model, tmp_path, 3, levels=["medium", "hard"])  # rerun: nothing regenerated
    assert len(calls) == 6


@pytest.mark.needs_circuit_tracer
def test_build_graph_dataset_end_to_end(tmp_path, monkeypatch):
    """Generation run -> anchors + residuals -> graphs -> manifest -> loaded Data, with a fake model (``FakeLM``)
    and fake attribution; a rerun then reuses everything."""
    pytest.importorskip("circuit_tracer")
    spec = {"e0": ("easy", "wrong"), "m0": ("medium", "wrong"), "m1": ("medium", "right"),
            "m2": ("medium", "restate"), "h0": ("hard", "wrong")}
    gen = make_generation_dir(tmp_path / "gen", spec)
    model, build = FakeLM(), fake_build_graph()
    monkeypatch.setattr(attribution, "build_graph", build)
    monkeypatch.setattr(gemma, "residual_stream", lambda m, tokens, pos: torch.zeros(len(pos), 4, 2).half())
    out = tmp_path / "ds"
    s = arithmetic_data.build_graph_dataset(model, gen, out, levels=("medium", "hard"))
    # 4 problems (easy left out) x 2 labelled steps, final anchor only
    assert s["rows"] == len(build.calls) == 8 and s["label_mismatch"] == 0 and s["anchor_ok"] == 1
    assert s["rows_by_anchor_kind_label"] == {"final/compute/0": 5, "final/compute/1": 2, "final/restatement/0": 1}
    rec = torch.load(out / "records" / "m0.pt", weights_only=False)
    assert all("line_probs" in st and "pos_min" in st for st in rec["steps"])
    assert len(torch.load(out / "resid" / "m0.pt")["keys"]) == 4  # residuals at both anchors of both steps
    arithmetic_data.build_graph_dataset(model, gen, out, levels=("medium", "hard"))  # rerun: nothing rebuilt
    assert len(build.calls) == 8
    data = graph_data.load_dataset(out / "manifest.jsonl", out / "records", TOKEN_CLASSES, 4)
    assert len(data) == 7 and all(d.kind == "compute" for d in data)  # the restatement is left out
