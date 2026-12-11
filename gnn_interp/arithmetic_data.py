"""Arithmetic-error dataset: Gemma 2 2B (base) simplifies arithmetic expressions step by step; each step up to and
including the first incorrect one gets a label and an attribution graph at its final token.

    python -m gnn_interp.arithmetic_data generate --out outputs/arithmetic/generations   # GPU, ~20 min on an L4
    python -m gnn_interp.arithmetic_data graphs   --steps outputs/arithmetic/generations \\
        --out outputs/arithmetic/dataset                                                 # GPU, ~30 s per graph

``generate`` writes ``records/{problem_id}.pt`` (``gemma.run_problems``: tokens, steps, transcoder error norms),
``steps.jsonl`` (one row per step: ``problems.StepGrade`` fields, level, final-token position) and
``generations.jsonl`` (the generated text). ``graphs`` adds, for every problem with a labelled step, the
probability of every token (both graph anchors, ``gemma.add_anchors``) in ``records/``, the residual stream at each
step's graph input in ``resid/`` (for the linear probe) and the compact attribution graphs (``manifest.jsonl``,
``graphs/``; ``attribution.build_dataset``). ``study.load_study`` reads that directory. Both commands resume: rows
already written are skipped, so an interrupted run can rerun the same command.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from . import attribution, gemma, jsonl, problems

DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16}
# Difficulty levels: kwargs for ``problems.generate_problems``. Gemma almost never errs on easy problems, so the
# dataset uses medium, hard and xhard (``DATASET_LEVELS``), 155 problems each, problem seed 0.
LEVELS = {"easy": dict(n_ops=2, operand_range=(1, 20), max_abs=999),
          "medium": dict(n_ops=3, operand_range=(1, 50), max_abs=9999),
          "hard": dict(n_ops=4, operand_range=(1, 99), max_abs=99999),
          "xhard": dict(n_ops=5, operand_range=(10, 999), max_abs=999999)}
DATASET_LEVELS = ("medium", "hard", "xhard")
N_PER_LEVEL = 155


def generate(model, out_dir: Path, n_per_level: int = N_PER_LEVEL, levels=DATASET_LEVELS, seed: int = 0,
             max_new_tokens: int = 192) -> dict:
    """Generate ``n_per_level`` problems per level, grade every step, and summarise error rates.

    Writes ``records/{problem_id}.pt`` (``gemma.run_problems``) and ``steps.jsonl`` (one row per step: the
    ``problems.StepGrade`` fields plus level, ``pos``, the problem's ``seconds`` (generation + error norms) and
    ``n_generated`` tokens; a problem without steps gets one row with ``step_idx=None``). ``generations.jsonl``: per
    problem, the expression, answer, generated text and whether it finished.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    rec_dir, steps_path = out_dir / "records", out_dir / "steps.jsonl"
    done = {r["problem_id"] for r in jsonl.read(steps_path)}
    for level in levels:
        for p in problems.generate_problems(n_per_level, seed=seed, **LEVELS[level]):
            if p.problem_id in done:
                continue
            t = time.perf_counter()
            rec = gemma.run_problems(model, {p.problem_id: p.prompt}, rec_dir, max_new_tokens)[0]
            timing = {"seconds": time.perf_counter() - t, "n_generated": len(rec["tokens"]) - rec["n_prompt"]}
            jsonl.append(out_dir / "generations.jsonl", {
                "problem_id": p.problem_id, "level": level, "expression": p.expression, "answer": p.value,
                "completion": model.tokenizer.decode(rec["tokens"][rec["n_prompt"]:]),
                "complete": rec.get("complete")})
            grades = attribution.label_record(rec, p, model.tokenizer)
            rows = [{**asdict(g), "pos": s["pos"]} for g, s in zip(grades, rec["steps"])] or [{"step_idx": None}]
            jsonl.append(steps_path, *({"problem_id": p.problem_id, "level": level, **r, **timing} for r in rows))
    return summarize_generation(jsonl.read(steps_path))


def summarize_generation(rows: list[dict]) -> dict:
    """Per level: problems, steps, labelled steps (up to the first error), incorrect count and error rate."""
    out = {}
    for level in sorted({r["level"] for r in rows}):
        lv = [r for r in rows if r["level"] == level]
        labelled = [r for r in lv if r.get("label") is not None]
        n_bad = sum(r["label"] for r in labelled)
        out[level] = {"problems": len({r["problem_id"] for r in lv}), "labelled_steps": len(labelled),
                      "incorrect_steps": n_bad, "error_rate": n_bad / max(len(labelled), 1),
                      "seconds_per_problem": float(np.mean([r["seconds"] for r in lv if "seconds" in r] or [np.nan]))}
    return out


def build_graph_dataset(model, steps_dir: Path, out_dir: Path, levels=DATASET_LEVELS, max_feature_nodes: int = 4096,
                        batch_size: int = 64) -> dict:
    """Graphs at each labelled step's final token for every problem of a ``generate`` run with a labelled step.

    1. Per problem: its record with both anchors (``gemma.add_anchors``: every token's probability, for the
       confidence baselines) in ``records/``, and the residual stream at both anchors' last input positions in
       ``resid/`` (``{"keys": [(step_idx, anchor, pos)], "resid"}``, for the linear probe).
    2. ``attribution.build_dataset`` (``manifest.jsonl``, ``graphs/``) at the "final" anchor.

    One model load; resumable at every stage. Returns per-anchor counts and checks (``summarize_dataset``).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    steps = jsonl.read(steps_dir / "steps.jsonl")
    pids = sorted({r["problem_id"] for r in steps if r.get("label") is not None and r["level"] in levels})
    gens = {g["problem_id"]: g for g in jsonl.read(steps_dir / "generations.jsonl")}
    rec_dir, resid_dir = out_dir / "records", out_dir / "resid"
    rec_dir.mkdir(exist_ok=True)
    resid_dir.mkdir(exist_ok=True)
    paths, by_id = [], {}
    for pid in pids:
        path = rec_dir / f"{pid}.pt"
        if not path.exists():
            rec = torch.load(steps_dir / "records" / f"{pid}.pt", weights_only=False)
            gemma.add_anchors(rec, model.tokenizer, gemma.token_probs(model, rec["tokens"]))
            keys = [(i, a, p) for i, s in enumerate(rec["steps"])
                    for a, p in attribution.anchor_positions(s, attribution.ANCHORS).items()]
            resid = gemma.residual_stream(model, rec["tokens"], [p - 1 for *_, p in keys])
            torch.save({"keys": keys, "resid": resid}, resid_dir / f"{pid}.pt")
            jsonl.save_atomic(rec, path)  # written last: marks the problem done
        paths.append(path)
        g = gens[pid]
        by_id[pid] = problems.Problem(pid, g["expression"], g["answer"], LEVELS[g["level"]]["n_ops"],
                                      problems.make_prompt(g["expression"]))
    manifest = attribution.build_dataset(model, paths, by_id, out_dir, anchors=("final",),
                                         max_feature_nodes=max_feature_nodes, batch_size=batch_size)
    return summarize_dataset(jsonl.read(manifest), steps)


def summarize_dataset(rows: list[dict], steps: list[dict]) -> dict:
    """Counts and checks of a ``build_graph_dataset`` run: rows per anchor/kind/label, labels equal to the
    generation run's, the share of graphs whose rank-1 logit is the written token (should be 1)."""
    labels = {(r["problem_id"], r["step_idx"]): r["label"] for r in steps}
    count = {}
    for r in rows:
        key = f"{r['anchor']}/{r['kind']}/{r['label']}"
        count[key] = count.get(key, 0) + 1
    return {"rows": len(rows), "rows_by_anchor_kind_label": dict(sorted(count.items())),
            "label_mismatch": sum(labels.get((r["problem_id"], r["step_idx"])) != r["label"] for r in rows),
            "anchor_ok": float(np.mean([r["anchor_ok"] for r in rows])) if rows else float("nan"),
            "n_logits": sorted({r["n_logits"] for r in rows})}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["generate", "graphs"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=Path, help="graphs: the generate output directory")
    ap.add_argument("--n", type=int, default=N_PER_LEVEL, help="generate: problems per level")
    ap.add_argument("--levels", nargs="+", default=list(DATASET_LEVELS), choices=list(LEVELS))
    ap.add_argument("--dtype", default="bfloat16", choices=list(DTYPES), help="float32 does not fit an L4")
    ap.add_argument("--max-feature-nodes", type=int, default=4096)
    ap.add_argument("--batch-size", type=int, default=64, help="attribution batch size (256 OOMs on an L4 in bf16)")
    a = ap.parse_args(argv)
    if a.command == "graphs" and a.steps is None:
        ap.error("graphs needs --steps")
    a.out.mkdir(parents=True, exist_ok=True)
    model = gemma.load_model("cuda" if torch.cuda.is_available() else None, DTYPES[a.dtype], gemma.MODELS["base"])
    if a.command == "generate":
        result = generate(model, a.out, a.n, a.levels)
    else:
        result = build_graph_dataset(model, a.steps, a.out, a.levels, a.max_feature_nodes, a.batch_size)
    jsonl.save_text(a.out / "summary.json", json.dumps(result, indent=2, default=float))
    print(json.dumps(result, indent=2, default=float))


if __name__ == "__main__":
    main()
