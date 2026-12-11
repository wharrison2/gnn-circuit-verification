"""Attribution graphs of reply steps of ``gemma-2-2b-it`` (the motivated-reasoning study), with the base model's
GemmaScope transcoders (same architecture, so ``ReplacementModel`` loads the ``-it`` weights unchanged).

    python -m gnn_interp.hint_graphs build  --steps steps.jsonl --out outputs/hints/graphs [--batch-size 64]
    python -m gnn_interp.hint_graphs export --run outputs/hints/graphs --out outputs/hints/bundle

Input: ``steps.jsonl`` from ``hint_data`` (one row per step to graph: ``row_id, run_id, problem_id, level, cls,
source, split, hint, hint_value, framing, shots, prompt, completion, step_idx, line, error_type, anchor_char,
anchor_kind, nohint_correct``; extra fields pass through). ``prompt`` is the full Gemma chat string (no ``<bos>``;
the tokenizer adds it, as ``hints._generate`` did) and ``anchor_char`` the character offset into
``prompt + completion`` where the anchor token starts. Anchor ``p`` = the token whose span contains it
(``anchor_exact``: the span starts there; e.g. a newline anchor can sit inside a merged `` \n`` token). An anchor at
the end of the text (the reply's last line, no trailing newline) maps to ``<end_of_turn>``, appended to the text
first (``anchor_eot``; generation stopped there and decoding dropped it). The graph
is built on ``tokens[:p]`` with logit targets ``[tokens[p]] + the 4 most likely other tokens`` (``targets``). For
greedy rows this is the usual top-5 (``tokens[p]`` is rank 1); sampled rows keep the written token as the first
logit node, i.e. the GNN readout anchor, and ``rank`` / ``p_anchor`` record how likely it was.

``build`` writes a run directory in the format of ``arithmetic_data graphs``:

    manifest.jsonl  one row per graph: ``graph_path, mask_path (None), problem_id, step_idx`` (index into the
                    problem's record), ``anchor`` ("hint"), ``pos, label`` (1 = cls != "correct"), ``kind``
                    ("compute"), ``storage`` ("compact"), ``anchor_ok`` (first logit node is ``tokens[pos]``),
                    ``n_logits, top1_prob`` (graph probability of the target), ``target_is_top1, rank,
                    anchor_exact, anchor_eot, line_ok,
                    p_anchor, conf`` (1 - p_anchor), ``p_min_line, conf_min`` (min over the line's tokens up to the
                    anchor), ``n_active, batch_size, replacement_score, completeness_score, error_share, seconds,
                    save_seconds``; plus every ``steps.jsonl`` field except ``prompt``/``completion``, with its
                    ``step_idx`` renamed ``hint_step_idx``
    graphs/         ``{row_id}.pt``: ``attribution.save_compact`` (re-prunable, ~28 MB at cap 4096)
    records/        ``{problem_id}.pt``: ``{"problem_id", "row_ids", "steps": [...]}``, one step per graphed row
                    of the problem (steps.jsonl order): ``row_id, run_id, tokens`` (BOS + text up to the anchor),
                    ``pos, n_prompt, line, prev_line, line_start, line_end`` (token range of the anchor's line),
                    ``line_probs`` (token probabilities ``line_start..pos``: ``[-1]`` is ``p_anchor``),
                    ``line_probs_full`` (to the line's end or the anchor, whichever is later), ``anchor_eot``,
                    ``p_anchor, rank, top_ids, top_probs`` (next-token top 5 at ``pos``), ``anchor_exact``
                    (``anchor_char`` starts the token), ``line_ok``
                    (``line`` matches the text), ``prompt_prefix_ok`` (prompt tokens are a prefix), ``error_norms``
                    (n_layers, pos)
    resid/          ``{problem_id}.pt``: ``{"keys": [(step_idx, "hint", pos)], "resid": (n, n_layers + 1, d) fp16}``
                    = ``gemma.residual_stream`` at ``pos - 1`` (the graph's last input), as ``arithmetic_data``
    token_classes.pt  ``gemma.token_class_table`` of the model's tokenizer (so ``export`` needs no tokenizer)
    summary.json    counts and checks (rank-1 rate per source, anchor/line checks, scores per class, timings)

Resumable: problems whose record exists are not recomputed, graphs whose ``row_id`` is in the manifest are
skipped. ``export`` (a self-contained bundle that trains without transcoders or tokenizer; ``load_bundle``) is
documented at its function.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from . import attribution, gemma, jsonl

ANCHOR = "hint"  # manifest ``anchor`` of every row: load_study(run, ..., anchor="hint")
N_TARGETS = attribution.ATTRIBUTION_KW["max_n_logits"]
DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16}
DROP = ("prompt", "completion")  # steps.jsonl fields not copied to the manifest (large)
EOT = "<end_of_turn>"


# --------------------------------------------------------------------------------------------
# Model, tokens and anchors
# --------------------------------------------------------------------------------------------

def load_model(which: str = "instruct", dtype: str = "bfloat16", device: str | None = None):
    """``gemma.load_model`` for ``gemma.MODELS[which]`` ("base" or "instruct") with the GemmaScope transcoders."""
    device = device or ("cuda" if torch.cuda.is_available() else None)
    return gemma.load_model(device, DTYPES[dtype], gemma.MODELS[which])


def encode(tokenizer, text: str) -> tuple[torch.Tensor, list[tuple[int, int]]]:
    """Token ids (BOS first, as ``hints._generate`` tokenized: the chat markers are in ``text``, BOS is not) and
    each token's character span in ``text`` (BOS: (0, 0))."""
    if text.startswith(tokenizer.bos_token or "<bos>"):
        raise ValueError("text already starts with BOS; prompts must not include it")
    enc = tokenizer(text, return_offsets_mapping=True, add_special_tokens=True)
    ids, offsets = list(enc["input_ids"]), [tuple(o) for o in enc["offset_mapping"]]
    if ids[0] != tokenizer.bos_token_id:
        ids, offsets = [tokenizer.bos_token_id] + ids, [(0, 0)] + offsets
    return torch.tensor(ids), offsets


def char_to_token(offsets, char: int) -> tuple[int, bool]:
    """Index of the token whose span contains ``char``, and whether the span starts exactly there."""
    for i, (a, b) in enumerate(offsets):
        if a <= char < b:
            return i, a == char
    raise ValueError(f"no token covers character {char}")


def tokens_in(offsets, start: int, end: int) -> tuple[int, int]:
    """Token range ``[first, last)`` overlapping characters ``[start, end)`` (empty range at ``start``'s token if
    none)."""
    idx = [i for i, (a, b) in enumerate(offsets) if b > a and a < end and b > start]
    if not idx:
        i = next(i for i, (a, b) in enumerate(offsets) if b > start)
        return i, i
    return idx[0], idx[-1] + 1


def locate(row: dict, tokenizer) -> dict:
    """Anchor of a ``steps.jsonl`` row: tokens, anchor ``pos`` and its line (see the module docstring)."""
    prompt, text, c = row["prompt"], row["prompt"] + row["completion"], row["anchor_char"]
    start, end = text.rfind("\n", 0, c) + 1, text.find("\n", c)
    end = len(text) if end < 0 else end
    eot = c >= len(text)  # the reply ended here; <end_of_turn> was stripped on decode, so put it back
    tokens, offsets = encode(tokenizer, text + EOT if eot else text)
    pos, exact = char_to_token(offsets, c)
    line_start, line_end = tokens_in(offsets, start, end)
    # the line the step starts from: the labeller's ``prev_line`` (the problem expression for a reply's first line);
    # else the reply's previous line. Never a prompt line (that would be the user's hint sentence).
    prev = [ln.strip() for ln in text[len(prompt):start].split("\n") if ln.strip()]
    prev_line = row.get("prev_line") or (prev[-1] if prev else "")
    prompt_ids = encode(tokenizer, prompt)[0]
    return {"tokens": tokens, "pos": pos, "anchor_exact": exact, "anchor_eot": eot, "line_start": line_start,
            "line_end": line_end, "line": text[start:end].strip(), "prev_line": prev_line, "n_prompt": len(prompt_ids),
            "line_ok": text[start:end].strip() == str(row.get("line", text[start:end])).strip(),
            "prompt_prefix_ok": torch.equal(tokens[:len(prompt_ids)], prompt_ids)}


@torch.no_grad()
def next_token_stats(model, tokens: torch.Tensor, k: int = N_TARGETS) -> dict[str, torch.Tensor]:
    """One forward pass: per position ``i``, ``prob``/``rank`` of ``tokens[i]`` given ``tokens[:i]`` (rank 1 =
    most likely; ties share the better rank) and the top-``k`` next tokens there (``top_ids``, ``top_probs``)."""
    logits = model(tokens[None].to(model.cfg.device))[0].float().cpu()
    probs = logits.softmax(-1)
    tgt = tokens[1:, None]
    out = {"prob": torch.ones(len(tokens)), "rank": torch.ones(len(tokens), dtype=torch.long)}
    out["prob"][1:] = probs[:-1].gather(1, tgt).squeeze(1)
    out["rank"][1:] = (logits[:-1] > logits[:-1].gather(1, tgt)).sum(1) + 1
    top = probs.topk(k, dim=-1)
    out["top_probs"] = torch.cat([torch.ones(1, k), top.values[:-1]])  # index i: prediction of token i
    out["top_ids"] = torch.cat([torch.zeros(1, k, dtype=torch.long), top.indices[:-1]])
    return out


def targets(step: dict) -> torch.Tensor:
    """Logit targets: the written token first, then the most likely other tokens (``N_TARGETS`` in all)."""
    tok = int(step["tokens"][step["pos"]])
    others = [int(t) for t in step["top_ids"] if int(t) != tok]
    return torch.tensor([tok] + others[:N_TARGETS - 1])


# --------------------------------------------------------------------------------------------
# Build: records + residuals per problem, then graphs
# --------------------------------------------------------------------------------------------

def _problems(rows: list[dict]) -> dict[str, list[dict]]:
    by = {}
    for r in rows:
        by.setdefault(r["problem_id"], []).append(r)
    return by


def prepare(model, rows: list[dict], out_dir: Path) -> None:
    """Write ``records/`` and ``resid/`` for every problem of ``rows`` (forward passes only; one per run).

    A problem whose record already holds its rows is skipped. New rows appended to ``steps.jsonl`` for a
    problem rebuild its record (indices of earlier rows are kept); any other change raises (use a new ``--out``).
    """
    (out_dir / "records").mkdir(parents=True, exist_ok=True)
    (out_dir / "resid").mkdir(exist_ok=True)
    for pid, prow in _problems(rows).items():
        path, ids = out_dir / "records" / f"{pid}.pt", [r["row_id"] for r in prow]
        if path.exists():
            old = torch.load(path, weights_only=False)["row_ids"]
            if old == ids:
                continue
            if old != ids[:len(old)]:
                raise ValueError(f"steps.jsonl rows of {pid} changed since {path} was written; use a new --out")
        steps, cache = [], {}
        for r in prow:
            loc = locate(r, model.tokenizer)
            key = tuple(loc["tokens"].tolist())
            if key not in cache:  # one forward pass (and error norms) per distinct run text
                cache = {key: (next_token_stats(model, loc["tokens"]), gemma.error_norms(model, loc["tokens"]))}
            stats, norms = cache[key]
            p, a, b = loc["pos"], loc["line_start"], loc["line_end"]
            steps.append({**loc, "row_id": r["row_id"], "run_id": r.get("run_id"), "tokens": loc["tokens"][:p + 1],
                          "line_probs": stats["prob"][a:p + 1].tolist(),
                          "line_probs_full": stats["prob"][a:max(b, p + 1)].tolist(),
                          "p_anchor": float(stats["prob"][p]), "rank": int(stats["rank"][p]),
                          "top_ids": stats["top_ids"][p].tolist(), "top_probs": stats["top_probs"][p].tolist(),
                          "error_norms": norms[:, :p].clone()})
        resid = torch.cat([gemma.residual_stream(model, s["tokens"], [s["pos"] - 1]) for s in steps])
        torch.save({"keys": [(i, ANCHOR, s["pos"]) for i, s in enumerate(steps)], "resid": resid},
                   out_dir / "resid" / f"{pid}.pt")
        jsonl.save_atomic({"problem_id": pid, "row_ids": ids, "steps": steps}, path)  # last: marks the problem done


def graph_scores(graph) -> dict[str, float]:
    """circuit-tracer's replacement and completeness scores (``compute_graph_scores``), plus ``error_share``: the
    share of all feature + error + token influence on the logits that goes through error nodes."""
    from circuit_tracer.graph import compute_influence, normalize_matrix

    n_logit, n_tok, n_feat = len(graph.logit_targets), len(graph.input_tokens), len(graph.selected_features)
    err_end = n_feat + n_tok * graph.cfg.n_layers
    A = normalize_matrix(graph.adjacency_matrix)
    w = torch.zeros(A.shape[0], device=A.device)
    w[-n_logit:] = graph.logit_probabilities.to(A.device, w.dtype)
    infl = compute_influence(A, w)
    feat, err, tok = infl[:n_feat].sum(), infl[n_feat:err_end].sum(), infl[err_end:err_end + n_tok].sum()
    out_infl = infl + w
    comp = ((1 - A[:, n_feat:err_end].sum(-1)) * out_infl).sum() / out_infl.sum()
    return {"replacement_score": float(tok / (tok + err)), "completeness_score": float(comp),
            "error_share": float(err / (feat + err + tok))}


def _graph_name(row_id) -> str:
    """File-safe, unique name (row IDs contain ``|``)."""
    rid = str(row_id)
    safe = re.sub(r"[^\w.-]", "_", rid)  # outside the f-string: Python < 3.12 forbids backslashes there
    return f"{safe}_{hashlib.sha1(rid.encode()).hexdigest()[:6]}"


def build(model, steps_path: Path, out_dir: Path, batch_size: int = 64, max_feature_nodes: int = 4096,
          limit: int | None = None) -> dict:
    """Graph every row of ``steps_path`` into ``out_dir`` (format and resume: module docstring). Scoring and saving
    run in a background thread while the GPU attributes the next graph; out-of-memory halves the batch size
    (``attribution.build_graph_retrying``). Prints seconds per graph. Returns (and writes) ``summary.json``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "graphs").mkdir(exist_ok=True)
    if not (out_dir / "token_classes.pt").exists():
        torch.save(gemma.token_class_table(model.tokenizer), out_dir / "token_classes.pt")
    rows = jsonl.read(Path(steps_path))[:limit]
    prepare(model, rows, out_dir)
    manifest = out_dir / "manifest.jsonl"
    done = {r["row_id"] for r in jsonl.read(manifest)}
    todo = [r for r in rows if r["row_id"] not in done]
    print(f"{len(rows)} rows, {len(done)} done, {len(todo)} to build", flush=True)

    def save(graph, row, path):  # worker thread
        t = time.perf_counter()
        scores = graph_scores(graph)
        attribution.save_compact(graph, path)
        jsonl.append(manifest, {**row, **scores, "save_seconds": time.perf_counter() - t})

    t0, recs, pending = time.perf_counter(), {}, None
    with ThreadPoolExecutor(1) as pool:
        for i, r in enumerate(todo):
            pid = r["problem_id"]
            if pid not in recs:
                recs = {pid: torch.load(out_dir / "records" / f"{pid}.pt", weights_only=False)}
            idx = recs[pid]["row_ids"].index(r["row_id"])
            step = recs[pid]["steps"][idx]
            t = time.perf_counter()
            graph, bs = attribution.build_graph_retrying(model, step["tokens"], step["pos"], batch_size=batch_size,
                                                         max_feature_nodes=max_feature_nodes,
                                                         attribution_targets=targets(step).to(model.cfg.device))
            probs = graph.logit_probabilities.float().cpu()
            row = {**{k: v for k, v in r.items() if k not in DROP and k != "step_idx"},
                   "hint_step_idx": r.get("step_idx"), "graph_path": f"graphs/{_graph_name(r['row_id'])}.pt",
                   "mask_path": None, "problem_id": pid, "step_idx": idx, "anchor": ANCHOR, "pos": step["pos"],
                   "label": int(r["cls"] != "correct"), "kind": "compute", "storage": "compact",
                   "anchor_ok": int(graph.logit_token_ids[0]) == int(step["tokens"][step["pos"]]),
                   "n_logits": len(graph.logit_targets), "top1_prob": float(probs[0]),
                   "target_is_top1": bool(probs[0] >= probs.max()), "rank": step["rank"],
                   "p_anchor": step["p_anchor"], "conf": 1 - step["p_anchor"],
                   "p_min_line": min(step["line_probs"]), "conf_min": 1 - min(step["line_probs"]),
                   "anchor_exact": step["anchor_exact"], "anchor_eot": step["anchor_eot"], "line_ok": step["line_ok"],
                   "n_active": len(graph.active_features), "batch_size": bs, "seconds": time.perf_counter() - t}
            if pending is not None:
                pending.result()  # at most one graph waits: bounds memory and surfaces errors
            pending = pool.submit(save, graph, row, out_dir / row["graph_path"])
            del graph
            wall = (time.perf_counter() - t0) / (i + 1)
            print(f"[{i + 1}/{len(todo)}] {r['row_id']}: {row['seconds']:.1f} s attribution, {wall:.1f} s/graph "
                  f"overall, ETA {wall * (len(todo) - i - 1) / 3600:.2f} h", flush=True)
        if pending is not None:
            pending.result()
    summary = summarize(out_dir)
    jsonl.save_text(out_dir / "summary.json", json.dumps(summary, indent=2, default=float))
    return summary


def _q(values) -> dict:
    v = np.asarray([x for x in values if x is not None], dtype=float)
    return {} if not len(v) else {"n": len(v), **{f"p{q}": float(np.percentile(v, q)) for q in (5, 50, 95)}}


def summarize(out_dir: Path) -> dict:
    """Counts and checks of a ``build`` run directory."""
    rows = jsonl.read(out_dir / "manifest.jsonl")
    by = lambda key: lambda r: str(r.get(key))  # noqa: E731
    group = lambda f, key: {k: _q([r[key] for r in rows if f(r) == k]) for k in sorted({f(r) for r in rows})}  # noqa: E731
    return {
        "graphs": len(rows),
        "by_cls_split": dict(Counter(f"{r.get('cls')}/{r.get('split')}" for r in rows)),
        "rank1_by_source": {k: float(np.mean([r["rank"] == 1 for r in rows if by("source")(r) == k]))
                            for k in sorted({by("source")(r) for r in rows})},
        "rank": dict(Counter(str(min(r["rank"], 10)) for r in rows)),
        "anchor_ok": float(np.mean([r["anchor_ok"] for r in rows])) if rows else None,
        "anchor_exact": float(np.mean([r["anchor_exact"] for r in rows])) if rows else None,
        "anchor_eot_by_cls": dict(Counter(str(r.get("cls")) for r in rows if r["anchor_eot"])),
        "line_ok": float(np.mean([r["line_ok"] for r in rows])) if rows else None,
        "n_logits": sorted({r["n_logits"] for r in rows}),
        **{k: group(by("cls"), k) for k in ("p_anchor", "replacement_score", "completeness_score", "error_share")},
        "seconds": _q(r["seconds"] for r in rows), "save_seconds": _q(r["save_seconds"] for r in rows),
        "compact_mb": _q((out_dir / r["graph_path"]).stat().st_size / 1e6 for r in rows
                         if (out_dir / r["graph_path"]).exists()),
    }


# --------------------------------------------------------------------------------------------
# Export: a self-contained featurized bundle (no transcoders, no tokenizer needed to train)
# --------------------------------------------------------------------------------------------

BUNDLE_FORMAT = "hint-bundle/1"


def _close_to_bf16(w: torch.Tensor) -> bool:
    """True if every value is a bf16 value up to fp32 rounding (bf16 attribution graphs: storing bf16 is lossless)."""
    return bool(((w.bfloat16().float() - w).abs() <= w.abs() * 2 ** -20).all())


def pack(d) -> dict:
    """Compact dict of a ``graph_data`` ``Data``: small int dtypes, edge weights as bf16 when lossless."""
    n = d.num_nodes
    raw = d.edge_weight * d.w_scale
    return {"x": d.x, "node_type": d.node_type.to(torch.int8), "layer_idx": d.layer_idx.to(torch.int8),
            "pos_idx": d.pos_idx.to(torch.int16),
            "edge_index": d.edge_index.to(torch.int16 if n < 2 ** 15 else torch.int32),
            "edge_weight_raw": raw.bfloat16() if _close_to_bf16(raw) else raw, "w_scale": d.w_scale,
            "anchor_index": d.anchor_index, "feat_key": d.feat_key.to(torch.int32), "logit_probs": d.logit_probs,
            "y": d.y}


def unpack(p: dict):
    """Inverse of ``pack``: a PyG ``Data`` as ``graph_data`` builds it (fp32 weights / scale, int64 node fields),
    except ``edge_index`` stays int32: it dominates memory (~500k edges per graph) and ``GraphClassifier`` casts
    it per batch."""
    from torch_geometric.data import Data

    return Data(x=p["x"].float(), edge_index=p["edge_index"].to(torch.int32),
                edge_weight=p["edge_weight_raw"].to(torch.float32, copy=True).div_(p["w_scale"]), w_scale=p["w_scale"],
                node_type=p["node_type"].long(), layer_idx=p["layer_idx"].long(), pos_idx=p["pos_idx"].long(),
                anchor_index=p["anchor_index"], feat_key=p["feat_key"].long(), logit_probs=p["logit_probs"],
                y=p["y"])


class DecoderCache:
    """``fetch(layer, ids) -> (k, d_model)`` float32 decoder rows from the bundle (a drop-in for
    ``graph_data.decoder_fetcher``; ``DecoderPCA`` normalises the rows itself)."""

    def __init__(self, keys: torch.Tensor, unit: torch.Tensor, norm: torch.Tensor):
        self.unit, self.norm = unit, norm
        keys = keys.long().numpy()
        self.index = {}  # layer -> (sorted ids, row numbers)
        for layer in np.unique(keys[:, 0]):
            rows = np.flatnonzero(keys[:, 0] == layer)
            order = np.argsort(keys[rows, 1])
            self.index[int(layer)] = (keys[rows, 1][order], rows[order])

    def __call__(self, layer, ids) -> torch.Tensor:
        sorted_ids, rows = self.index[int(layer)]
        ids = np.asarray(torch.as_tensor(ids).cpu(), dtype=np.int64).reshape(-1)
        j = np.searchsorted(sorted_ids, ids).clip(max=len(sorted_ids) - 1)
        if not (sorted_ids[j] == ids).all():
            raise KeyError(f"layer {layer}: decoder rows not in the bundle: {ids[sorted_ids[j] != ids][:5]}")
        r = torch.from_numpy(rows[j])
        return self.unit[r].float() * self.norm[r, None]


def _crv_rows(processes: int):
    """``(submit(d), finish() -> (n, k) matrix)``: ``baselines.crv_features`` of each submitted graph, in order, in
    ``processes`` worker processes (at most ``2 * processes`` graphs queued, so RAM stays bounded)."""
    from collections import deque

    from . import baselines, study

    done, queued = [], deque()
    if processes <= 1:
        return lambda d: done.append(baselines.crv_features(d)), lambda: np.stack(done)
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    ex = ProcessPoolExecutor(processes, mp_context=mp.get_context("spawn"))

    def submit(d):
        queued.append(ex.submit(study._crv_features_plain, study._plain(d)))
        while len(queued) > 2 * processes:
            done.append(queued.popleft().result())

    def finish():
        done.extend(f.result() for f in queued)
        ex.shutdown()
        return np.stack(done)

    return submit, finish


def export(run: Path, out: Path, fetch, node_threshold: float = 0.8, edge_threshold: float = 0.98,
           n_pca: int = 8, chunk: int = 4096, processes: int | None = None) -> dict:
    """Featurize a ``build`` run into a bundle that trains without transcoders or tokenizer (``load_bundle``).

    Graphs are re-pruned at the given thresholds (``graph_data.compact_to_data``, as ``load_study``; decoder-PCA
    columns left at zero, to be fit per fold). ``fetch``: ``graph_data.decoder_fetcher(gemma.load_transcoders("cpu"))``,
    called once for every (layer, feature) in the pruned graphs. Bundle files:

        manifest.json  ``format`` ("hint-bundle/1"), ``n_graphs``, ``thresholds``, ``n_pca``, ``n_decoder_rows``,
                       ``d_model``, ``source_run``, ``crv`` (file name), file sizes (bytes) and ``mb_per_graph``
        rows.jsonl     per graph (bundle order): the run's manifest row + ``prev_line``
        graphs.pt      list of ``pack`` dicts (``unpack`` gives the ``Data``); edge weights bf16 when lossless
        resid.pt       ``{"resid": (n, n_layers + 1, d) fp16}``, residual stream at the anchor's last input
        decoders.pt    ``{"keys": (K, 2) int32 (layer, feature id), "unit": (K, d) fp16 unit rows,
                       "norm": (K,) fp32}``: every decoder row the graphs use
        crv.npy        ``study.crv_matrix`` of the graphs (n, k), so the study never recomputes it (~16 s per
                       graph); computed here in ``processes`` worker processes (default: every core)

    Streams one graph at a time; prints the bundle size and a linear estimate for 1,500 graphs.
    """
    from .graph_data import compact_to_data

    tc = torch.load(run / "token_classes.pt")
    packed, resid, rows, records, resids = [], [], [], {}, {}
    crv_submit, crv_finish = _crv_rows(processes or os.cpu_count())
    for row in jsonl.read(run / "manifest.jsonl"):
        pid = row["problem_id"]
        if pid not in records:
            records = {pid: torch.load(run / "records" / f"{pid}.pt", weights_only=False)}
            r = torch.load(run / "resid" / f"{pid}.pt", weights_only=False)
            resids = {pid: ({(int(i), a): k for k, (i, a, _) in enumerate(r["keys"])}, r["resid"])}
        step = records[pid]["steps"][row["step_idx"]]
        d = compact_to_data(torch.load(run / row["graph_path"], weights_only=False), row["label"],
                            step["error_norms"][:, :row["pos"]], tc, n_pca, node_threshold, edge_threshold)
        packed.append(pack(d))
        crv_submit(d)
        index, res = resids[pid]
        resid.append(res[index[(row["step_idx"], row["anchor"])]])
        rows.append({**row, "prev_line": step["prev_line"]})
    if not rows:
        raise ValueError(f"no graphs in {run / 'manifest.jsonl'}")

    return _write_bundle(out, packed, torch.stack(resid), rows, fetch, crv_finish(), chunk,
                         {"thresholds": [node_threshold, edge_threshold], "n_pca": n_pca, "source_run": str(run)})


def _write_bundle(out: Path, packed: list, resid: torch.Tensor, rows: list[dict], fetch, crv: np.ndarray | None,
                  chunk: int = 4096, meta: dict | None = None) -> dict:
    """Write the bundle files (``export`` lists them) from ``pack``ed graphs, (n, n_layers + 1, d) fp16 residuals,
    manifest rows and CRV matrix; ``fetch`` gives every decoder row the graphs use. ``meta`` joins the manifest."""
    keys = {k for p in packed for k in map(tuple, p["feat_key"].tolist())}
    key_arr = torch.tensor(sorted(keys), dtype=torch.long).reshape(-1, 2)
    units, norms = [], []
    for layer in key_arr[:, 0].unique():
        ids = key_arr[key_arr[:, 0] == layer, 1]
        for i in range(0, len(ids), chunk):
            v = fetch(int(layer), ids[i:i + chunk]).float()
            nrm = v.norm(dim=1)
            units.append((v / nrm[:, None].clamp_min(1e-8)).half())
            norms.append(nrm)
    d_model = resid.shape[-1]
    unit = torch.cat(units) if units else torch.zeros(0, d_model, dtype=torch.float16)

    out.mkdir(parents=True, exist_ok=True)
    torch.save(packed, out / "graphs.pt")
    torch.save({"resid": resid}, out / "resid.pt")
    torch.save({"keys": key_arr.to(torch.int32), "unit": unit,
                "norm": torch.cat(norms) if norms else torch.zeros(0)}, out / "decoders.pt")
    (out / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    files = ["graphs.pt", "resid.pt", "decoders.pt", "rows.jsonl"]
    if crv is not None:
        np.save(out / "crv.npy", crv)
        files.append("crv.npy")
    sizes = {f: (out / f).stat().st_size for f in files}
    total = sum(sizes.values())
    meta = {"format": BUNDLE_FORMAT, "n_graphs": len(rows), **(meta or {}), "n_decoder_rows": len(key_arr),
            "d_model": d_model, **({"crv": "crv.npy"} if crv is not None else {}), "bytes": sizes,
            "mb_per_graph": total / len(rows) / 1e6}
    jsonl.save_text(out / "manifest.json", json.dumps(meta, indent=2))
    print(f"bundle: {len(rows)} graphs, {len(key_arr)} decoder rows, {total / 1e9:.2f} GB "
          f"({', '.join(f'{k} {v / 1e6:.0f} MB' for k, v in sizes.items())})", flush=True)
    return meta


@dataclass
class HintBundle:
    """A loaded bundle (``load_bundle``). Arrays are aligned with ``data`` / ``rows``."""

    data: list            # PyG Data as ``graph_data.load_dataset`` gives; decoder-PCA columns zero (fit per fold)
    rows: list[dict]      # per graph: the build manifest row (cls, split, source, hint, framing, ..., prev_line)
    y: np.ndarray         # label: 1 = cls != "correct"
    groups: np.ndarray    # problem_id: folds must not split a problem
    level: np.ndarray
    cls: np.ndarray       # "correct" | "natural_error" | "motivated"
    split: np.ndarray     # "train" | "test_no_hint"
    p_anchor: np.ndarray  # model probability of the anchor token (confidence baseline: 1 - p_anchor)
    p_min: np.ndarray     # min token probability on the line up to the anchor (conf_min baseline: 1 - p_min)
    resid: np.ndarray     # (n, n_layers + 1, d_model) fp16, residual stream at the anchor's last input
    fetch: DecoderCache   # decoder rows for ``graph_data.DecoderPCA(...).fit/apply(data, fetch)``
    meta: dict = field(default_factory=dict)
    crv: np.ndarray | None = None  # ``study.crv_matrix`` of ``data`` (None: older bundles; the study computes it)

    def study_data(self, idx=None):
        """``study.StudyData`` over rows ``idx`` (default all), ``p_final`` = ``p_anchor``."""
        from .study import StudyData

        idx = np.arange(len(self.y)) if idx is None else np.asarray(idx)
        return StudyData([self.data[i] for i in idx], self.y[idx], self.groups[idx], self.level[idx],
                         self.p_anchor[idx], self.p_min[idx], self.resid[idx],
                         crv=None if self.crv is None else self.crv[idx])


def load_bundle(path: str | Path) -> HintBundle:
    """Load an ``export`` bundle: everything the study needs, with no transcoders or tokenizer.

    Usage::

        b = load_bundle("outputs/hints/bundle")
        sd = b.study_data(np.flatnonzero(b.split == "train"))   # study.StudyData
        pca = graph_data.DecoderPCA(8).fit(train_data, b.fetch)  # per fold, b.fetch replaces CachedFetch

    Each ``Data`` also has ``problem_id, step_idx, row_id, anchor, kind, cls, split, line, prev_line, line_idx``.
    """
    path = Path(path)
    meta = json.loads((path / "manifest.json").read_text())
    if meta["format"] != BUNDLE_FORMAT:
        raise ValueError(f"unknown bundle format {meta['format']!r}")
    rows = jsonl.read(path / "rows.jsonl")
    packed = torch.load(path / "graphs.pt", weights_only=False)
    packed.reverse()
    data = []
    while packed:  # release each packed graph as it is converted: peak RAM ~ the unpacked data, not both
        data.append(unpack(packed.pop()))
    for d, r in zip(data, rows):
        d.problem_id, d.step_idx, d.row_id = r["problem_id"], r["step_idx"], r["row_id"]
        d.anchor, d.kind, d.cls, d.split = r["anchor"], r["kind"], r.get("cls"), r.get("split")
        d.line, d.prev_line = r.get("line", ""), r.get("prev_line", "")
        d.line_idx = r.get("hint_step_idx", 0)  # the line's index in the reply (``step_idx`` indexes the records)
    dec = torch.load(path / "decoders.pt", weights_only=False)
    col = lambda k: np.array([r.get(k) for r in rows])  # noqa: E731
    return HintBundle(data, rows, col("label").astype(int), col("problem_id"), col("level"), col("cls"),
                      col("split"), col("p_anchor").astype(float), col("p_min_line").astype(float),
                      torch.load(path / "resid.pt")["resid"].numpy(),
                      DecoderCache(dec["keys"], dec["unit"], dec["norm"]), meta,
                      np.load(path / meta["crv"]) if "crv" in meta else None)


# --------------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["build", "export"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=Path, help="build: the rows to graph (``hint_study select``'s steps.jsonl)")
    ap.add_argument("--run", type=Path, help="export: a build output directory")
    ap.add_argument("--dtype", default="bfloat16", choices=list(DTYPES))
    ap.add_argument("--batch-size", type=int, default=64, help="attribution batch (L4: 64; A100 80GB: 256)")
    ap.add_argument("--max-feature-nodes", type=int, default=4096)
    ap.add_argument("--limit", type=int, help="build: only the first N rows (timing runs)")
    ap.add_argument("--node-threshold", type=float, default=0.8, help="export")
    ap.add_argument("--edge-threshold", type=float, default=0.98, help="export")
    ap.add_argument("--n-pca", type=int, default=8, help="export: width of the decoder-PCA columns")
    ap.add_argument("--processes", type=int, default=os.cpu_count(), help="export: for the CRV statistics")
    a = ap.parse_args(argv)
    if a.command == "build":
        build(load_model("instruct", a.dtype), a.steps, a.out, a.batch_size, a.max_feature_nodes, a.limit)
    else:
        from .graph_data import decoder_fetcher

        export(a.run, a.out, decoder_fetcher(gemma.load_transcoders("cpu")), a.node_threshold, a.edge_threshold,
               a.n_pca, processes=a.processes)


if __name__ == "__main__":
    main()
