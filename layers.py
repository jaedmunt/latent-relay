# /// script
# requires-python = ">=3.10"
# dependencies = ["torch", "transformers", "numpy"]
# ///
"""Why does the hidden-state hand-over fail from layer 20 when attention memory from layers 15-29 works?

Three checks, all on SmolLM2-135M-Instruct:

  grid     Read A at layer k, write into B at layer j, for k and j apart (not just k = j).
  windows  Write A's layer-l notes into B at every layer l in a range, not at one layer.
           (Attention-memory transfer is a range of layers; this gives the notes the same treatment.)
  probe    At the digits of each key, how well can a linear read-out recover (a) the digit and
           (b) which box the key belongs to, from A's notes at each layer?

  uv run layers.py --out results/layers.json
"""
import argparse, json, pathlib, re, time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import comm, run
from data import make_set
from score import exact_match

NAME = "HuggingFaceTB/SmolLM2-135M-Instruct"


def relay_windows(a, b, tok, it, k_of_j, js):
    """B's layer-j output at the slots <- A's layer-k_of_j(j) output, for every j in js."""
    h = comm.a_states(a, tok, it["passage"])
    s0, e0 = comm._SPAN[(id(a), it["passage"])]
    dev = comm.device_of(b)
    n = e0 - s0
    pre, post = comm._prompt(tok, "Context:\x00\n" + comm.ask(it["question"])).split("\x00")
    pre_ids = tok(pre, add_special_tokens=False).input_ids
    fill = tok(" .", add_special_tokens=False).input_ids[0]
    all_ids = pre_ids + [fill] * n + tok(post, add_special_tokens=False).input_ids
    ids = torch.tensor([all_ids], device=dev)
    T, start = ids.shape[1], len(pre_ids)
    handles = []
    for j in js:
        vec = h[k_of_j(j)][s0:e0].to(dev)

        def hook(_m, _i, out, vec=vec):
            x = out[0] if isinstance(out, tuple) else out
            if x.shape[1] != T:
                return out
            x = x.clone()
            x[:, start:start + n] = vec
            return (x,) + tuple(out[1:]) if isinstance(out, tuple) else x
        handles.append(b.model.layers[j - 1].register_forward_hook(hook))
    try:
        with torch.no_grad():
            o = b.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=comm.CFG["max_new"],
                           do_sample=False, pad_token_id=tok.eos_token_id)
    finally:
        for hd in handles:
            hd.remove()
    return tok.decode(o[0, T:], skip_special_tokens=True)


def acc(a, b, tok, items, k_of_j, js):
    ok = 0
    for it in items:
        ok += exact_match(relay_windows(a, b, tok, it, k_of_j, js), it["answer"])
        for d in (comm._CACHE, comm._SPAN, comm._KV, comm._SURP):
            d.clear()
    return ok / len(items)


def probe(a, tok, n_pass=600):
    """Per layer: accuracy of a ridge read-out for the digit and for the box colour, at key-digit positions."""
    X, yd, yc, grp = {}, [], [], []
    from data import COLORS
    for pi, it in enumerate(make_set(4242, n_pass)):
        h = comm.a_states(a, tok, it["passage"])
        full = comm._prompt(tok, f"Remember this: {it['passage']}")
        enc = tok(full, return_offsets_mapping=True)
        base = full.index(it["passage"])
        for m in re.finditer(r"key to the (\w+) box is (\d{4})", it["passage"]):
            for ci, ch in enumerate(m.group(2)):
                lo = base + m.start(2) + ci
                idx = [t for t, (s, e) in enumerate(enc["offset_mapping"]) if s <= lo < e]
                if not idx:
                    continue
                for L in range(h.shape[0]):
                    X.setdefault(L, []).append(h[L][idx[0]].numpy())
                yd.append(int(ch)); yc.append(COLORS.index(m.group(1))); grp.append(pi)
        for d in (comm._CACHE, comm._SPAN, comm._KV, comm._SURP):
            d.clear()
    grp = np.array(grp); tr = grp % 10 < 7
    out = {"digit": [], "box": []}
    for L in sorted(X):
        F = np.stack(X[L]); F = (F - F[tr].mean(0)) / (F[tr].std(0) + 1e-6)
        for name, y in (("digit", np.array(yd)), ("box", np.array(yc))):
            Y = np.eye(10)[y]
            W = np.linalg.solve(F[tr].T @ F[tr] + 50.0 * np.eye(F.shape[1]), F[tr].T @ Y[tr])
            out[name].append(float(((F[~tr] @ W).argmax(1) == y[~tr]).mean()))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="results/layers.json")
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--seed", type=int, default=2101)
    args = p.parse_args()
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(NAME)
    load = lambda: AutoModelForCausalLM.from_pretrained(NAME, torch_dtype=torch.float32).to(dev).eval()
    a, b = load(), load()
    items = make_set(args.seed, args.n)
    res, t0 = {"n": args.n, "seed": args.seed}, time.time()
    res["probe"] = probe(a, tok); print("probe digit", [round(x, 2) for x in res["probe"]["digit"]], flush=True)
    print("probe box  ", [round(x, 2) for x in res["probe"]["box"]], flush=True)
    res["grid"] = {}
    for k in (5, 10, 15, 20, 25):
        for j in (5, 10, 15, 20, 25):
            res["grid"][f"k{k}_j{j}"] = acc(a, b, tok, items, lambda _j, k=k: k, [j])
            print(f"A layer {k} -> B layer {j}: {res['grid'][f'k{k}_j{j}']:.3f}  ({time.time()-t0:.0f}s)", flush=True)
    res["windows"] = {}
    for lo, hi in [(5, 29), (10, 29), (15, 29), (20, 29), (25, 29), (5, 14), (15, 24), (15, 19), (5, 9), (1, 29)]:
        res["windows"][f"{lo}-{hi}"] = acc(a, b, tok, items, lambda j: j, list(range(lo, hi + 1)))
        print(f"every layer {lo}..{hi}, same-layer notes: {res['windows'][f'{lo}-{hi}']:.3f}  ({time.time()-t0:.0f}s)", flush=True)
        json.dump(res, open(args.out, "w"), indent=1)
    json.dump(res, open(args.out, "w"), indent=1)
