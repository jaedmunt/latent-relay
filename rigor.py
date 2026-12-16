# /// script
# requires-python = ">=3.10"
# dependencies = ["torch", "transformers"]
# ///
"""Larger, controlled rerun of the relay with confidence intervals.

Same task as run.py, but: several fresh question-set seeds, n per seed, and extra controls.
Every condition is scored on the same items, so differences are paired.

  floor           B sees only the question.
  oracle          B is handed the passage.
  text_copy       A (the small model) writes a one-line copy of the facts; B reads it.
  text_verbatim   the passage itself, word for word, as A's message (an exact copy).
  text_keys       only the key sentences, word for word (shorter exact copy).
  latent          A's layer-5 notes replace B's layer-5 notes in 59-ish placeholder slots (the README method).
  latent_wrong    the same, but the notes come from a different passage.
  latent_shuffled the right notes, rows in random order.
  latent_gauss    random numbers with each row scaled to the size of the real row.
  latent_blank    the placeholder slots with nothing written into them.
  kv_all          A's keys and values from every layer.
  kv_15_29        A's keys and values from layers 15 to 29 only.
  kv_wrong        all layers' keys and values, from a different passage.

  uv run rigor.py --seeds 2001,2002,2003,2004,2005 --n 400 --out results/main.json
  uv run rigor.py --report results/main.json
"""
import argparse, json, math, pathlib, random, time

import comm
from data import make_set
from score import exact_match

ALL = ["floor", "oracle", "text_copy", "text_verbatim", "text_keys", "latent", "latent_wrong",
       "latent_shuffled", "latent_gauss", "latent_blank", "kv_all", "kv_15_29", "kv_wrong"]


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return p, (c - h) / d, (c + h) / d


def report(path):
    r = json.load(open(path))
    conds = list(r["correct"])
    n = len(r["correct"][conds[0]])
    print(f"{path}: n={n} questions ({len(r['seeds'])} seeds x {r['n']}), B={r['b_model']}")
    for c in conds:
        v = r["correct"][c]
        p, lo, hi = wilson(sum(v), len(v))
        per = [sum(v[i * r['n']:(i + 1) * r['n']]) / r['n'] for i in range(len(r["seeds"]))]
        toks = r["msg_len"].get(c)
        print(f"{c:>16}: {p*100:5.1f}%  95% CI [{lo*100:4.1f}, {hi*100:4.1f}]  per-seed {[round(x*100,1) for x in per]}"
              + (f"  msg~{sum(toks)/len(toks):.0f} {'rows' if c.startswith(('latent', 'kv')) else 'tokens'}" if toks else ""))
    rng = random.Random(0)
    print("paired differences (percentage points, bootstrap 95% CI over questions):")
    for a, b in [("latent", "text_copy"), ("latent", "text_verbatim"), ("latent", "oracle"), ("latent", "latent_wrong"),
                 ("latent", "latent_blank"), ("kv_all", "latent"), ("kv_15_29", "latent"), ("text_verbatim", "text_copy")]:
        if a in r["correct"] and b in r["correct"]:
            d = [x - y for x, y in zip(r["correct"][a], r["correct"][b])]
            boots = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(2000))
            print(f"  {a} - {b}: {sum(d)/len(d)*100:+5.1f}  [{boots[50]*100:+5.1f}, {boots[1949]*100:+5.1f}]")
    if "controls" in r:
        print("unrelated one-word questions (102 per pass):")
        for k, v in r["controls"].items():
            p, lo, hi = wilson(sum(v), len(v))
            print(f"  {k:>16}: {p*100:5.1f}%  [{lo*100:4.1f}, {hi*100:4.1f}]  n={len(v)}")


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import run, controls_big

    p = argparse.ArgumentParser()
    p.add_argument("--report")
    p.add_argument("--a-model", default="HuggingFaceTB/SmolLM2-135M-Instruct")
    p.add_argument("--b-model", default="HuggingFaceTB/SmolLM2-135M-Instruct")
    p.add_argument("--seeds", default="2001,2002,2003,2004,2005")
    p.add_argument("--n", type=int, default=400)
    p.add_argument("--conds", default=",".join(ALL))
    p.add_argument("--out", default="results/main.json")
    args = p.parse_args()
    if args.report:
        return report(args.report)

    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    load = lambda name: AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32).to(dev).eval()
    ta, tb = AutoTokenizer.from_pretrained(args.a_model), AutoTokenizer.from_pretrained(args.b_model)
    a, b = load(args.a_model), load(args.b_model)
    if tb.chat_template is None:   # base checkpoints ship without a chat template; use A's
        tb = ta
    conds = args.conds.split(",")
    seeds = [int(s) for s in args.seeds.split(",")]
    mx = comm.CFG["max_new"]
    cfg = dict(comm.CFG)
    blank = dict(cfg, mode="add", scale=0.0)
    kv_all = dict(cfg, mode="kv")
    kv_late = dict(cfg, mode="kv", kv_layers=list(range(15, 30)))
    res = {c: [] for c in conds}
    mlen = {c: [] for c in conds}
    ctrl = {"clean": [], "blank": [], "latent": []}
    C = controls_big.build()
    rng = random.Random(7)
    torch.manual_seed(0)
    t0 = time.time()

    def sendB(user_text):  # B always formats prompts with its own tokenizer
        return run.chat(b, tb, user_text, mx)

    for si, seed in enumerate(seeds):
        items = make_set(seed, args.n)
        for i, it in enumerate(items):
            other = items[(i + 1) % len(items)]["passage"]
            q, gold = it["question"], it["answer"]
            hit = lambda pred: exact_match(pred, gold)
            put = lambda c, pred, ln=None: (res[c].append(bool(hit(pred))), ln is not None and mlen[c].append(ln))
            if "floor" in conds:
                put("floor", run.chat(b, tb, comm.ask(q), mx))
            if "oracle" in conds:
                put("oracle", run.chat(b, tb, f"Passage: {it['passage']}\n{comm.ask(q)}", mx))
            if "text_copy" in conds:
                m = run.chat(a, ta, f"Passage: {it['passage']}\nCopy the facts from the passage in one short line.", 60)
                put("text_copy", run.chat(b, tb, f"Message from A: {m.strip()}\n{comm.ask(q)}", mx), len(ta(m).input_ids))
            if "text_verbatim" in conds:
                put("text_verbatim", run.chat(b, tb, f"Message from A: {it['passage']}\n{comm.ask(q)}", mx), len(ta(it["passage"]).input_ids))
            if "text_keys" in conds:
                keys = " ".join(s + "." for s in it["passage"].split(".") if "key to" in s).replace("..", ".").strip()
                put("text_keys", run.chat(b, tb, f"Message from A: {keys}\n{comm.ask(q)}", mx), len(ta(keys).input_ids))
            gen = lambda msg, c=cfg: comm.generate_with_message(b, tb, comm.ask(q), msg, c)
            if any(c.startswith("latent") for c in conds):
                m = comm.make_message(a, ta, it["passage"], cfg)
                if "latent" in conds: put("latent", gen(m), m.shape[0])
                if "latent_shuffled" in conds:
                    put("latent_shuffled", gen(m[torch.tensor(rng.sample(range(m.shape[0]), m.shape[0]))]), m.shape[0])
                if "latent_gauss" in conds:
                    g = torch.randn_like(m)
                    put("latent_gauss", gen(g / g.norm(dim=-1, keepdim=True) * m.norm(dim=-1, keepdim=True)), m.shape[0])
                if "latent_blank" in conds: put("latent_blank", gen(m, blank), m.shape[0])
                if "latent_wrong" in conds:
                    w = comm.make_message(a, ta, other, cfg)
                    put("latent_wrong", gen(w), w.shape[0])
            if any(c.startswith("kv") for c in conds):
                if "kv_all" in conds:
                    m = comm.make_message(a, ta, it["passage"], kv_all)
                    put("kv_all", gen(m, kv_all), m.shape[0])
                if "kv_15_29" in conds:
                    m = comm.make_message(a, ta, it["passage"], kv_late)
                    put("kv_15_29", gen(m, kv_late), m.shape[0])
                if "kv_wrong" in conds:
                    m = comm.make_message(a, ta, other, kv_all)
                    put("kv_wrong", gen(m, kv_all), m.shape[0])
            for d in (comm._CACHE, comm._SPAN, comm._KV, comm._SURP):  # keep memory flat
                d.clear()
            if i % 50 == 49:
                print(f"seed {seed} item {i+1}/{args.n}  {time.time()-t0:.0f}s  " +
                      "  ".join(f"{c}={sum(res[c])/len(res[c]):.3f}" for c in conds), flush=True)
        # unrelated questions, 102 per seed: clean B, blank slots, real notes injected
        for k, (cq, cg) in enumerate(C):
            ctrl["clean"].append(bool(exact_match(run.chat(b, tb, comm.ask(cq, "word"), mx), cg)))
            m = comm.make_message(a, ta, items[k % len(items)]["passage"], cfg)
            ctrl["latent"].append(bool(exact_match(comm.generate_with_message(b, tb, comm.ask(cq, "word"), m, cfg), cg)))
            ctrl["blank"].append(bool(exact_match(comm.generate_with_message(b, tb, comm.ask(cq, "word"), m, blank), cg)))
            for d in (comm._CACHE, comm._SPAN, comm._KV, comm._SURP):
                d.clear()
        out = pathlib.Path(args.out); out.parent.mkdir(exist_ok=True)
        json.dump({"a_model": args.a_model, "b_model": args.b_model, "seeds": seeds[:si + 1], "n": args.n, "cfg": cfg,
                   "correct": res, "msg_len": mlen, "controls": ctrl}, open(out, "w"))
    print("done", time.time() - t0)
    report(args.out)


if __name__ == "__main__":
    main()
