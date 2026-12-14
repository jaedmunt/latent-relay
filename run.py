# /// script
# requires-python = ">=3.10"
# dependencies = ["torch", "transformers"]
# ///
"""Baseline runner: one eval set, four conditions.

  floor   B sees only the question.
  text    A writes a short summary in tokens; B reads it plus the question.
  oracle  B is handed the whole passage (upper bound on what B can read).
  latent  A's hidden state is injected into B (comm.py); A emits no text.

Also reports a control score: B on unrelated questions, clean vs. with a
latent message injected (a channel that wrecks B everywhere is not a channel).

  uv run run.py --n 200 --seed 1234 --repeat 3
"""
import argparse, json, statistics, time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import comm
from data import CONTROLS, make_set
from score import exact_match


def load(name, dev):
    tok = AutoTokenizer.from_pretrained(name)
    mk = lambda: AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32).to(dev).eval()
    return mk(), mk(), tok   # A and B: two separate instances, same weights


def chat(m, tok, text, max_new):
    ids = tok(comm._prompt(tok, text), return_tensors="pt").to(comm.device_of(m))
    with torch.no_grad():
        out = m.generate(**ids, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.eos_token_id)
    return tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)


def run_once(a, b, tok, items, conds, controls):
    res, t0 = {}, time.time()
    mx = comm.CFG["max_new"]
    acc = lambda preds: sum(exact_match(p, it["answer"]) for p, it in zip(preds, items)) / len(items)
    if "floor" in conds:
        res["floor"] = acc([chat(b, tok, comm.ask(it["question"]), mx) for it in items])
    if "oracle" in conds:
        res["oracle"] = acc([chat(b, tok, f"Passage: {it['passage']}\n{comm.ask(it['question'])}", mx) for it in items])
    if "text" in conds:
        msgs = [chat(a, tok, f"Passage: {it['passage']}\nCopy the facts from the passage in one short line.", 60) for it in items]
        res["text"] = acc([chat(b, tok, f"Message from A: {m.strip()}\n{comm.ask(it['question'])}", mx) for m, it in zip(msgs, items)])
    if "latent" in conds:
        res["latent"] = acc([comm.relay(a, b, tok, it["passage"], it["question"]) for it in items])
    if controls:
        clean = [exact_match(chat(b, tok, comm.ask(q, "word"), mx), g) for q, g in CONTROLS]
        inj = [exact_match(comm.generate_with_message(b, tok, comm.ask(q, "word"), comm.make_message(a, tok, items[i % len(items)]["passage"])), g)
               for i, (q, g) in enumerate(CONTROLS)]
        res["control_clean"], res["control_injected"] = sum(clean) / len(clean), sum(inj) / len(inj)
    res["seconds"] = round(time.time() - t0, 1)
    return res


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M-Instruct")
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--conds", default="floor,text,oracle,latent")
    p.add_argument("--no-controls", action="store_true")
    p.add_argument("--json", help="write results here")
    args = p.parse_args()

    a, b, tok = load(args.model, args.device)
    items = make_set(args.seed, args.n)
    runs = [run_once(a, b, tok, items, args.conds.split(","), not args.no_controls) for _ in range(args.repeat)]
    keys = [k for k in runs[0] if k != "seconds"]
    print(f"model={args.model} device={args.device} n={args.n} seed={args.seed} cfg={comm.CFG}")
    for k in keys:
        v = [r[k] for r in runs]
        print(f"{k:>17}: {statistics.mean(v):.3f}  runs={['%.3f' % x for x in v]}")
    print(f"{'seconds/run':>17}: {[r['seconds'] for r in runs]}")
    if args.json:
        json.dump({"args": vars(args), "cfg": comm.CFG, "runs": runs}, open(args.json, "w"), indent=1)
