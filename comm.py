"""The channel from A to B. Everything about *how* state moves lives here.

M1 (activation injection, training-free): take A's layer-`k` hidden state at the
last `n_tok` passage positions, pool it, and add it into B's layer-`j` residual
stream at the last `n_tok` prompt positions during B's prefill.

`scale` is relative: the message is unit-normalised per position and multiplied
by `scale * ||B's own residual at that position||`, so one number works across
layers whose residual norms differ by orders of magnitude.

Interface used by run.py: relay(a, b, tok, passage, question) -> answer string.
"""
import torch

CFG = dict(
    k=5,             # A layer whose output is read (0 = embeddings)
    j=5,             # B layer whose output is modified (1-based block index)
    mode="replace",  # "add" | "replace"
    scale=None,      # None = raw vectors; else relative to B's residual norm
    pool="last",     # "last" | "mean" (how A's n_tok positions collapse)
    n_tok="all",     # message length in positions ("all" = whole span)
    max_new=24,
    src="passage",  # "prompt_tail" | "passage" (take A positions from the passage span)
    place="slots",      # "last" (last prompt positions) | "slots" (placeholder tokens before the question)
)

SYSTEM = "Reply with only the answer, no explanation."


def ask(question: str, kind: str = "number") -> str:
    """The one prompt shape every condition shares, so conditions stay comparable."""
    return f"Question: {question}\nAnswer with just the {kind}."


def _prompt(tok, text: str) -> str:
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def device_of(m):
    return next(m.parameters()).device


_CACHE: dict = {}
_SPAN: dict = {}


def a_states(a, tok, passage: str) -> torch.Tensor:
    """All hidden states of A reading the passage: (layers+1, T, d). Cached per item."""
    key = (id(a), passage)
    if key not in _CACHE:
        full = _prompt(tok, f"Remember this: {passage}")
        head = full.split(passage)[0]
        _SPAN[key] = (len(tok(head).input_ids), len(tok(head + passage).input_ids))
        ids = tok(full, return_tensors="pt").to(device_of(a))
        with torch.no_grad():
            hs = a(**ids, output_hidden_states=True).hidden_states
        _CACHE[key] = torch.stack([h[0] for h in hs]).float().cpu()
    return _CACHE[key]


def make_message(a, tok, passage: str, cfg=CFG) -> torch.Tensor:
    """(n_msg, d) message built from A's state. Zero tokens generated."""
    h = a_states(a, tok, passage)[cfg["k"]]          # (T, d)
    if cfg["src"] == "passage":
        s0, e0 = _SPAN[(id(a), passage)]
        h = h[s0:e0]
    n = cfg["n_tok"]
    tail = h if n == "all" else h[-n:]
    if cfg["pool"] == "mean":
        tail = tail.mean(0, keepdim=True)
    return tail


def relay(a, b, tok, passage: str, question: str, cfg=CFG) -> str:
    msg = make_message(a, tok, passage, cfg)
    return generate_with_message(b, tok, ask(question), msg, cfg)


def generate_with_message(b, tok, user_text: str, msg, cfg=CFG) -> str:
    dev = device_of(b)
    n = msg.shape[0]
    if cfg["place"] == "slots":
        pre, post = _prompt(tok, "Context:\x00\n" + user_text).split("\x00")
        pre_ids = tok(pre, add_special_tokens=False).input_ids
        fill = tok(" .", add_special_tokens=False).input_ids[0]
        all_ids = pre_ids + [fill] * n + tok(post, add_special_tokens=False).input_ids
        ids = {"input_ids": torch.tensor([all_ids], device=dev)}
        ids["attention_mask"] = torch.ones_like(ids["input_ids"])
        start = len(pre_ids)
    else:
        ids = tok(_prompt(tok, user_text), return_tensors="pt").to(dev)
        start = ids["input_ids"].shape[1] - n
    T = ids["input_ids"].shape[1]
    msg = msg.to(dev, dtype=next(b.parameters()).dtype)
    unit = msg / msg.norm(dim=-1, keepdim=True).clamp_min(1e-6)

    def hook(_mod, _inp, out):
        h = out[0] if isinstance(out, tuple) else out
        if h.shape[1] != T:                          # decode steps: only prefill is touched
            return out
        pos = slice(start, start + n)
        local = h[:, pos].norm(dim=-1, keepdim=True)
        vec = msg if cfg["scale"] is None else unit * cfg["scale"] * local
        h = h.clone()
        h[:, pos] = vec if cfg["mode"] == "replace" else h[:, pos] + vec
        return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h

    handle = b.model.layers[cfg["j"] - 1].register_forward_hook(hook)
    try:
        with torch.no_grad():
            out = b.generate(**ids, max_new_tokens=cfg["max_new"], do_sample=False,
                             pad_token_id=tok.eos_token_id)
    finally:
        handle.remove()
    return tok.decode(out[0, T:], skip_special_tokens=True)
