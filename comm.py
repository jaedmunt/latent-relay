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
    select="all",       # "all" | "digits" (task-aware upper bound) | "chunk" | "stride" | "topnorm" | "surprisal" (task-blind, n_tok rows)
    kv_layers=None,     # mode "kv": which layers hand over K/V (None = all)
    kv_part="kv",       # mode "kv": "kv" | "k" | "v"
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
_KV: dict = {}
_SURP: dict = {}


def a_states(a, tok, passage: str) -> torch.Tensor:
    """All hidden states of A reading the passage: (layers+1, T, d). Cached per item."""
    key = (id(a), passage)
    if key not in _CACHE:
        full = _prompt(tok, f"Remember this: {passage}")
        head = full.split(passage)[0]
        _SPAN[key] = (len(tok(head).input_ids), len(tok(head + passage).input_ids))
        ids = tok(full, return_tensors="pt").to(device_of(a))
        with torch.no_grad():
            outp = a(**ids, output_hidden_states=True)
        hs = outp.hidden_states
        lp = torch.log_softmax(outp.logits[0].float(), -1)
        tgt = ids["input_ids"][0]
        sur = torch.zeros(len(tgt))
        sur[1:] = -lp[:-1].gather(1, tgt[1:, None])[:, 0].cpu()      # surprise of each token given the ones before it
        _SURP[key] = sur
        _CACHE[key] = torch.stack([h[0] for h in hs]).float().cpu()
    return _CACHE[key]


def _digit_idx(tok, passage: str, a, s0: int, e0: int):
    ids = tok(_prompt(tok, f"Remember this: {passage}")).input_ids[s0:e0]
    return [i for i, t in enumerate(ids) if tok.decode([t]).strip().isdigit()]


def a_kv(a, tok, passage: str):
    """A's attention keys and values (pre-rotary projections) for every layer: (L, T, 2, kvdim). Cached per item."""
    key = (id(a), passage)
    a_states(a, tok, passage)                         # fills _SPAN
    if key not in _KV:
        got, hooks = {}, []
        for i, layer in enumerate(a.model.layers):
            for j, name in enumerate(("k_proj", "v_proj")):
                hooks.append(getattr(layer.self_attn, name).register_forward_hook(
                    lambda _m, _i, out, i=i, j=j: got.__setitem__((i, j), out[0].float().cpu())))
        ids = tok(_prompt(tok, f"Remember this: {passage}"), return_tensors="pt").to(device_of(a))
        try:
            with torch.no_grad():
                a(**ids)
        finally:
            for h in hooks: h.remove()
        L = len(a.model.layers)
        _KV[key] = torch.stack([torch.stack([got[(i, 0)], got[(i, 1)]], 1) for i in range(L)])
    return _KV[key]


def make_message(a, tok, passage: str, cfg=CFG) -> torch.Tensor:
    """(n_msg, d) message built from A's state. Zero tokens generated.
    mode "kv" returns (n_msg, L, 2, kvdim) keys/values instead."""
    if cfg["mode"] == "kv":
        a_states(a, tok, passage)
        s0, e0 = _SPAN[(id(a), passage)]
        m = a_kv(a, tok, passage)[:, s0:e0].permute(1, 0, 2, 3)
        if cfg["select"] == "digits":
            m = m[_digit_idx(tok, passage, a, s0, e0)]
        return m if cfg["n_tok"] == "all" else m[-cfg["n_tok"]:]
    h = a_states(a, tok, passage)[cfg["k"]]          # (T, d)
    if cfg["src"] == "passage":
        s0, e0 = _SPAN[(id(a), passage)]
        h = h[s0:e0]
        if cfg["select"] == "digits":
            h = h[_digit_idx(tok, passage, a, s0, e0)]
    n = cfg["n_tok"]
    sel = cfg["select"]
    if sel in ("chunk", "stride", "topnorm", "surprisal") and n != "all":   # task-blind shortening
        if sel == "surprisal":
            sp = _SURP[(id(a), passage)][s0:e0]
            tail = h[sp.topk(n).indices.sort().values]
        elif sel == "chunk":
            tail = torch.stack([c.mean(0) for c in torch.tensor_split(h, n)])
        elif sel == "stride":
            tail = h[torch.linspace(0, h.shape[0] - 1, n).round().long()]
        else:
            tail = h[h.norm(dim=-1).topk(n).indices.sort().values]
        return tail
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
    if cfg["mode"] == "kv":
        return _generate_kv(b, tok, ids, T, start, n, msg, cfg)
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


def _generate_kv(b, tok, ids, T, start, n, msg, cfg):
    """M2: overwrite B's keys/values at the slot positions with A's, layer by layer. B's hidden states stay its own."""
    layers = range(len(b.model.layers)) if cfg["kv_layers"] is None else cfg["kv_layers"]
    parts = [("k", 0, "k_proj"), ("v", 1, "v_proj")]
    handles = []
    for li in layers:
        for letter, j, name in parts:
            if letter not in cfg["kv_part"]:
                continue
            def hook(_m, _i, out, li=li, j=j):
                if out.shape[1] != T:
                    return out
                out = out.clone()
                out[:, start:start + n] = msg[:, li, j]
                return out
            handles.append(getattr(b.model.layers[li].self_attn, name).register_forward_hook(hook))
    try:
        with torch.no_grad():
            out = b.generate(**ids, max_new_tokens=cfg["max_new"], do_sample=False, pad_token_id=tok.eos_token_id)
    finally:
        for h in handles: h.remove()
    return tok.decode(out[0, T:], skip_special_tokens=True)
