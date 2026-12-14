# latent-relay

<p align="center">
  <a href="https://fluxsearch.io"><img src="assets/flux-banner.png" width="560" alt="Flux. Give your agent the web, with citations. Search, Lineage and Fetch behind one API key." /></a>
</p>

Two copies of a small language model pass a fact to each other through hidden state instead of generated text. It is a toy, built to see what happens when two agents skip the decode step and talk in latent space.

I built it with an autoresearch loop that tried channel settings one at a time, and the literature lookups ran through Flux Search.

## Why I built this

One agent posting once in a Slack channel is fine. The message is human readable, and that is the point. Ten messages from agents hurt your head a little. Agents posting all day long is another matter. Nobody reads all of it, and with enough rules and guards a lot of the work gets done automatically anyway.

If agent work is allowed unless it is flagged, then the text between agents is mostly there for the agents. It also costs something. Every message is decoded into tokens one at a time, then read back in by the receiver, and each of those translations drops whatever did not fit in the words. I noticed this friction while designing agent-to-agent communication and trying to make it more productive. This repo is a way to play with the idea: hand over the sender's internal state, skip the translation, and see what survives.

## What the literature says

Several groups have tried this over the past couple of years, in different ways. Ramesh and Li inject one model's activations into another's forward pass. Zou et al. have agents collaborate through latent thoughts and a shared latent memory. Fu et al., Liu et al. and Ye et al. share KV caches. Hao et al. feed a model's last hidden state back in as its next input, so it reasons without writing words.

Their shared argument is that text forces internal representations through a discrete bottleneck, which loses information and adds token-by-token generation latency. Tao et al. note that reported gains are hard to interpret because the evaluations lack consistent baselines and cost accounting. That is why this repo reports a floor, a text condition and an oracle on the same eval set. Full list at the bottom.

## What this repo tests

1. Can a second copy of the same model use the sender's hidden state with no training? Round one says yes, in a narrow way. See Results.
2. Does it cut friction, meaning less latency and less information lost? Not shown yet. The latent message is bigger than the text it replaces, and I have not timed anything.
3. Can the message be made small? Open. Keeping only the last few positions failed in round one.

There is also a cost on the other side. A latent message is unreadable. If agent work is allowed unless flagged, a latent channel needs something else to flag on. This repo does not address that, and it is the first thing I would worry about.

## The experiment

A few terms first. A language model reads text as tokens, which are word pieces. As it reads, it keeps an internal note for each token: a list of numbers called a hidden state. In this model each note is 576 numbers long. The model is a stack of layers (this one has 30), and each layer refines the notes. Early layers mostly encode the word itself and its neighbours. Late layers are close to deciding what word comes next.

The test is a hidden-fact relay. Model A reads a short passage:

> The key to the red box is 4172. The blue box holds a map. The key to the blue box is 9117. ...

Model B sees only the question ("What is the key to the blue box?"). A may send one message. B has to answer with the four-digit key. Both models are the same small model, SmolLM2-135M-Instruct, loaded twice. Table 1 lists the four conditions I compare on the same set of questions.

| Condition | What B gets |
|---|---|
| floor | the question only |
| text | a short summary A wrote in tokens |
| oracle | the whole passage, so the most B can do by reading |
| latent | nothing from A in tokens. A's hidden states are handed to B instead |

*Table 1. The four conditions.*

I am looking for where the latent row lands between the floor and the oracle, with A generating zero tokens.

<p align="center">
  <img src="assets/relay.svg" width="760" alt="Text relay: A writes about 60 tokens for B. Latent relay: A sends 59 hidden-state vectors of 576 numbers from layer 5, no tokens." />
</p>

*Figure 1. Two ways to pass the passage from A to B.*

In the top row A writes the fact down as words and B reads them. In the bottom row A writes nothing. It hands B the notes it made while reading, which is 59 rows of 576 numbers (one row per token in the passage), and B uses them in place of words.

## How the latent channel works

B's prompt gets 59 blank placeholder slots in front of the question. When B processes those slots, I overwrite what B would have put in each one, at B's layer 5, with the matching row from A's layer 5. B then answers as if it had read the passage. The technical term for what gets overwritten is the residual stream, the running notes B keeps as it goes. Nothing is trained. The two models are identical copies, which is why one model's notes make sense to the other.

The first version sent one row, A's note for its last token, and added it to B. That scored zero in every setting I tried. A single note cannot carry a four-digit key plus the other boxes' keys. Sending the whole passage's worth of notes, one slot per token, is what moved the score. The settings live in `CFG` in `comm.py`: which layer to read from A, which layer to write into in B, whether to add or replace, and how many positions to send.

Planned next: a KV-cache handoff (B continues from A's saved attention memory), a channel built from A's next-word probabilities, and a small learned adapter between two different models.

## Run it

Needs [uv](https://docs.astral.sh/uv/) and an Apple-silicon Mac (it falls back to CPU, slowly). Dependencies are per-run, there is no venv to set up.

```bash
uv run run.py --n 200 --seed 1234 --repeat 3     # all four conditions + control questions, 3 runs
uv run run.py --n 50 --conds floor,latent        # a subset
python3 score.py                                 # scorer self-check
python3 data.py                                  # print sample items
```

| File | Role |
|---|---|
| `data.py` | seeded passage / question / answer generator, plus unrelated control questions |
| `score.py` | exact-match scorer |
| `comm.py` | the channel from A to B (all the mechanism lives here) |
| `run.py` | baseline runner for the four conditions |

Decoding is greedy, so runs are deterministic.

## Results

SmolLM2-135M-Instruct on an Apple M5. Each run asks 200 questions (seed 1234). A question counts as right only if the first number B writes is the key. Decoding is greedy, so repeated runs give identical numbers. I ran each condition three times to confirm.

<p align="center">
  <img src="assets/results.svg" width="760" alt="Bar chart of accuracy: floor 0.000, text 0.450, oracle 0.595, latent 0.590." />
</p>

*Figure 2. Accuracy by condition.*

The floor is zero because B cannot guess a four-digit number. Letting A write a summary gets 45% right. Handing B the whole passage gets 60%, which is the most this small model can manage, so treat that as the ceiling. The latent message gets 59%, close to being handed the passage.

| Condition | Accuracy | Repeat runs |
|---|---|---|
| floor | 0.000 | 0.000, 0.000, 0.000 |
| text from A | 0.450 | 0.450, 0.450, 0.450 |
| oracle (full passage) | 0.595 | 0.595, 0.595, 0.595 |
| latent, one note only: A's note for its last token, added into B at layer 15 | 0.000 | 0.000, 0.000, 0.000 |
| latent, notes for the whole passage, swapped into B at layer 5 (the repo default) | 0.590 | 0.590, 0.590 |

*Table 2. Results. To reproduce the first latent row, change the settings in `CFG` in `comm.py` back to the old values (layer 15, add, one note).*

Two cautions before reading much into the 59%.

- At layer 5 each note still identifies the word it came from (a nearest-neighbour check recovers the token every time), so this is nearer to pasting the passage into B than to a compressed summary.
- The message is also bigger than the text it replaces: 59 rows of 576 numbers, about 34,000, against roughly 60 tokens of text.

The next figure shows what the best setting depends on. These runs used a different set of questions (seed 777) from Figure 2, so the absolute numbers differ a little.

<p align="center">
  <img src="assets/sweeps.svg" width="760" alt="Left: accuracy by layer, 0.485 at layer 1 falling to zero at layers 20 and 25. Right: accuracy by message length at layer 5, rising from zero at 1 to 4 positions to 0.475 with all 59." />
</p>

*Figure 3. Left: accuracy when both models use the same layer. Right: accuracy as the message gets shorter, at layer 5.*

On the left, earlier layers carry the key and later ones do not. By layer 20 nothing gets through. On the right, sending only the last few positions loses the key. Sending the last 16 gets 17%, the last 8 gets 4%, and 4 or fewer get nothing. The key is spread across the passage, so the whole span is needed. That is the main obstacle to a small message.

The channel also disturbs B. On 20 unrelated one-word questions B gets 45% right normally and 25% right with the message in. On a fresh set of questions (seed 9999) the latent score was 54.5%, but the same control check fell one question short. That control set is small and needs to grow.

## Reading list

Found with literature search via the Flux Search API.

Activation and hidden-state communication
- Ramesh, Li. [Communicating Activations Between Language Model Agents](https://arxiv.org/abs/2501.14082). ICML 2025. Injects one model's intermediate activations into another's forward pass. The direct ancestor of M1.
- Zou et al. [Latent Collaboration in Multi-Agent Systems](https://arxiv.org/abs/2511.20639). Training-free. Agents collaborate through latent thought generation and a shared latent working memory instead of text.
- Wenzel. [Latent Communication Between Language Model Agents: Channels, Alignment, and the Limits of Text](https://arxiv.org/abs/2607.14103). Quantifies what agents lose when they talk in text, and studies latent channels and their alignment.
- Peng et al. [StateBridge: Training-free Hidden-state Alignment for Latent Communication](https://arxiv.org/abs/2608.13317). Training-free alignment so one agent's hidden states can be passed to another.
- Wang et al. [J-Comm: Jacobian-Guided Latent Communication between LLM Agents](https://arxiv.org/abs/2610.32871). Training-free latent reasoning over token embeddings, plus a hidden-state and Jacobian interface for the receiving model.
- Tao et al. [LatentCommBench](https://arxiv.org/abs/2612.03355). A benchmark with shared baselines and cost accounting, for testing whether latent communication beats single-model and text setups.

Continuous thought
- Hao et al. [Training Large Language Models to Reason in a Continuous Latent Space](https://arxiv.org/abs/2412.06769) (Coconut). Feeds the last hidden state back as the next input embedding. Background for the soft-token channel.

KV-cache sharing
- Fu et al. [Cache-to-Cache: Direct Semantic Communication Between Large Language Models](https://arxiv.org/abs/2510.03215). Projects and fuses one model's KV cache into another's.
- Liu et al. [DroidSpeak: KV Cache Sharing for Cross-LLM Communication](https://arxiv.org/abs/2411.02820). One model reuses another's prefix KV cache, tested across fine-tuned variants of a base model.
- Ye et al. [KVCOMM: Online Cross-context KV-cache Communication](https://arxiv.org/abs/2510.12872). Reuses KV caches across agents so overlapping context is not reprocessed.

## Status

Round one of M1 is done. Next: a stronger control check, then the KV-cache handoff, then message compression.
