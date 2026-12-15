<div align="center">

# latent-relay

### Can two language models pass a fact without writing it down?

<sub>Jaedon Munton &nbsp;·&nbsp; Working notes, December 2026</sub>

<p align="center">
  <a href="https://fluxsearch.io"><img src="assets/flux-banner.png" width="560" alt="Flux. Give your agent the web, with citations. Search, Lineage and Fetch behind one API key." /></a>
</p>

</div>

We mostly understand agents through written output, because text is something we can read. Before an agent's answer became legible text, it was something else: a state inside the model. That state has to be interpretable to the agent itself, because some amount of it was converted into the final output. The information is in there, and the words are a translation of it.

This comes partly from my own head. Sometimes my thoughts feel easier to manage and bounce around until they have to be converted to language. They are much freer until they have to become words that I write down or that another person has to interpret and understand. So I wanted to explore what happens when two agents skip that step, and whether it could actually be beneficial for communication and for performance in thinking machines as well.

This is a small experiment to find out. Two copies of a small language model play a relay game. A reads a passage that contains four-digit keys. B sees only a question about one of them. A may not write anything, so it hands B the internal notes it made while reading. B gets 59% of 200 questions right, against 0% with no message, 45% when A writes a summary, and 60% when B is simply given the passage. The message is larger than the text it replaces and works only in a narrow range of settings. Handing over A's attention memory instead scores about the same with a message twenty times larger, and every way I tried to shorten the message without telling it where the key is scored close to zero.

<sub>The experiments were run as an autoresearch loop, and the literature search used Flux Search.</sub>

## 1. Introduction

One agent posting once in a Slack channel is fine. The message is human readable, and that is the point. Ten messages from agents hurt your head a little. Agents posting all day long is another matter. Nobody reads all of it, and with enough rules and guards a lot of the work gets done automatically anyway.

If agent work is allowed unless it is flagged, then the text between agents is mostly there for the agents. It also costs something. Every message is decoded into tokens one at a time, then read back in by the receiver, and each of those translations drops whatever did not fit in the words. I noticed this friction while designing agent-to-agent communication and trying to make it more productive. This repo is a way to play with the idea: hand over the sender's internal state, skip the translation, and see what survives.

## 2. Background

Several groups have tried versions of this. Ramesh and Li [[1]](https://arxiv.org/abs/2501.14082) inject one model's activations into another's forward pass, which is the closest relative of the method here. Zou et al. [[2]](https://arxiv.org/abs/2511.20639) have agents collaborate through latent thoughts and a shared latent memory. Peng et al. [[4]](https://arxiv.org/abs/2608.13317) and Wang et al. [[5]](https://arxiv.org/abs/2610.32871) work on aligning hidden states and exposing them to a receiving model. Fu et al. [[8]](https://arxiv.org/abs/2510.03215), Liu et al. [[9]](https://arxiv.org/abs/2411.02820) and Ye et al. [[10]](https://arxiv.org/abs/2510.12872) share KV caches, the attention memory a model builds while it reads. Hao et al. [[7]](https://arxiv.org/abs/2412.06769) feed a model's last hidden state back in as its next input, so it reasons without writing words. Wenzel [[3]](https://arxiv.org/abs/2607.14103) measures how much agents lose when they talk in text.

Their shared argument is that text forces internal representations through a discrete bottleneck, which loses information and adds token-by-token generation latency. Tao et al. [[6]](https://arxiv.org/abs/2612.03355) note that reported gains are hard to interpret because the evaluations lack consistent baselines and cost accounting. That is why this repo reports a floor, a text condition and an oracle on the same set of questions.

## 3. Experiment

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

<p align="center">
  <img src="assets/relay.svg" width="760" alt="Text relay: A writes about 60 tokens for B. Latent relay: A sends 59 hidden-state vectors of 576 numbers from layer 5, no tokens." />
</p>

*Figure 1. Two ways to pass a fact from A to B. In the top row A writes the fact down as words and B reads them. In the bottom row A writes nothing. It hands B the notes it made while reading, which is 59 rows of 576 numbers (one row per token in the passage), and B uses them in place of words.*

## 4. Method

B's prompt gets 59 blank placeholder slots in front of the question. When B processes those slots, I overwrite what B would have put in each one, at B's layer 5, with the matching row from A's layer 5. B then answers as if it had read the passage. The technical term for what gets overwritten is the residual stream, the running notes B keeps as it goes. Nothing is trained. The two models are identical copies, which is why one model's notes make sense to the other.

The first version sent one row, A's note for its last token, and added it to B. That scored zero in every setting I tried. A single note cannot carry a four-digit key plus the other boxes' keys. Sending the whole passage's worth of notes, one slot per token, is what moved the score. The settings live in `CFG` in `comm.py`: which layer to read from A, which layer to write into in B, whether to add or replace, and how many positions to send.

## 5. Results

SmolLM2-135M-Instruct on an Apple M5. Each run asks 200 questions (seed 1234). A question counts as right only if the first number B writes is the key. Decoding is greedy, so repeated runs give identical numbers. I ran each condition three times to confirm.

<p align="center">
  <img src="assets/results.svg" width="760" alt="Bar chart of accuracy: floor 0.000, text 0.450, oracle 0.595, latent 0.590." />
</p>

*Figure 2. Handing B A's notes works about as well as handing B the passage. The floor is zero because B cannot guess a four-digit number. A written summary gets 45% right. The passage itself gets 60%, which is the most this small model can manage, so it is the ceiling. The latent message gets 59%.*

| Condition | Accuracy | Repeat runs |
|---|---|---|
| floor | 0.000 | 0.000, 0.000, 0.000 |
| text from A | 0.450 | 0.450, 0.450, 0.450 |
| oracle (full passage) | 0.595 | 0.595, 0.595, 0.595 |
| latent, one note only: A's note for its last token, added into B at layer 15 | 0.000 | 0.000, 0.000, 0.000 |
| latent, notes for the whole passage, swapped into B at layer 5 (the repo default) | 0.590 | 0.590, 0.590 |

*Table 2. Results on the main question set. To reproduce the first latent row, change the settings in `CFG` in `comm.py` back to the old values (layer 15, add, one note).*

<p align="center">
  <img src="assets/sweeps.svg" width="760" alt="Left: accuracy by layer, 0.485 at layer 1 falling to zero at layers 20 and 25. Right: accuracy by message length at layer 5, rising from zero at 1 to 4 positions to 0.475 with all 59." />
</p>

*Figure 3. The result depends on which layer the notes come from, and on sending the whole passage. Left: notes from earlier layers work, notes from layer 20 on carry nothing through. Right: sending only the last 16 rows gets 17% right, the last 8 gets 4%, and 4 or fewer get nothing, because the key is spread across the passage. These runs used a different set of questions (seed 777), so the numbers differ slightly from Figure 2.*

B also does worse on other questions with a message in. On 20 unrelated one-word questions it gets 45% right normally and 25% right with the message in. On a fresh set of questions (seed 9999) the latent score was 54.5%, but the same check fell one question short. That control set is small and needs to grow.

### 5.1 Round two: handing over attention memory instead

A second way to pass on A's reading is its attention memory, called the KV cache. For every token, each layer stores a key (what a later word can match against) and a value (the content it pulls out when it matches). Here B's slots receive A's keys and values directly and B's own notes stay as they were. These runs use a different question set (seed 777), where B handed the passage gets 49.0% and a text summary gets 43.5%. The hidden-state version from Section 4 gets 47.5% on it.

Handing over all of A's keys and values gets 51%, about the same as the notes and the passage itself, with a message roughly twenty times larger (684,000 numbers against 34,000). The content sits in the values. Values alone get 35% and keys alone get nothing. Layers 0 to 14 alone get nothing, layers 15 to 29 get 40.5%, and no block of five layers gets more than 5%.

<p align="center">
  <img src="assets/size.svg" width="760" alt="Scatter of accuracy against message size. The hidden-state notes reach 0.475 with 34,209 numbers. Keys and values reach 0.510 with 684,173 numbers. Digit rows only reach 0.235 with 6,912 numbers." />
</p>

*Figure 4. The notes are the compact way to send the passage, and shortening the message costs accuracy fast. Each dot is one setting. Blue dots send A's hidden-state notes, orange dots send its keys and values. The dashed lines mark the text summary and the passage itself. The shortest useful message sends only the 12 digit rows, which gets 23.5% from 6,912 numbers.*

The digit-only setting picks positions by knowing they are digits, so it is an upper bound on what a task-blind choice could do. It gets about half the full score. It is close to what B would get by choosing one of the three keys at random (a third of the 49% oracle score is about 16%), which suggests the digit rows alone do not say which box each key belongs to. I have not tested that directly.

### 5.2 Round three: shrinking the message without telling it where the key is

The shortest message that worked in round two used rows I picked by hand, because I knew they were digits. Round three tried rules that do not know that: keep evenly spaced rows, keep the rows with the largest numbers, average the passage into a few chunks, or keep the rows where A was most surprised by the token. I ran each at 8, 12 or 24 rows, at layers 5 and 15, 16 runs in all. Every one scored between 0 and 3%.

Surprise looked like the best bet, since random digits should be the hard-to-predict part of the passage. They are not. A random digit scores about 2.3 on A's surprise measure, because any of ten digits is equally likely, while the first mention of a colour or an object scores 6 to 11. Only 16% of the 12 rows it keeps are digits. The even-spacing rule fails for a simpler reason: the key is four specific rows out of 59, and a regular grid mostly misses them.

A short message needs something that knows which rows matter. Choosing them by hand reaches 24%, and blind rules reach nothing.

## 6. Limitations

- At layer 5 each note still identifies the word it came from (a nearest-neighbour check recovers the token every time), so this is nearer to pasting the passage into B than to a compressed summary.
- The message is bigger than the text it replaces: 59 rows of 576 numbers, about 34,000, against roughly 60 tokens.
- Blank placeholder slots alone, with no message in them, already lower B's accuracy on unrelated questions from 45% to 33%. Part of the drop I reported in Section 5 is the slots, not the message.
- Nothing has been timed, so there is no latency result.
- One small model, one synthetic task, one family of question sets.

## 7. Hypotheses and what comes next

1. Can a second copy of the same model use the sender's hidden state with no training? Round one says yes, in a narrow way: whole passage, early layers.
2. Does it cut friction, meaning less latency and less information lost? Not shown yet.
3. Can the message be made small? Not yet. Hand-picked digit rows reach about half the full score, and every rule that does not know about digits reaches nothing.

There is also a cost on the other side. A latent message is unreadable. If agent work is allowed unless flagged, a latent channel needs something else to flag on. This repo does not address that, and it is the first thing I would worry about.

Planned next: train a small module that learns which rows to keep, a channel built from A's next-word probabilities, and a small learned adapter between two different models.

## References

1. Ramesh, Li. [Communicating Activations Between Language Model Agents](https://arxiv.org/abs/2501.14082). ICML 2025. Injects one model's intermediate activations into another's forward pass.
2. Zou et al. [Latent Collaboration in Multi-Agent Systems](https://arxiv.org/abs/2511.20639). Training-free. Agents collaborate through latent thought generation and a shared latent working memory instead of text.
3. Wenzel. [Latent Communication Between Language Model Agents: Channels, Alignment, and the Limits of Text](https://arxiv.org/abs/2607.14103). Quantifies what agents lose when they talk in text, and studies latent channels and their alignment.
4. Peng et al. [StateBridge: Training-free Hidden-state Alignment for Latent Communication](https://arxiv.org/abs/2608.13317). Training-free alignment so one agent's hidden states can be passed to another.
5. Wang et al. [J-Comm: Jacobian-Guided Latent Communication between LLM Agents](https://arxiv.org/abs/2610.32871). Training-free latent reasoning over token embeddings, plus a hidden-state and Jacobian interface for the receiving model.
6. Tao et al. [LatentCommBench](https://arxiv.org/abs/2612.03355). A benchmark with shared baselines and cost accounting, for testing whether latent communication beats single-model and text setups.
7. Hao et al. [Training Large Language Models to Reason in a Continuous Latent Space](https://arxiv.org/abs/2412.06769) (Coconut). Feeds the last hidden state back as the next input embedding.
8. Fu et al. [Cache-to-Cache: Direct Semantic Communication Between Large Language Models](https://arxiv.org/abs/2510.03215). Projects and fuses one model's KV cache into another's.
9. Liu et al. [DroidSpeak: KV Cache Sharing for Cross-LLM Communication](https://arxiv.org/abs/2411.02820). One model reuses another's prefix KV cache, tested across fine-tuned variants of a base model.
10. Ye et al. [KVCOMM: Online Cross-context KV-cache Communication](https://arxiv.org/abs/2510.12872). Reuses KV caches across agents so overlapping context is not reprocessed.

Found with literature search via the Flux Search API.

## Appendix: reproducing the numbers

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
