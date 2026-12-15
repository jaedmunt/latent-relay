<div align="center">

<img src="assets/og-image.png" width="760" alt="latent-relay" />

### Can two language models pass facts without writing them down?

<sub>Jaedon Munton &nbsp;·&nbsp; Working notes, December 2026</sub>

<p align="center">
  <a href="https://fluxsearch.io"><img src="assets/flux-banner.png" width="560" alt="Flux. Grounded web data for autoresearch agents. Search, Lineage and Fetch behind one API key." /></a>
</p>

<sub>The literature review used [Flux Search](https://fluxsearch.io), and the experiments ran in an autoresearch loop.</sub>

</div>

We mostly understand agents through written output, because text is something we can read. Before an agent's answer became legible text, it was something else: a state inside the model. That state has to be interpretable to the agent itself, because some amount of it was converted into the final output. The information is in there, and the words are a translation of it.

The desire to explore this mostly comes from my own head. Sometimes my thoughts feel easier to manage and bounce around until they have to be converted to language. They are much freer until they have to become words that I write down or that another person has to interpret and understand. So I wanted to explore what happens when two agents skip that step, and whether it could actually be beneficial for communication and for performance in thinking machines.

I have also tried practical ways to make working with agents that generate tonnes of text more intuitive. One of them is summaries in the form of cowsays, which go under my messages when I ask for PR approvals and merges. It is a small thing, but a cowsay says very little, very clearly, the same way a mind map can convey information in a kind of latent space. Unlike raw text, even when the written content is largely the same, it gives a different representation. Here are a few, in order, for a thread addressing a caching issue on Kimi K3.1 Pro.

<p align="center">
  <img src="assets/cowsay/cowsay-strip.png" width="100%" alt="Four TL;DR summaries written as cowsays, in order: Image problem; Dibs, mine; Same pic, same hash; Ship it." />
</p>

This is a small toy experiment to find out a bit more. Two copies of a small language model play a relay game. A reads a passage that contains four-digit keys. B sees only a question about one of them. A may not write anything, so it hands B the internal notes it made while reading. B gets 59% of 200 questions right, against 0% with no message, 45% when A writes a summary, and 60% when B is simply given the passage. The message is larger than the text it replaces and works only in a narrow range of settings. Handing over A's attention memory instead scores about the same with a message twenty times larger, and every way I tried to shorten the message without telling it where the key is scored close to zero.

## 1. Introduction

One agent posting in a Slack channel once is OK. You can read it because it's in human format, which is to be expected. Ten messages from agents will give you a slight headache. Agents posting all day long is something else. Nobody reads all of it and between the rules and the guards, most of the work is getting done automatically. Many teams are thinking more about how you design agent systems, the modes of working with agents, and guards than about writing boilerplate.

The quality of agent work is getting better, and permissions are tending toward agents being more permissive as they are entrusted to do more work (think `dangerously-skip-permissions`). If that continues, most of the text between agents is for the agents (P.S. check out [Agent Relay](https://agentrelay.com)). But it's also not free. Every message has to be decoded one token at a time into words, and then read back in on the other side. Maybe each of those translations loses something. I ran into this when I was trying to make agent-to-agent communication more productive. This repo is a way to play with an idea: hand off the sender's internal state, skip the translation, and see what's left.

## 2. Background

A few groups have explored similar ideas. Ramesh and Li [[1]](https://arxiv.org/abs/2501.14082) inject one model's activations into another model's forward pass. This is the closest relative of the method in this repo. Zou et al. [[2]](https://arxiv.org/abs/2511.20639) allow multiple agents to collaborate via "latent thoughts" and a shared "latent memory." Peng et al. [[4]](https://arxiv.org/abs/2608.13317) and Wang et al. [[5]](https://arxiv.org/abs/2610.32871) explore ways to align the "hidden states" of two models and expose them to a receiving model. Fu et al. [[8]](https://arxiv.org/abs/2510.03215), Liu et al. [[9]](https://arxiv.org/abs/2411.02820), and Ye et al. [[10]](https://arxiv.org/abs/2510.12872) allow models to share their KV caches ("key-value caches," the attention memory a model builds as it reads text). Hao et al. [[7]](https://arxiv.org/abs/2412.06769) feed a model's final hidden state back in as its next input, letting it continue "reasoning" without emitting any text. Wenzel [[3]](https://arxiv.org/abs/2607.14103) studies how much information agents lose when communicating via text.

All of these papers argue that text imposes a discrete bottleneck on a model's internal representations. This bottleneck loses information and adds latency from token-by-token generation. Tao et al. [[6]](https://arxiv.org/abs/2612.03355) point out that many of the improvements in these papers are difficult to interpret, as their evaluations lack consistent baselines and accounting for the cost of latent communication. This repo therefore reports a floor, a text condition and an oracle on the same set of questions.

## 3. Experiment

A few terms: A language model reads text in units called tokens, which are pieces of words. For each token that it reads, the model keeps an internal note about it: a list of numbers called the hidden state. In this model, each hidden state is a list of 576 numbers. A model is made of a stack of layers (in this model, there are 30). Each layer updates the hidden states for each token. The earlier layers are mainly focused on encoding the word itself and its immediate neighbours. The final layers are close to deciding which word the model will output next.

The test is a hidden-fact relay. Model A reads a short passage:

> The key to the red box is 4172. The blue box holds a map. The key to the blue box is 9117. ...

In this setup, Model B sees only the question (eg. "What is the key to the blue box?"). Model A can send one message to B. B has to respond with the four digit key. Both models are a small model ([SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct), 135 million parameters, 30 layers, an 8,192-token context window) loaded twice. The four conditions I'll be comparing on the same set of questions are in Table 1.

<p align="center">
  <img src="assets/table1.svg" width="760" alt="Table 1. Floor: the question only. Text: a short summary that A wrote in words. Oracle: the whole passage, the most B can do by reading. Latent: A's internal notes, with no words from A." />
</p>

*Table 1. The four conditions.*

<p align="center">
  <img src="assets/relay.svg" width="760" alt="Text relay: A writes about 60 tokens for B. Latent relay: A sends 59 hidden-state vectors of 576 numbers from layer 5, no tokens." />
</p>

*Figure 1. Two ways to pass a fact from A to B. In the top row A writes the fact down as words and B reads them. In the bottom row A writes nothing. It hands B the notes it made while reading, which is 59 rows of 576 numbers (one row per token in the passage), and B uses them in place of words.*

## 4. Method

B's prompt gets 59 blank placeholder slots in front of the question. When B processes those slots, I overwrite what B would have put in each one, at B's layer 5, with the matching row from A's layer 5. B then answers as if it had read the passage. The technical term for what gets overwritten is the residual stream, the running notes B keeps as it goes. Nothing is trained. The two models are identical copies, which is why one model's notes make sense to the other.

The first version sent one row, A's note for its last token, and added it to B. That scored zero in every setting I tried. A single note cannot carry a four-digit key plus the other boxes' keys. Sending the whole passage's worth of notes, one slot per token, is what moved the score. The settings live in `CFG` in `comm.py`: which layer to read from A, which layer to write into in B, whether to add or replace, and how many positions to send.

## 5. Results

Each run asks the model 200 questions, generated from a fixed random seed (1234) so the same set can be regenerated. The model is [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct), running on an Apple M5. A question counts as right only if the first number B writes is the key. Decoding is greedy, so repeated runs give identical numbers, and I ran each condition three times to confirm.

<p align="center">
  <img src="assets/results.svg" width="760" alt="Dot plot of accuracy: floor 0.000, text 0.450, oracle 0.595, latent 0.590." />
</p>

*Figure 2. Handing B A's notes works about as well as handing B the passage. The floor is zero because B cannot guess a four-digit number. A written summary gets 45% right. The passage itself gets 60%, which is the most this small model can manage, so it is the ceiling. The latent message gets 59%.*

<p align="center">
  <img src="assets/table2.svg" width="760" alt="Table 2. Accuracy over 200 questions, three runs each. Floor 0.000. Text from A 0.450. Oracle, full passage, 0.595. Latent, one note at layer 15 added, 0.000. Latent, whole passage at layer 5 swapped in, 0.590." />
</p>

*Table 2. Results on the main question set. To reproduce the first latent row, change the settings in `CFG` in `comm.py` back to the old values (layer 15, add, one note).*

<p align="center">
  <img src="assets/sweeps.svg" width="760" alt="Left: accuracy by layer, 0.485 at layer 1 falling to zero at layers 20 and 25. Right: accuracy by message length at layer 5, rising from zero at 1 to 4 positions to 0.475 with all 59." />
</p>

*Figure 3. The result depends on which layer the notes come from, and on sending the whole passage. Left: notes from earlier layers work, notes from layer 20 on carry nothing through. Right: sending only the last 16 rows gets 17% right, the last 8 gets 4%, and 4 or fewer get nothing, because the key is spread across the passage. These runs used a different set of questions (seed 777), so the numbers differ slightly from Figure 2.*

B also performs worse on other questions with the message in. On 20 unrelated one-word questions: 45% correct without message, 25% correct with message. On a different set of questions (seed 9999) the latent message scored 54.5%, but the same check was one question short. This control set is small and needs to be expanded.

### 5.1 Round two: handing over attention memory instead

The KV cache is a kind of attention memory in which each token in each layer of A leaves behind a key ("what a future word may match against me") and a value ("what to extract from me when you do match"). Here, I transfer A's keys and values for B, while leaving B's own notes in place. These runs use a different set of questions (seed 777), on which B with the passage gets 49.0% and B with a text summary gets 43.5%. The hidden-state transfer of Section 4 gets 47.5% on it.

Transferring all of A's keys and values gets 51%, about as well as the notes and the passage itself, but with a message 20 times larger (684,000 numbers, versus 34,000). The information is in the values: values alone get 35% and keys alone get nothing. Layers 0 to 14 alone get nothing, layers 15 to 29 alone get 40.5%, and no block of five layers in a row gets more than 5%.

<p align="center">
  <img src="assets/size.svg" width="760" alt="Scatter of accuracy against message size. The hidden-state notes reach 0.475 with 34,209 numbers. Keys and values reach 0.510 with 684,173 numbers. Digit rows only reach 0.235 with 6,912 numbers." />
</p>

*Figure 4. The notes are the compact way to send the passage, and shortening the message costs accuracy fast. Each dot is one setting. Red dots send A's hidden-state notes, purple dots send its keys and values. The dashed lines mark the text summary and the passage itself. The shortest useful message sends only the 12 digit rows, which gets 23.5% from 6,912 numbers.*

The digit-only condition chooses token positions with the help of knowing that they are digits, so it gives an upper bound on what a choice blind to the task could get. It gets about half as much as the full condition. It is also close to what B could get by choosing one of the three keys at random (a third of the 49% oracle score is about 16%): this suggests that the digit rows by themselves don't say which box each key is from. I haven't tested that directly.

### 5.2 Round three: shrinking the message without telling it where the key is

In round two, the shortest message that worked was 12 rows, which I selected by hand because I knew they were numbers. In round three I tried a number of automated selection rules: take every nth row, take the rows with the highest numbers, average groups of rows in the passage, take the rows where the token produced most "surprise" for transformer model A. I ran each of these with 8, 12 or 24 rows selected, and from layer 5 and layer 15. That's 16 runs. The results ranged from 0 to 3% success.

The "surprise" rule was one I thought might work: a random digit should be hard to predict. A random digit gets a score of about 2.3 on the surprise scale used by model A, because any one of 10 digits is equally likely. The first time a colour or object is mentioned, the score is 6 to 11. The "surprise" rule picked 12 rows, of which only 16% were digits. The "every nth row" rule failed because the key was 4 particular rows out of 59, and regular spacing would mostly miss these.

To get a short message you need to know which rows to choose. Picking them by hand gets to 24%. Blind rules get nowhere near.

## 6. Limitations

- At layer 5 each note still corresponds to its source word (nearest-neighbor recovers it every time). It's like copying the passage into B rather than summarizing it.
- It's larger than the passage it replaces: 59 notes of 576 numbers, ~34,000 numbers vs. ~60 tokens.
- The empty slots themselves (no message) reduce accuracy on unrelated questions from 45% to 33%. Some of what I reported in Section 5 is due to the slots.
- I haven't measured timing, so no latency results.
- Single small model, single synthetic task, single family of question sets.

## 7. Hypotheses and what comes next

1. Can a second copy of the same model use the sender's hidden state without any training? Yes, in a limited way (whole passage, early layers), according to round one.
2. Does it reduce friction (i.e. latency and information loss)? We cannot conclude this.
3. Can the message be small? Not yet. Selecting digits by hand gives about half the score of the full message, but all rules that don't know about digits give nothing.

On the other hand, there is a cost on the receiving side: a latent message is unreadable. If agents are trusted to work with fewer permission checks, a latent channel needs something else to flag on. This repo doesn't deal with that, but it's the first thing I'd worry about.

Next steps (planned): train a small module to learn which rows to keep; build a channel out of A's next-word probabilities; train a small adapter between two different models.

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

Found with literature search via the [Flux Search API](https://fluxsearch.io/docs).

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
