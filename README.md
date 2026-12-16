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

I have also tried practical ways to make working with agents that generate tonnes of text more intuitive. One is a cowsay summary under my PR approval and merge requests. A cowsay says very little, very clearly, and gives a different representation to raw text even when the content is largely the same. Here are four, in order, from a thread about a caching bug.

<p align="center">
  <img src="assets/cowsay/cowsay-strip.png" width="100%" alt="Four TL;DR summaries written as cowsays, in order: Image problem; Dibs, mine; Same pic, same hash; Ship it." />
</p>

This is a small toy experiment to find out a bit more. Two copies of a small language model play a relay game. A reads a passage that contains four-digit keys. B sees only a question about one of them. A may not write anything, so it hands B the internal notes it made while reading. Over 2,000 questions B gets 56.0% right (95% interval 53.9 to 58.2), against 0% with no message, 46.8% when A writes a one-line copy of the facts, and 57.5% when B is simply given the passage. An exact copy of the passage as text scores 61.6%, so the notes do not beat sending the words. What they do show is that the information really travels: notes from a different passage, shuffled notes, random numbers and empty slots all score 0.0%. The message is larger than the text it replaces and works only in a narrow range of settings. Handing over A's attention memory instead scores 59.9% with a message twenty times larger, and every way I tried to shorten the message without telling it where the key is scored close to zero.

An earlier version of this write-up reported 59% against a 45% text baseline, from one set of 200 questions. The rerun below uses 2,000 questions, adds the controls that were missing, and shows that the gap to text came from the weak one-line copy A wrote, not from the notes.

## 1. Introduction

One agent posting in a Slack channel once is OK. You can read it because it's in human format, which is to be expected. Ten messages from agents will give you a slight headache. Agents posting all day long is something else. Nobody reads all of it and between the rules and the guards, most of the work is getting done automatically. Many teams are thinking more about how you design agent systems, the modes of working with agents, and guards than about writing boilerplate.

The quality of agent work is getting better, and permissions are tending toward agents being more permissive as they are entrusted to do more work (think `dangerously-skip-permissions`). If that continues, most of the text between agents is for the agents (P.S. check out [Agent Relay](https://agentrelay.com)). But it's also not free. Every message has to be decoded one token at a time into words, and then read back in on the other side. Maybe each of those translations loses something. I ran into this when I was trying to make agent-to-agent communication more productive. This repo is a way to play with an idea: hand off the sender's internal state, skip the translation, and see what's left.

## 2. Background

A few groups have explored similar ideas. Ramesh and Li [[1]](https://arxiv.org/abs/2501.14082) inject one model's activations into another model's forward pass. This is the closest relative of the method in this repo. Zou et al. [[2]](https://arxiv.org/abs/2511.20639) allow multiple agents to collaborate via "latent thoughts" and a shared "latent memory." Peng et al. [[4]](https://arxiv.org/abs/2608.13317) and Wang et al. [[5]](https://arxiv.org/abs/2610.32871) explore ways to align the "hidden states" of two models and expose them to a receiving model. Fu et al. [[8]](https://arxiv.org/abs/2510.03215), Liu et al. [[9]](https://arxiv.org/abs/2411.02820), and Ye et al. [[10]](https://arxiv.org/abs/2510.12872) allow models to share their KV caches ("key-value caches," the attention memory a model builds as it reads text). Hao et al. [[7]](https://arxiv.org/abs/2412.06769) feed a model's final hidden state back in as its next input, letting it continue "reasoning" without emitting any text. Wenzel [[3]](https://arxiv.org/abs/2607.14103) studies how much information agents lose when communicating via text.

Most of these papers argue that text imposes a discrete bottleneck on a model's internal representations. This bottleneck loses information and adds latency from token-by-token generation. Tao et al. [[6]](https://arxiv.org/abs/2612.03355) point out that many of the improvements in these papers are difficult to interpret, as their evaluations lack consistent baselines and accounting for the cost of latent communication. This repo therefore reports a floor, a text condition and an oracle on the same set of questions.

## 3. Experiment

A few terms: A language model reads text in units called tokens, which are pieces of words. For each token that it reads, the model keeps an internal note about it: a list of numbers called the hidden state. In this model, each hidden state is a list of 576 numbers. A model is made of a stack of layers (in this model, there are 30). Each layer updates the hidden states for each token. The earlier layers are mainly focused on encoding the word itself and its immediate neighbours. The final layers are close to deciding which word the model will output next.

The test is a hidden-fact relay. Model A reads a short passage:

> The key to the red box is 4172. The blue box holds a map. The key to the blue box is 9117. ...

In this setup, Model B sees only the question (eg. "What is the key to the blue box?"). Model A can send one message to B. B has to respond with the four digit key. Both models are a small model ([SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct), 135 million parameters, 30 layers, an 8,192-token context window) loaded twice. The conditions I'll be comparing on the same set of questions are in Table 1.

<p align="center">
  <img src="assets/table1.svg" width="760" alt="Table 1. Floor: the question only. Text, A's own copy: a one-line copy of the facts that A wrote in words. Text, exact copy: the passage itself, word for word. Oracle: the whole passage, the most B can do by reading. Latent: A's internal notes, with no words from A." />
</p>

*Table 1. The conditions. The two text conditions are there because "text" can mean a weak summary or a perfect copy, and the comparison depends on which.*

<p align="center">
  <img src="assets/relay.svg" width="760" alt="Text relay: A writes about 60 tokens for B. Latent relay: A sends about 59 hidden-state vectors of 576 numbers from layer 5, no tokens." />
</p>

*Figure 1. Two ways to pass a fact from A to B. In the top row A writes the fact down as words and B reads them. In the bottom row A writes nothing. It hands B the notes it made while reading, which is about 59 rows of 576 numbers (one row per token in the passage), and B uses them in place of words.*

## 4. Method

B's prompt gets about 59 blank placeholder slots in front of the question (one per token of A's passage: 59.4 on average, never fewer than 59 or more than 60). When B processes those slots, I overwrite what B would have put in each one, at B's layer 5, with the matching row from A's layer 5. B then answers as if it had read the passage. The technical term for what gets overwritten is the residual stream, the running notes B keeps as it goes. Nothing is trained. The first version used two identical copies of one model, which seemed the obvious reason one model's notes would make sense to the other. Section 5.3 tests that.

The first version sent one row, A's note for its last token, and added it to B. That scored zero in every setting I tried. A single note cannot carry a four-digit key plus the other boxes' keys. Sending the whole passage's worth of notes, one slot per token, is what moved the score. The settings live in `CFG` in `comm.py`: which layer to read from A, which layer to write into in B, whether to add or replace, and how many positions to send.

## 5. Results

The main run asks 2,000 questions: five question sets of 400, each generated from its own fixed random seed (2001 to 2005), so the sets can be regenerated. Every condition answers the same questions, so the comparisons between conditions are paired. The model is [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct), running on an Apple M5. A question counts as right only if the first number B writes is the key. Decoding is greedy, which means repeating a run gives identical answers, so repeats say nothing about noise. The variation comes from which questions are asked, and that is what the intervals below measure (95% Wilson intervals on the pooled 2,000 answers; differences use a bootstrap over questions). A single set of 200 questions gives an interval of about plus or minus 7 points, so two sets of 200 can disagree by more than the differences I was trying to explain. The same latent method scored 59% on my first set of 200 and 52.5% to 58.0% on each of the five sets of 400.

<p align="center">
  <img src="assets/results.svg" width="760" alt="Dot plot of accuracy on 2,000 questions with 95% intervals: floor 0.0%, text from A 46.8%, exact text 61.6%, key sentences 80.5%, oracle 57.5%, latent 56.0%, wrong-passage and scrambled notes 0.0%." />
</p>

*Figure 2. Handing B A's notes works about as well as handing B the passage, and below an exact text copy of it. Each dot is the share of 2,000 questions answered correctly, with its 95% interval. The floor is zero because B cannot guess a four-digit number. The oracle gets 57.5%, which is roughly what this small model can manage when it has to find the key in a whole passage. The latent message gets 56.0%. The purple dots are the controls: notes taken from a different passage, notes with their rows shuffled, random numbers of the same size, and empty slots all get nothing, so the message really does carry this passage's facts.*

<p align="center">
  <img src="assets/table2.svg" width="760" alt="Table 2. Accuracy over 2,000 questions with 95% intervals. Floor 0.0%. Text from A's own copy 46.8%. Exact text copy 61.6%. Key sentences only 80.5%. Oracle 57.5%. Latent 56.0%. Notes from another passage 0.0%. Shuffled, random or empty notes 0.0%." />
</p>

*Table 2. Results on the main question sets. The latent row is the first version's method with the settings in `CFG` in `comm.py` unchanged. To reproduce the old one-note row (0.0%), change them back to layer 15, add, one note.*

Three things stand out. First, the notes do carry the facts: all four controls score 0.0% (interval 0.0 to 0.2), so the answers come from this passage's notes and not from the question, the slots or a format B can guess. Second, the notes do not beat text. They land 1.4 points below handing over the passage (interval -2.9 to +0.1), and 5.5 points below an exact copy of it as A's message (interval -7.0 to -3.9). They beat A's own one-line copy by 9.3 points (interval +7.0 to +11.8), but that copy is 34 tokens that drop facts. Third, a message that contains only the key sentences gets 80.5%, because B reads far less to find the key. A text baseline that is fair to text is therefore well above the latent message.

B also performs worse on other questions with the message in. I asked B 102 unrelated one-word questions (the colour of snow, the capital of France). It got 46 right (45.1%) with a normal prompt, 34 (33.3%) with the empty slots in place, and 28.4% on average with notes written into the slots, across the five passages used. The question set is small, so each of these has an interval of about plus or minus 10 points, but the empty slots alone cost about 12 points. Some of what I reported before was this side effect of the slots, not of the notes.

<p align="center">
  <img src="assets/sweeps.svg" width="760" alt="Left: accuracy by layer, 0.485 at layer 1 falling to zero at layers 20 and 25. Right: accuracy by message length at layer 5, rising from zero at 1 to 4 positions to 0.475 with all 59." />
</p>

*Figure 3. The result depends on which layer the notes come from and on sending the whole passage. Left: notes read from and written to the same early layer work, and from layer 20 on nothing gets through (Section 5.4 looks at why). Right: sending only the last 16 rows gets 17% right, the last 8 gets 4%, and 4 or fewer get nothing, because the key is spread across the passage. These two panels come from one question set of 200 (seed 777, about plus or minus 7 points), so the numbers differ from Figure 2.*

### 5.1 Handing over attention memory instead

The KV cache is a kind of attention memory in which each token in each layer of A leaves behind a key ("what a future word may match against me") and a value ("what to extract from me when you do match"). Here, I transfer A's keys and values for B, while leaving B's own notes in place. On the main 2,000 questions, transferring all of them gets 59.9% (interval 57.7 to 62.0), 3.8 points above the hidden-state notes (interval +2.2 to +5.3). The message is about 20 times larger (684,000 numbers, versus 34,000). Keys and values from a different passage get 0.0%, like the other controls. Using only layers 15 to 29 gets 37.4% (interval 35.3 to 39.5).

On one set of 200 questions (seed 777, so about plus or minus 7 points), values alone got 35% and keys alone got nothing, layers 0 to 14 alone got nothing, and no block of five layers in a row got more than 5%. On that set B with the passage got 49.0%, B with A's own copy got 43.5%, and the hidden-state transfer got 47.5%.

<p align="center">
  <img src="assets/size.svg" width="760" alt="Scatter of accuracy against message size. The hidden-state notes reach 0.475 with 34,209 numbers. Keys and values reach 0.510 with 684,173 numbers. Digit rows only reach 0.235 with 6,912 numbers." />
</p>

*Figure 4. The notes are the compact way to send the passage, and shortening the message costs accuracy fast. Each dot is one setting on that one question set of 200. Red dots send A's hidden-state notes, purple dots send its keys and values. The dashed lines mark A's own copy and the passage itself. The shortest message that gets anywhere sends only the 12 digit rows, which gets 23.5% from 6,912 numbers.*

The 12 digit rows were chosen by a rule that knows which tokens are digits, so this is an upper bound on what a rule blind to the task could do. It gets about half as much as the full message. B could also get about 16% by picking one of the three keys at random (a third of the 49% oracle score), and 23.5% on 200 questions is not clearly above that. So I can't say whether the digit rows alone say which key belongs to which box. I haven't tested that directly.

### 5.2 Shrinking the message without telling it where the key is

In the second round, the shortest message that worked was 12 rows, chosen by a rule that knew which rows were digits. In the third round I tried automated selection rules that don't: take every nth row, take the rows with the highest numbers, average groups of rows in the passage, take the rows where model A found the token most surprising. In total that was 16 runs, not a full grid: four rules, 8 to 24 rows, read from layer 5 or layer 15, all on the same question set of 200. Every one scored between 0% and 3%.

The "surprise" rule was one I thought might work: a random digit should be hard to predict. A random digit gets a score of about 2.3 on the surprise scale used by model A, because any one of 10 digits is equally likely. The first time a colour or object is mentioned, the score is 6 to 11. The "surprise" rule picked 12 rows, of which only 16% were digits. The "every nth row" rule failed because the key was 4 particular rows out of 59, and regular spacing would mostly miss these.

To get a short message you need to know which rows to choose. A rule that knows about digits gets to about 24%. Blind rules get nowhere near.

### 5.3 Do the two models have to be identical copies?

I had assumed so, because one model's notes should only make sense to a model that builds its notes the same way. I tested it by keeping A as SmolLM2-135M-Instruct and changing B, using three question sets of 200 (600 questions).

When B is [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M), the base model that the Instruct version was fine-tuned from, the notes still work: 41.0% (interval 37.1 to 45.0), against 32.2% when B is handed the passage (this base model answers one-word questions poorly) and 37.8% for an exact text copy. Notes from a different passage and empty slots scored 0.0%. Attention memory scored 42.5%.

When B is [SmolLM-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM-135M-Instruct), the earlier generation of the same family with the same shape (576 numbers per note, 30 layers) but trained separately, the notes score 0.0% and so does attention memory. This B reads the passage as text about as well as the others (43.7% with the passage, 44.2% with an exact copy). So B does not have to be a copy, and a model fine-tuned from the same starting point can read A's notes. A separately trained model of the same shape cannot, at least in the one pair I tried. I did not check whether its failure is down to its representations or to some detail of its prompt format.

### 5.4 Why the notes stop working in later layers

Figure 3 shows the hidden-state transfer scoring nothing from layer 20 on, while attention memory from layers 15 to 29 works. I read A at one layer and wrote into B at another, to separate the two things that change when the layer changes: what the notes contain, and where B gets them.

<p align="center">
  <img src="assets/table3.svg" width="760" alt="Table 3. Accuracy on 200 questions when A's notes from one layer are written into B at another layer. Layer 5 into 5: 60.0%. Layer 10 into 10: 48.5%. Layer 15 into 15: 38.0%. Layer 20 into 20, and anything into B layer 20 or 25: 0. Layer 25 notes: 0 everywhere." />
</p>

*Table 3. Reading A at one layer and writing into B at another (one question set of 200, about plus or minus 7 points). Writing into B at layer 20 or later gets nothing from any layer of A. A's layer 20 notes still work when written into B at layer 5 (46.5%).*

Writing into B at layer 20 or later never works, whatever A's layer: B has too few layers left to use the notes. Notes read from A as late as layer 20 still work if B gets them early, so late layers hold the facts. Notes from A's layer 25 fail everywhere, and I don't have an explanation for that. A second check agrees with the first. Writing A's notes into B at every layer from 5 to 29 gets 62.5%, and from 1 to 29 gets 63.0%, slightly above the single layer. Layers 15 to 29 get 36.0%, and layers 20 to 29 get nothing. How many of B's layers get to see the message seems to matter more than what the layers hold.

I also checked whether the late layers still contain the facts. A linear read-out recovers the identity of every key digit at every layer, from the embeddings to the last one. Which box a key belongs to is recovered 91% of the time at layer 4, falls to 39% at layer 9, and climbs back to about 79% by layers 24 to 30. So late notes do contain the facts and the matching of key to box, and B still can't use them from there. This shows where the transfer breaks but not why, and explaining it would need a different kind of test than I ran.

## 6. Limitations

- At layer 5 each note still corresponds to its source word (nearest-neighbor recovery gets it every time, and a linear read-out recovers each digit at every layer). It's like copying the passage into B rather than summarizing it, so this tests handing over a representation of the words, not something deeper than the words.
- The message is larger than the passage it replaces: about 59 notes of 576 numbers, roughly 34,000 numbers vs. about 60 tokens.
- The empty slots themselves (no message) reduce accuracy on unrelated questions from 46 of 102 right to 34 of 102. Some of what I reported before was due to the slots.
- Greedy decoding means every number here is for one fixed way of answering. I did not test sampling.
- Sections 5.1 (apart from the first paragraph), 5.2 and 5.4 use single question sets of 200, so differences of a few points there are not reliable.
- I haven't measured timing, so no latency results.
- One small model family, one synthetic task, and one pair of models for the different-B test.

## 7. Hypotheses and what comes next

1. Can a second copy of the same model use the sender's hidden state without any training? Yes, in a limited way (whole passage, early layers). It carries the passage's facts, since every control scores 0.0%. A model fine-tuned from the same base can use it. A separately trained one could not.
2. Does it reduce friction (i.e. latency and information loss)? We cannot conclude this. Against an exact copy of the passage it is 5.5 points worse, and I haven't measured time.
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
uv run rigor.py --seeds 2001,2002,2003,2004,2005 --n 400 --out results/main.json   # Table 2: all conditions and controls
uv run rigor.py --report results/main.json                                         # intervals and paired differences
uv run rigor.py --b-model HuggingFaceTB/SmolLM2-135M --seeds 2011,2012,2013 --n 200 \
  --conds floor,oracle,text_verbatim,latent,latent_wrong,latent_blank,kv_all --out results/b_base.json   # Section 5.3
uv run layers.py --out results/layers.json                                         # Section 5.4
uv run run.py --n 200 --seed 1234 --repeat 3     # the original four-condition runner
python3 score.py                                 # scorer self-check
python3 data.py                                  # print sample items
```

The main run takes about 100 minutes on an M5 and the layer study about an hour.

| File | Role |
|---|---|
| `data.py` | seeded passage / question / answer generator, plus unrelated control questions |
| `controls_big.py` | the 102 unrelated one-word questions |
| `score.py` | exact-match scorer |
| `comm.py` | the channel from A to B (all the mechanism lives here) |
| `run.py` | the original runner for the four conditions |
| `rigor.py` | the larger run: five question sets, all conditions and controls, intervals |
| `layers.py` | read-A-layer by write-B-layer grid, layer windows, and the linear read-out |
| `results/` | the raw per-question results behind Tables 2 and 3 |

Decoding is greedy, so runs are deterministic.
