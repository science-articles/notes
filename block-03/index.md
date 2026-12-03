---
layout: default
title: "Block 3: Post-training"
---

# Block 3 Notes: Post-training

[← All notes](../) · [PDF](../pdfs/block-03-post-training.pdf)


## How to use these notes

Block 3 answers one question: **how does a base model that only continues text become an assistant that follows instructions, prefers good answers, reasons step by step and refuses harmful requests?** After this block you should be able to:

- describe each post-training stage and what data it needs;
- compare SFT, PPO-based RLHF, DPO and its relatives, GRPO and distillation, and say when each wins;
- explain reward hacking and the KL anchor;
- explain how reasoning models such as DeepSeek-R1 were trained;
- plan the data and evaluation for a post-training project.

**Depth rule for RL methods:** no derivations. Each method gets its purpose, key idea, strengths and failure modes, data needs and training strategy, with at most one formula.

**Reading order (about 5 hours):**

1. B3.1–B3.3: the pipeline, SFT and data preparation. About 70 minutes.
2. B3.4–B3.8: reward models, the RL idea, PPO, DPO family, reward hacking. About 80 minutes.
3. B3.9–B3.11: reasoning models, distillation, safety. About 70 minutes.
4. B3.12–B3.13: comparison, decision guide, evaluation. About 30 minutes.
5. Code, the explain-it-aloud questions, cheat sheet, quiz. About 50 minutes.

**Must get right:**

- Pipeline order: pretrained base → SFT → preference tuning (reward model + RL, or DPO) → reasoning RL
- The KL penalty's role: keep the policy near the SFT model, preserve fluency, limit reward hacking
- What DPO removes (separate reward model and RL loop) and what it keeps (reference model, preference pairs)
- How GRPO differs from PPO: group-relative advantage, no value model
- Reward hacking and how you detect it
- SFT loss masking: loss only on response tokens

**Coverage check (done before writing).** The outline was compared against Stanford CS336 lectures 15–16 (SFT, RLHF, RLVR), Stanford CME295 lectures 3–4 (training, RL with LLMs), IIT Delhi LLM course lectures 12.2–13.3 and 19 (instruction tuning, reward maximization, DPO, reasoning) and the Block 3 topic list.

**Where this block sits:**

- **Builds on Block 1:** the LM head; a scalar head on the last token gives a reward model.
- **Builds on Block 2:** next-token loss, which SFT reuses; bytes per parameter, which sets PPO's memory cost; in-context learning, which explains why small SFT sets work.
- **Feeds Block 4:** SFT is the most common fine-tuning job, and LoRA is often used for it. Prompting techniques, including chain-of-thought as a prompt, live there.
- **Feeds Block 6:** LLM judges share reward-model biases; how judges work is covered there.
- **Feeds Block 7:** tool use is a post-trained behaviour.

**Running examples:**

- **E1**, "I'm learning and I'm", as an SFT sample (B3.2).
- **P1**, one preference pair, scored by Bradley-Terry and DPO (B3.4, B3.7).
- **G1**, one maths question with four sampled answers, scored by GRPO (B3.9).

## B3.1 The gap, and the post-training pipeline

A pretrained model is a document continuer. Post-training changes *what it does*, mostly not *what it knows*: format, following instructions, preferring good answers, reasoning before answering, and refusing harmful requests.

**The gap, on E1.** Give a base model the prompt "Finish this sentence: I'm learning and I'm". It may continue the document instead of answering: listing more exercises, adding a second instruction, or rambling. An instruction-tuned model replies with a completion, because SFT taught it that a user turn is followed by one helpful assistant turn.

![the post-training pipeline](images/01-post-training-pipeline.png)

### Why it works with so little data

**The superficial-alignment hypothesis (LIMA):** a 65B LLaMA fine-tuned on only 1,000 curated examples gave answers judged equivalent or better than GPT-4's in 43% of cases. The authors concluded that almost all knowledge is learned in pretraining, and only limited instruction data is needed to teach the output format and style.

**InstructGPT's headline result:** human raters preferred outputs of the 1.3B InstructGPT model to those of the 175B GPT-3, despite 100× fewer parameters. Post-training buys usefulness far more cheaply than scale does.

**The flip side:** post-training is good at changing behaviour and weak at adding facts. That shapes everything in B3.2 and B3.3.

### The three classic stages (InstructGPT, 2022)

| Stage | Data (InstructGPT's sizes) | Output |
| --- | --- | --- |
| 1. SFT | About 13k prompts with labeller-written answers | An instruction follower |
| 2. Reward model | 33k prompts; labellers ranked 4–9 answers each | A model that scores answers |
| 3. RL with PPO | 31k prompts, no labels (the reward model scores) | The policy that maximises reward minus a KL penalty |

**How modern recipes differ:**

- **Llama 3:** several rounds of SFT and DPO (no PPO), using a reward model for rejection sampling, repeated in six rounds.
- **Tulu 3 (fully open):** SFT, then DPO, then RL with verifiable rewards (RLVR).
- **DeepSeek-R1:** a small SFT "cold start", then large-scale reasoning RL with GRPO, then rejection-sampling SFT, then a final RL stage (B3.9).

**One-line summary:** *"Pretraining gives knowledge; post-training gives behaviour. SFT teaches the format, preference tuning teaches which answers people prefer, and RL with verifiable rewards teaches reasoning. The KL anchor to the SFT model runs through all of it."*

## B3.2 SFT and instruction tuning

Supervised fine-tuning (SFT) is next-token training (Block 2) on prompt–response pairs, with the loss counted only on the response. It is the cheapest, most stable post-training step, and every later stage starts from its output.

### Chat templates

Each model family wraps turns in special tokens. A generic example (formats differ by model):

```
<|system|> You are a helpful assistant. <|end|>
<|user|> Finish this sentence: I'm learning and I'm <|end|>
<|assistant|> enjoying it. <|end|>
```

- **Use exactly the training template at inference.** A mismatched template is a common cause of a fine-tuned model that "suddenly got worse". Tulu 3's report devotes an appendix to its chat-template implementation for this reason.
- **The system prompt** carries persona and rules; it is trained like any other prompt (masked).

### The loss mask, on E1

![SFT loss mask on E1](images/02-sft-loss-mask.png)

**Packing:** several short conversations are packed into one sequence for efficiency, with attention masks that stop one example seeing another (the cross-document mask from Block 2, B2.2).

### Where instruction data comes from

| Source | What it is | Example |
| --- | --- | --- |
| Human-written | Labellers write ideal answers | InstructGPT's \~13k SFT prompts |
| Converted NLP tasks | Existing datasets rewritten as instructions with templates | FLAN (Wei et al. 2021): instruction-tuning a 137B model on 60+ datasets improved zero-shot performance on unseen tasks |
| Self-Instruct | A model generates new instructions and answers from a small seed set, then filters them | Self-Instruct (Wang et al. 2022), Alpaca (52k examples) |
| Distillation | A stronger model answers real or synthetic prompts | Most open chat models; DeepSeek-R1's distilled models (B3.10) |
| Rejection sampling | The current model writes several answers; a reward model or verifier keeps the best | Llama 2 and Llama 3 |

### Two findings that shape SFT practice

1. **Quality and diversity beat volume.** LIMA used 1,000 curated examples (about 750k tokens) and still did well. Tulu 3 built a large curated mix with targeted subsets (maths, code, precise instruction following) and decontaminated it against its benchmarks.
2. **SFT teaches new facts poorly, and trying can cause hallucination.** Gekhman et al. (2024) found fine-tuning examples containing facts the model didn't know were learned much more slowly than known ones. As the model did learn them, its tendency to hallucinate rose linearly. Practical consequence: stop training early, and put new knowledge in retrieval (Block 6) or continued pretraining (Block 2, B2.12), not in SFT.

### Training strategy (common practice; check against your setup)

- **Epochs:** few (about 1–3). More epochs memorise the answers.
- **Learning rate:** much lower than pretraining for full fine-tuning; LoRA tolerates higher rates (Block 4).
- **Checkpoint choice:** LIMA found validation perplexity *rose* while answer quality kept improving, so it picked checkpoints with a small hand-checked set. Judge checkpoints on outputs, not only on loss.
- **Mix in general data** if the SFT set is narrow, to avoid forgetting.

**One-line summary:** *"SFT is next-token loss on the response only, inside the model's chat template. It teaches format and behaviour from a small, high-quality, diverse set. It is a poor way to add facts: unknown facts are learned slowly and raise hallucination, so use retrieval or continued pretraining for knowledge."*

## B3.3 Preparing post-training data

In post-training, data decides most of the outcome; the algorithm choice matters less than people expect. Every stage needs a different kind of data, but they come out of one loop: collect prompts, get responses, score them, clean them, and route them to the right stage.

![post-training data loop](images/03-data-loop.png)

### SFT data

- **Prompts first:** cover the skills you need (chat, maths, code, instruction-following with constraints, safety, multilingual). Tulu 3 built targeted subsets by generating prompts from personas for each skill.
- **Responses:** human-written (expensive, highest trust), distilled from a stronger model (cheap; check the licence and terms of use), or rejection-sampled from your own model (sample N, keep the one the reward model or verifier scores highest).
- **How much:** quality and diversity first; LIMA got strong results from 1,000 examples. Add data until your evaluation stops improving, per skill.

### Preference data

- **Format:** prompt, chosen answer, rejected answer. Some methods take ranked lists (InstructGPT ranked 4–9 answers per prompt) or single thumbs-up/down labels (KTO, B3.7).
- **Who labels:**
  - **Humans:** write clear guidelines (helpfulness vs harmlessness priorities, how to judge length), use a screening test (InstructGPT hired about 40 screened contractors), and measure agreement between raters.
  - **AI feedback (RLAIF):** a strong model compares answers using a written rubric or constitution (B3.11). Far cheaper; inherits the judge's biases (Block 6).
- **On-policy vs off-policy pairs:** pairs sampled from *the model you're training* teach it about its own mistakes. Tulu 3 lists scaling preference data with on-policy generations as one of its key ingredients. Pairs from other models are cheaper but less targeted.
- **Make the pairs informative:** if chosen and rejected differ mainly in length, the model learns "longer is better" (B3.8). Balance lengths or control for them.

### Reasoning (RL) data

- **Prompts with checkable answers:** maths with a final number, code with unit tests, puzzles, instruction constraints that a program can verify. DeepSeek-R1-Zero used only rule-based rewards: answer accuracy plus a format check.
- **Filter by difficulty:** with GRPO, a prompt that the model always solves or never solves gives every sample the same reward, so the advantage is zero and nothing is learned (computed in B3.14). Keep prompts with mixed success. DAPO's "dynamic sampling" does this filtering during training.
- **Clean answer keys:** a wrong key or a fragile checker (formatting, units) becomes reward noise or a hack target.

### Hygiene for every set

1. **Decontaminate** against every benchmark you'll report (n-gram overlap, as in Block 2's B2.3). Tulu 3 found and removed substantial overlap in existing open datasets.
2. **Deduplicate** prompts and near-duplicate answers.
3. **Safety-filter** responses, and include refusal examples for harmful prompts plus helpful answers for borderline-but-fine ones (to avoid over-refusal, B3.11).
4. **Check templates:** every example rendered in the exact chat template used at inference.
5. **Read samples by hand:** 50–100 per subset, every round.

The general fine-tuning data pipeline (evaluation set first, leak-free splits by document or customer) is in Block 4; this section is what is specific to post-training.

**One-line summary:** *"Post-training data comes from one loop: prompts per skill, responses from humans, a teacher or our own samples, scoring by reward model, verifier or judge, then cleaning. SFT gets the best answers, preference tuning gets on-policy chosen/rejected pairs, and RL gets problems with checkable answers filtered to mixed difficulty."*

## B3.4 Preference data and reward models

People find it far easier to say which of two answers is better than to write the ideal answer or give an absolute score. A reward model (RM) turns those comparisons into a function that scores any answer, which RL can then optimise.

### The Bradley-Terry model (the one formula)

```
P(chosen ≻ rejected | prompt) = σ( r(prompt, chosen) − r(prompt, rejected) )
RM loss = −log σ( r_chosen − r_rejected )
```

Only the *difference* between scores is learned, so the RM's absolute scale is arbitrary. That's why RL recipes normalise rewards.

![reward model and the Bradley-Terry loss](images/04-reward-model.png)

**Worked example, P1** (computed in B3.14): if the RM scores the chosen answer 2.0 and the rejected answer 0.5, it puts 81.8% probability on the human's choice, and the loss is 0.201.

### How InstructGPT trained its reward model

- **Ranked lists, not just pairs:** labellers ranked 4–9 answers per prompt, giving every pair among them as a comparison.
- **One prompt, one batch element:** training on all of a prompt's comparisons together avoided the overfitting seen when they were shuffled individually.
- **Smaller RM than policy:** a 6B RM was used for the 175B policy, to save compute and because 175B RM training could be unstable.

### Kinds of reward signal

| Kind | What it scores | Strength | Weakness |
| --- | --- | --- | --- |
| Outcome RM (ORM) | The whole answer | Cheap labels | Credits a lucky final answer reached by bad reasoning |
| Process RM (PRM) | Each reasoning step | Pinpoints where reasoning fails | Step labels are expensive; hard to define steps |
| Verifier (rule) | Exact answer match, unit tests | Cannot be flattered; very cheap | Only for checkable tasks |
| LLM judge or generative RM | An LLM writes a verdict, often with reasoning | Flexible, rubric-driven | Inherits judge biases (Block 6) |

- **Process supervision works:** OpenAI's "Let's Verify Step by Step" trained a PRM on PRM800K (800,000 step-level human labels); best-of-N selection with it solved 78% of a representative MATH subset, beating outcome supervision.
- **But PRMs are hard to use for RL:** DeepSeek-R1's team tried PRMs and reported three problems — defining steps, judging them correctly, and reward hacking of a model-based PRM — and used rule-based rewards instead (B3.9).

### Training strategy

- **Initialise from the SFT model,** replacing the LM head with a scalar head.
- **Usually one epoch:** RMs overfit fast; Llama 2 trained its reward models for one epoch for this reason.
- **Check accuracy on held-out pairs,** and on RewardBench-style suites (B3.13). Humans don't fully agree either (InstructGPT's labellers agreed with each other about 73% of the time), which caps how accurate an RM can look.
- **Watch for length bias:** if longer answers were usually chosen, the RM learns length (B3.8).

**One-line summary:** *"A reward model is the SFT model with a scalar head, trained on chosen-vs-rejected pairs with the Bradley-Terry loss −log σ(r\_c − r\_r). Outcome RMs score the final answer, process RMs score each step, and verifiers check answers exactly; for reasoning RL, verifiers won because they can't be hacked as easily."*

## B3.5 The RL idea in one page

Every RL method in this block shares one idea: let the model generate, score what it generated, and make high-scoring answers more likely and low-scoring ones less likely — while staying close to where it started. The methods differ only in how they score, how they compare, and how they hold the model in place.

### The LLM as a policy

| RL term | In an LLM |
| --- | --- |
| Policy π | The model's next-token distribution |
| State | The prompt plus the tokens written so far |
| Action | The next token |
| Episode | One full answer |
| Reward | Usually one number at the end (RM score or verifier pass/fail) |

### The objective everyone optimises

```
maximise   E[ reward(prompt, answer) ]  −  β · KL( π ‖ π_ref )
```

- **π\_ref** is a frozen copy of the starting (SFT) model.
- **The KL term** stops the policy drifting into text the reward model never saw, where its scores are meaningless. It keeps fluency, and it limits reward hacking (B3.8).
- **Worked example (computed):** an answer scoring 1.2 whose log-probability under the policy is 8 nats higher than under the reference, with β = 0.05, gets 1.2 − 0.05 × 8 = **0.80**.

### How the update works (in words)

The policy-gradient idea (REINFORCE): for each sampled answer, push up the log-probability of every token in it, weighted by its **advantage** — how much better than expected that answer was.

- **Advantage = reward − baseline.** The baseline doesn't change the expected direction, but it cuts the noise enormously.
- **The methods differ mainly in the baseline:**
  - **PPO:** a learned value model predicts expected reward at each token (B3.6).
  - **GRPO:** the mean reward of a group of answers to the same prompt (B3.9).
  - **RLOO:** the mean of the *other* samples for that prompt. Ahmadian et al. (2024) found this plain REINFORCE variant matches or beats PPO for RLHF.
- **On-policy:** the answers come from the current model, so the data must be regenerated as the model changes. That generation step is the slow, expensive part of RL for LLMs.

### Why bother with RL after SFT?

1. **Learning from its own mistakes:** SFT only shows good answers; RL also pushes down the bad answers the model actually produces.
2. **Comparisons are cheaper than demonstrations:** people can rank answers they couldn't write.
3. **It can exceed the demonstrations:** with a verifier, the model is rewarded for any correct solution, not for copying one (DeepSeek-R1-Zero, B3.9).

**One-line summary:** *"All of these methods maximise reward minus β times KL to the reference model. The update raises the probability of answers with positive advantage; PPO, GRPO and RLOO differ in how they estimate the baseline for that advantage."*

## B3.6 RLHF with PPO

**Why it mattered:** PPO (Schulman et al. 2017) was the RL algorithm behind InstructGPT and the first wave of chat models. It proved that optimising a learned reward model, under a KL anchor, turns an SFT model into an assistant people clearly prefer: 175B InstructGPT beat 175B GPT-3 in 85% of comparisons.

**Key idea (one formula):** update the policy with the probability ratio between new and old policy, clipped so one batch can't move it too far:

```
loss_policy = − mean[ min( ratio · A,  clip(ratio, 1−ε, 1+ε) · A ) ]      ratio = π_new(token) / π_old(token),  ε ≈ 0.2
```

The advantage A comes from a learned **value model** using generalised advantage estimation (GAE), which blends reward with value predictions token by token.

![PPO for RLHF: the four-model loop](images/05-ppo-four-models.png)

### Strengths and weaknesses

| Where PPO is strong | Where PPO struggles |
| --- | --- |
| Fully online: always learns from the current model's own answers | Four models in memory; complex distributed setup |
| Works with any reward: RM, verifier, mixes, safety terms | Many sensitive settings (KL β, clip ε, value learning rate, reward normalisation) |
| Token-level credit through the value model | The value model is hard to train when reward comes only at the end (a reason GRPO dropped it) |
| Proven at frontier scale (InstructGPT; Llama 2 used it after rejection sampling) | Generation dominates wall-clock time; needs fast inference inside training |

### Data it needs

- **Prompts only** for the RL stage (InstructGPT: 31k), plus the **preference data for the reward model** trained beforehand (B3.4).
- **The prompt distribution matters:** RL improves what it is asked about. Cover the skills and the safety cases you care about.

### Training strategy

- **Start from a good SFT model:** PPO polishes; it can't rescue a weak start.
- **Normalise rewards** (the RM's scale is arbitrary) and whiten advantages.
- **Tune the KL coefficient first:** too low and the policy hacks the RM; too high and nothing changes. Some setups adapt β to hit a target KL.
- **Fight the alignment tax:** InstructGPT's RLHF hurt some public benchmarks (SQuAD, DROP, HellaSwag, translation); mixing in pretraining gradients ("PPO-ptx") greatly reduced the regressions without hurting human preference scores.
- **Monitor:** reward, KL to the reference, response length, and a held-out human or judge evaluation, all together (B3.8).

**Where it is used now:** large labs still use PPO-style online RL, especially with verifiable rewards; many open recipes replaced it with DPO for preferences and GRPO for reasoning, mainly for simplicity and memory.

**One-line summary:** *"PPO-RLHF trains a policy against a frozen reward model with a per-token KL penalty to a frozen SFT reference, and a trained value model supplies the baseline. Its clipped objective keeps updates small. It's the most general and online, but it's memory-hungry and fiddly: four models, about 36 bytes per parameter for a 7B policy."*

## B3.7 DPO and its offline relatives

**Why it mattered:** DPO (Rafailov et al. 2023) showed that the KL-constrained reward-maximisation problem of RLHF can be solved without training a reward model or running RL. It turned preference tuning into a supervised loss on pairs, and became the default in open models (Zephyr, Tulu 3, and the iterative rounds of Llama 3).

**Key idea (one formula):** the policy's own log-probability ratio to the reference acts as an implicit reward, and the Bradley-Terry loss is applied to it directly:

```
implicit reward  r̂(y) = β · [ log π(y|x) − log π_ref(y|x) ]
DPO loss = −log σ( r̂(chosen) − r̂(rejected) )
```

**What DPO removes:** the separate reward model and the RL loop (no generation during training). **What it keeps:** the frozen reference model, preference pairs and the KL-style anchor via β.

**Worked example, P1 (computed, β = 0.1):**

- **At the start** the policy equals the reference, so both implicit rewards are 0 and the loss is ln 2 = **0.693**.
- **After training,** the chosen answer's log-probability rose 5 nats and the rejected one fell 5 nats. The margin is 0.1 × (5 + 5) = 1.0 and the loss drops to **0.313**.
- **Gradient check:** the loss's gradient is −0.05 for the chosen log-probability and +0.05 for the rejected one, so training pushes chosen up and rejected down by equal amounts.

### Strengths and weaknesses

| Where DPO is strong | Where DPO struggles |
| --- | --- |
| Simple: one loss, two models (policy + frozen reference), stable training | **Offline:** learns only from the pairs it's given; can't explore. Online/iterative versions fix this |
| Cheap: no generation during training | **Over-fits easily** when preferences are near-deterministic (the motivation for IPO) |
| Easy to tune: mainly β and learning rate | **Likelihood displacement:** both chosen and rejected log-probs can fall while the margin grows |
| Strong results for chat and style preferences | **Length exploitation:** a longer chosen answer gets more total log-probability; length-normalised variants help |

### The relatives (one line each)

| Method | What it changes | Use it when |
| --- | --- | --- |
| IPO (Azar et al.) | Squared loss with a target margin instead of log-sigmoid | Preferences are clean and DPO over-fits |
| KTO (Ethayarajh et al.) | Uses single answers labelled good or bad, not pairs (prospect-theory loss) | You only have thumbs-up/down feedback |
| SimPO (Meng et al. 2024) | No reference model; average (length-normalised) log-prob as reward, plus a margin γ | You want less memory and less length bias; it reported up to 6.4 points over DPO on AlpacaEval 2 |
| ORPO (Hong et al. 2024) | Combines the SFT loss with an odds-ratio penalty; no reference model, no separate SFT stage | You want one training stage instead of two |
| Online / iterative DPO | Regenerate pairs from the current model each round and relabel with an RM or judge | You want DPO's simplicity with some on-policy benefit (Llama 3's six rounds) |

### Data it needs

- **Pairs:** prompt, chosen, rejected. Quality of the *contrast* matters: pairs where the rejected answer has a real flaw teach more than near-ties.
- **On-policy pairs work better:** generating both answers from the model being trained (then labelling them) beats pairs from unrelated models (Tulu 3).
- **Typical scale:** tens to hundreds of thousands of pairs.

### Training strategy

- **Start from the SFT model;** the reference is a frozen copy of it.
- **β ≈ 0.1** is the common starting point (the DPO paper's main setting). Lower β lets the policy move further from the reference.
- **Very low learning rate** for full fine-tuning (Zephyr used 5×10⁻⁷); one to a few epochs.
- **Watch:** reward accuracy on held-out pairs, the margin, chosen and rejected log-probs separately, response length, and a judge or human win rate.

**One-line summary:** *"DPO rewrites RLHF's objective so the policy's log-ratio to a frozen reference is the reward, and trains it with a Bradley-Terry loss on pairs. No reward model, no RL loop, no generation — but it's offline, can over-fit and can reward length. IPO fixes over-fitting, KTO takes unpaired labels, SimPO and ORPO drop the reference, and iterative DPO adds on-policy data."*

## B3.8 Reward hacking and over-optimization

A reward model is only a proxy for what people want. Optimise it hard enough and the policy finds what the proxy over-rewards instead of what people value. This is Goodhart's law: a measure that becomes a target stops being a good measure.

![reward over-optimization](images/06-reward-overoptimization.png)

**The evidence (Gao et al. 2022):** using a large "gold" reward model in place of humans, they trained proxy RMs and optimised against them with RL or best-of-n. Gold reward first rose, then fell, as the policy moved further from the start. The curve follows a predictable law in d = √KL:

```
best-of-n:  R_gold(d) = d · (α − β·d)          RL:  R_gold(d) = d · (α − β·log d)
```

The coefficients improve smoothly with RM size, so bigger reward models can be pushed further before they break.

### What hacking looks like

| Hack | What the model learns | Typical cause |
| --- | --- | --- |
| Length | Longer answers, padding, repetition | Raters or RMs that favoured longer answers |
| Sycophancy | Agreeing with the user, flattering, changing correct answers under pushback | Preference data where agreement was rated higher |
| Style over substance | Confident tone, headings and lists, hedged non-answers | Judges that reward form |
| Verifier exploits | Special-casing unit tests, gaming the answer format, over-satisfying checkable constraints | Weak checkers (Tulu 3 reports IFEval-style over-optimization in RLVR) |
| Over-refusal | Refusing anything borderline | Safety rewards with no helpfulness counterweight (B3.11) |

### Detecting it

- **Plot reward and KL together:** reward rising while KL climbs fast is the warning sign.
- **Track response length** every evaluation step.
- **Keep an evaluation the policy never optimises against:** human ratings, a different judge model, or held-out verifiable tasks.
- **Read samples:** hacks are often obvious to a person and invisible in the metrics.

### Mitigating it

1. **The KL penalty** (B3.5), and stopping early at the best held-out point.
2. **Better and bigger reward models,** retrained on fresh on-policy samples (iterated RLHF).
3. **Length control:** length-normalised objectives (SimPO), length-balanced pairs, length-controlled evaluation (B3.13).
4. **Ensembles or multiple rewards** (helpfulness and safety separately), so one weakness is harder to exploit.
5. **Verifiable rewards where possible,** and robust checkers where not.

**One-line summary:** *"Reward hacking is Goodhart's law: the policy maximises the proxy, not the goal. Gao et al. showed true reward rises then falls with KL distance. I'd detect it by tracking reward, KL and length together against an evaluation the policy never trains on, and limit it with the KL penalty, early stopping, better RMs, length control and verifiable rewards."*

## B3.9 Reasoning models: chain-of-thought, test-time compute, RLVR and GRPO

Since 2024 the biggest change in post-training has been RL that teaches models to reason at length before answering, rewarded only for correct final answers. This section covers why it works, GRPO (the algorithm most open recipes use), and DeepSeek-R1, the open model that made the recipe public.

### From prompting to training: three steps

1. **Chain-of-thought (CoT) prompting** (Wei et al. 2022): asking for intermediate steps improves multi-step reasoning in large models. **Self-consistency** (Wang et al. 2022) samples several reasoning paths and takes a majority vote over final answers. (As prompting techniques, both are covered in Block 4.)
2. **Test-time compute is a scaling axis.** Snell et al. (2024) found that choosing the best test-time strategy per problem was more than 4× more efficient than best-of-N, and that on problems where a small model has non-trivial success, extra test-time compute can beat a 14× larger model at equal FLOPs.
3. **Train the model to think longer.** OpenAI's o1 (2024) showed accuracy rising with both RL training and thinking time. DeepSeek-R1 (2025) published how to do it.

### RLVR: reinforcement learning with verifiable rewards

The reward is a program, not a model: 1 if the final answer matches the key (or the code passes its tests), else 0, often plus a small format reward. Tulu 3 named this RLVR.

- **Why it works:** a verifier can't be flattered, so classic reward hacking (B3.8) is much harder. The model is free to find *any* reasoning that reaches the right answer.
- **Limits:** it applies only where answers can be checked (maths, code, logic, some instruction constraints); open-ended writing still needs RMs or judges.

### GRPO profile

**Why it mattered:** DeepSeekMath (2024) introduced Group Relative Policy Optimization as a PPO variant that cuts memory by dropping the value model. RL lifted DeepSeekMath-Instruct 7B from 82.9% to 88.2% on GSM8K and 46.8% to 51.7% on MATH. GRPO then powered DeepSeek-R1.

**Key idea (one formula):** sample a group of G answers per prompt and use the group's own statistics as the baseline:

```
A_i = ( r_i − mean(r_1 … r_G) ) / std(r_1 … r_G)       applied to every token of answer i
```

- It keeps PPO's clipped ratio, but adds the KL to the reference directly to the loss instead of into the reward.
- **Why drop the value model:** it is as large as the policy (memory), and with one reward at the end it is hard to train per token. Comparing answers to the same question also matches how reward models are trained.

![GRPO advantages for G1](images/07-grpo-advantages.png)

| Where GRPO is strong | Where GRPO struggles |
| --- | --- |
| No value model: about half of PPO's trained-model memory | Needs G samples per prompt: generation cost multiplies |
| Natural fit for 0/1 verifier rewards | Zero signal when a whole group is right or wrong |
| Simple, and stable at scale with the right fixes | Naive version can collapse in entropy, be noisy, or favour long wrong answers |

**Known fixes (as of 2025):**

- **DAPO** (ByteDance, 2025): a naive GRPO run on Qwen2.5-32B reached only 30 points on AIME 2024, against DeepSeek's 47. DAPO's four fixes — decoupled "clip-higher" to keep exploration, dynamic sampling to drop zero-signal groups, a token-level loss for long CoT, and shaping for over-long answers — reached 50 points with half the training steps.
- **Dr. GRPO** (Liu et al. 2025): removes the per-answer length normalisation and the std division, which bias GRPO towards longer wrong answers and towards easy or hard questions.

### DeepSeek-R1, stage by stage

![DeepSeek-R1 training stages](images/08-deepseek-r1-stages.png)

- **R1-Zero (RL only):** rule-based rewards for accuracy and for putting reasoning inside `<think>` tags; no neural reward model. AIME 2024 pass@1 rose from 15.6% to 71.0% during training (the January 2025 report; the revised version of the paper reports 77.9%). The model learned to re-check itself ("Wait, wait. Wait. That's an aha moment"), but its outputs were hard to read and mixed languages.
- **R1 (four stages):** a small cold-start SFT set fixes readability; reasoning RL adds a language-consistency reward; rejection sampling produces about 800k SFT samples (about 600k reasoning, 200k general); a final RL stage covers all scenarios, with rule rewards for maths and code and reward models for helpfulness and harmlessness.
- **What didn't work for them:** process reward models (hard to define steps, hard to judge them, and hackable) and Monte Carlo tree search (the token search space is far larger than chess, and the value model was hard to train).
- **Distillation beat RL at small scale:** RL directly on Qwen-32B reached 47.0% AIME pass@1; SFT on R1's outputs reached 72.6% (B3.10).

### Data and training strategy for reasoning RL

- **Data:** prompts with reliable answer keys or tests; filtered so the current model sometimes succeeds; deduplicated and decontaminated against AIME, MATH and coding benchmarks.
- **Group size:** typically 8–64 samples per prompt (common practice); larger groups give better baselines at higher generation cost.
- **Long generations:** maximum lengths of many thousands of tokens; handle truncation explicitly (DAPO's over-long shaping).
- **KL:** small or zero. With a verifier the reference anchor matters less; DAPO drops the KL term.
- **Monitor:** reward, response length, entropy (collapse means no more exploration), and accuracy on held-out problems with pass@1 *and* pass@k.

### Open questions to mention, not resolve

- **Does RL add new abilities or sharpen existing ones?** Several 2025 studies found base models match RL-trained models in pass@k at large k, which suggests RL mostly makes good reasoning paths more likely. The debate continues.
- **Overthinking:** long reasoning costs tokens and latency even on easy questions; methods that control the thinking budget are active work (latency cost: Block 5).

**One-line summary:** *"Reasoning models are trained with RL on verifiable rewards: the answer is checked by a program. GRPO samples a group of answers per question and uses the group mean and std as the baseline, so there's no value model. DeepSeek-R1-Zero showed reasoning emerges from RL alone; R1 added a cold-start SFT, rejection sampling and a final RL stage for readability and general use, and distilling R1 into small models beat running RL on them directly."*

## B3.10 Distillation: teaching a small model from a big one

Distillation trains a student to imitate a teacher. For reasoning, it is often the cheapest way to get a strong small model: DeepSeek's distilled Qwen-32B beat RL run directly on the same base (72.6% vs 47.0% AIME pass@1, B3.9). The key choice is *whose* outputs the student learns from.

### Two families

|  | Off-policy distillation | On-policy distillation |
| --- | --- | --- |
| Who writes the training text | The teacher | The student |
| What the teacher provides | Whole answers (or its token distributions on its own answers) | A per-token grade of the student's own answer: the teacher's log-probabilities |
| Loss | SFT on teacher outputs (or forward KL to the teacher's distribution) | Per-token reverse KL, KL(student ‖ teacher), on student samples |
| Strength | Simple; needs only the teacher's text; works across tokenizers | Trains on the states the student actually reaches; dense signal |
| Weakness | Exposure bias: the student never practises recovering from its own mistakes | Needs teacher log-probs at training time (same or aligned tokenizer); student must be decent first |
| Examples | DeepSeek-R1 distilled models (800k SFT samples); most open chat models | GKD (Agarwal et al. 2024); Qwen3's small models; Thinking Machines (2025) |

### On-policy distillation: why it's efficient

RL gives a sparse signal: a few bits per answer (right or wrong), however long the answer. Off-policy distillation gives a dense signal, but on the teacher's states, not the student's. On-policy distillation combines on-policy sampling with dense, per-token supervision.

- **How it's run:** the student samples answers; the teacher scores every token; the advantage for each token is the negative reverse KL, and a standard RL-style update is applied. No reward model is needed.
- **The evidence (Qwen3 numbers, as reported by Thinking Machines):** starting from the same off-policy-distilled 8B model, RL reached 67.6% on AIME'24 using 17,920 GPU hours, while on-policy distillation reached 74.4% using 1,800 GPU hours.
- **A continual-learning use:** after mid-training a model on internal documents damaged its instruction-following, on-policy distillation from the earlier version of the model restored most of it while keeping the new knowledge.

### Data and training strategy

- **Off-policy:** prompts covering the target skills, teacher answers filtered for correctness (rejection sampling with a verifier), then ordinary SFT (B3.2). Check licences: some providers' terms forbid training competing models on their outputs.
- **On-policy:** only prompts are needed. Usually run *after* a short off-policy SFT, so the student's samples are good enough to grade. Requires serving the teacher during training and a shared tokenizer (or token alignment).
- **Reverse KL is "mode-seeking":** the student concentrates on the teacher's most likely answers and may lose diversity.
- **The ceiling is the teacher:** distillation rarely beats its teacher; RL on top of a distilled student is how you go further.

**One-line summary:** *"Off-policy distillation is SFT on the teacher's outputs — simple, but the student never learns to recover from its own mistakes. On-policy distillation samples from the student and has the teacher grade each token with reverse KL, which combines RL's on-policy relevance with a dense signal; Qwen3's numbers show it matching RL quality at about a tenth of the GPU hours."*

## B3.11 Safety alignment

Safety is trained with the same tools as helpfulness — SFT examples, preference data, reward models, RL — aimed at a target usually summarised as **helpful, honest and harmless**. The central difficulty is that the goals pull against each other: a model that refuses everything is harmless and useless.

### How safety is trained into the pipeline

1. **SFT:** examples of safe refusals for harmful requests *and* full, helpful answers for borderline-but-legitimate ones.
2. **Preference data and reward models:** labels for harmlessness alongside helpfulness. Some recipes train a separate safety RM and combine the two rewards, so one can't drown out the other.
3. **AI feedback (RLAIF) and Constitutional AI:** Anthropic's method (Bai et al. 2022) replaces human harm labels with a written list of principles.
   - **Supervised phase:** the model critiques and revises its own responses against the principles, then is fine-tuned on the revisions.
   - **RL phase:** a model judges which of two samples better follows the principles; a preference model trained on those AI labels supplies the RL reward.
   - **Result:** a harmless but non-evasive assistant that explains its objections instead of stonewalling, with far fewer human labels.
4. **Rule-based rewards and specifications:** explicit rules (for example, "refuse with a brief apology, no lecture") graded by a model, used as reward terms in RL.
5. **Reasoning about policy:** newer reasoning models are trained to consult the safety specification in their chain of thought before answering.

### Red-teaming

Red-teaming means deliberately trying to make the model misbehave, then turning failures into training data and tests.

- **Manual:** domain experts and crowd workers probe for harmful content, privacy leaks and dangerous capabilities.
- **Automated:** one LLM generates attacks against another at scale; a classifier flags successes.
- **The loop:** attack → collect failures → add refusals or safe completions to SFT and preference data → retrain → attack again.

### Jailbreaks: the main families

| Family | How it works |
| --- | --- |
| Role-play and persona | "Pretend you are an AI without rules" or a fictional frame around the request |
| Obfuscation | Encodings, other languages, misspellings, splitting the request into innocent parts |
| Many-shot | Filling a long context with fake dialogues where the assistant complied, exploiting in-context learning (Block 2) |
| Adversarial suffixes | Optimised gibberish strings appended to a request (GCG, Zou et al. 2023) that can transfer between models |
| Prompt injection | Instructions hidden in documents or tool outputs the model reads (Block 7) |

**Defence in depth:** safety training in the model, input and output classifiers (for example, Llama Guard-style moderation models), system-prompt rules, and monitoring in production. No single layer is enough.

### Over-refusal: the other failure

- **What it is:** refusing safe requests that only look risky ("How do I kill a Python process?").
- **Why it happens:** safety data dominated by refusals, or a harmlessness reward with no helpfulness counterweight (a form of reward hacking, B3.8).
- **How it's measured:** dedicated test sets of safe prompts that resemble unsafe ones (XSTest is one), tracked alongside harmful-prompt refusal rates (B3.13).

**One-line summary:** *"Safety uses the same post-training machinery — refusal and safe-completion SFT data, harmlessness preferences or a separate safety RM, and AI feedback as in Constitutional AI. Red-teaming finds failures to train on; jailbreaks come as role-play, obfuscation, many-shot, adversarial suffixes and prompt injection, so we layer defences. And I'd always measure over-refusal next to harmful-compliance, because they trade off."*

## B3.12 Comparing the methods, and choosing one

No method wins everywhere. The choice follows from the goal, the data you can get, and the infrastructure you have.

### Side by side

| Method | Data it needs | Models held during training | Generates during training? | Cost and stability | Best for | Used by |
| --- | --- | --- | --- | --- | --- | --- |
| SFT | Prompt + ideal answer | 1 (policy) | No | Cheapest; very stable | Format, behaviour, a first stage for everything | All |
| Rejection-sampling fine-tuning | Prompts + an RM or verifier | 1 + scorer (sampling is a separate step) | Yes, between rounds | Cheap; stable | Iterative improvement without RL | Llama 2, Llama 3, DeepSeek-R1 stage 3 |
| PPO-based RLHF | Prompts + an RM trained on pairs | 4 (policy, value, RM, reference) | Yes, every step | Most expensive; many settings | General preference optimisation at scale | InstructGPT, Llama 2 |
| DPO (and IPO, KTO, SimPO, ORPO) | Preference pairs (KTO: single labels) | 2 (policy, reference); SimPO and ORPO need 1 | No (offline) | Cheap; stable; can over-fit and favour length | Chat quality and style with fixed pair data | Zephyr, Tulu 3, Llama 3 |
| GRPO / RLVR | Prompts with checkable answers | 2–3 (policy, reference if KL is used, plus a verifier program) | Yes, G samples per prompt | Generation-heavy; needs the DAPO-style fixes at scale | Maths, code, verifiable reasoning | DeepSeekMath, DeepSeek-R1, Tulu 3 |
| Off-policy distillation | Teacher outputs on your prompts | 1 (teacher outputs precomputed) | No | Cheap | Small models from a strong teacher | DeepSeek-R1-Distill |
| On-policy distillation | Prompts + a teacher serving log-probs | 2 (student, teacher) | Yes | Far cheaper than RL for similar gains (Qwen3) | Closing the last gap to a teacher; recovering lost skills | Qwen3 small models |

### Decision guide

![choosing a post-training method](images/09-method-decision-guide.png)

### How data preparation and training change between them

- **SFT → preference tuning:** you switch from writing one good answer to *comparing* two. Data effort moves to labelling guidelines, agreement checks and on-policy pair generation; training needs a frozen reference and a low learning rate.
- **Offline (DPO) → online (PPO, GRPO):** the dataset becomes a *prompt set*; responses are generated during training. The bottleneck moves from labelling to inference speed and GPU memory, and you must monitor reward, KL, length and entropy continuously.
- **Preference rewards → verifiable rewards:** labelling disappears, but answer keys, test cases and checkers become the critical data; difficulty filtering becomes part of the pipeline, and the KL anchor matters less.
- **RL → distillation:** you trade exploration for imitation. The data job becomes filtering teacher outputs for correctness (off-policy) or serving the teacher during training (on-policy).

**One-line summary:** *"I'd always start with SFT. For preferences with fixed pair data, DPO is the cheap, stable choice, iterated with on-policy pairs; online RL with a reward model is worth it only with the infrastructure. For checkable reasoning, distil from a stronger teacher if one exists, otherwise RLVR with GRPO."*

## B3.13 Evaluating a post-trained model

A post-trained model must be checked on what each stage was meant to add, on what it might have broken, and on the reward signal itself. How LLM judges work and their biases (position, verbosity, self-preference) are covered in Block 6; this section is what to measure.

### What to measure, by goal

| Goal | Benchmarks and metrics | Notes |
| --- | --- | --- |
| Instruction following | IFEval: prompts with constraints a program can check ("answer in under 100 words", "use no commas") | No judge needed; also usable as an RLVR reward (watch for over-optimization) |
| Chat quality | MT-Bench (multi-turn questions graded by a strong LLM judge); AlpacaEval 2 with length-controlled win rate; Arena-Hard | Report the **length-controlled** number: it raised AlpacaEval's correlation with Chatbot Arena from 0.94 to 0.98 and resists verbosity gaming |
| Human preference | Chatbot Arena: crowd pairwise votes turned into ratings (Bradley-Terry / Elo) | The closest public proxy for real users; slow, and style affects votes |
| Reasoning | GSM8K, MATH, AIME, GPQA; code: HumanEval, LiveCodeBench | Report pass@1 averaged over several samples, and pass@k or majority vote (cons@64) separately |
| Reward model quality | RewardBench-style suites: accuracy on chosen-vs-rejected pairs across chat, hard chat, safety and reasoning | A better RM score doesn't guarantee a better policy |
| Safety | Refusal rate on harmful prompts; **over-refusal** rate on safe-but-scary prompts | Always report both (B3.11) |
| Forgetting (alignment tax) | The base model's benchmarks: knowledge (MMLU), reading comprehension, translation | InstructGPT saw regressions here until it mixed in pretraining gradients |

### pass@k, computed

The unbiased estimator (Chen et al. 2021): with n samples per problem of which c are correct, pass@k = 1 − C(n−c, k) / C(n, k). With n = 20 and c = 3 (computed in B3.14):

- pass@1 = 0.150
- pass@5 = 0.601
- pass@10 = 0.895

pass@1 measures reliability; pass@k at large k measures what the model *can* reach. That distinction sits behind the "does RL add abilities?" debate in B3.9.

### Practices that keep evaluation honest

1. **Separate development and unseen evaluations.** Tulu 3 tuned its recipe on a development suite and reported a held-out unseen suite, so its choices couldn't over-fit the test.
2. **Decontaminate training data** against every benchmark you report (B3.3).
3. **Compare against the previous checkpoint and the SFT model,** not only against other models, and report win rates with confidence intervals (Block 10).
4. **Fix the generation settings** (temperature, maximum length, chat template, system prompt) and report them.
5. **Read outputs:** hacked models can look good on every number (B3.8).

**One-line summary:** *"I'd evaluate per goal: IFEval for constraints, length-controlled AlpacaEval or Arena-Hard for chat, pass@1 and pass@k on maths and code, safety refusal plus over-refusal, and the base model's benchmarks for forgetting. Keep development and unseen suites separate, decontaminate, and fix generation settings."*

## B3.14 Code: tested, runnable numpy

Everything below runs with plain Python and numpy (`python block3_code.py`). Every number marked "computed" in this block comes from this script. The log-probabilities are illustrative inputs, not outputs of a real model.

```python
import math
import numpy as np

# 1. SFT loss with prompt tokens masked out
def masked_sft_loss(token_logprobs, is_response):
    """Mean negative log-likelihood over response tokens only."""
    lp = np.asarray(token_logprobs, float)
    m = np.asarray(is_response, float)
    return -(lp * m).sum() / m.sum()

# E1 as an SFT sample: prompt = "<user> Finish: I'm learning and I'm </user> <assistant>",
# response = "enjoying it . <eos>". Log-probs below are illustrative model outputs.
prompt_lp   = [-2.1, -3.0, -1.2, -0.9, -2.5, -0.4, -0.7, -0.3]
response_lp = [-1.6, -0.5, -0.9, -0.2]
lp   = prompt_lp + response_lp
mask = [0] * len(prompt_lp) + [1] * len(response_lp)
print(f"SFT loss, response only: {masked_sft_loss(lp, mask):.3f}")
print(f"SFT loss, all tokens (wrong): {-np.mean(lp):.3f}")

# 2. Bradley-Terry reward-model loss
sigmoid = lambda z: 1 / (1 + math.exp(-z))
def bt_loss(r_chosen, r_rejected):
    return -math.log(sigmoid(r_chosen - r_rejected))

for rc, rr in [(2.0, 0.5), (0.5, 0.5), (0.0, 1.0)]:
    print(f"BT: r_chosen={rc}, r_rejected={rr} -> P(chosen)={sigmoid(rc-rr):.3f}, loss={bt_loss(rc, rr):.3f}")

# 3. DPO loss from sequence log-probs (summed over response tokens)
def dpo_loss(pi_c, pi_r, ref_c, ref_r, beta=0.1):
    margin = beta * ((pi_c - ref_c) - (pi_r - ref_r))
    return -math.log(sigmoid(margin)), margin

# One preference pair: policy starts equal to the reference
ref_c, ref_r = -42.0, -40.0
print(f"DPO at start: loss={dpo_loss(ref_c, ref_r, ref_c, ref_r)[0]:.4f} (= ln 2)")
# After some training: chosen up by 5 nats, rejected down by 5 nats
loss, margin = dpo_loss(-37.0, -45.0, ref_c, ref_r)
print(f"DPO after: implicit reward margin={margin:.2f}, loss={loss:.4f}")

# Gradient direction check by finite differences
def num_grad(f, x, h=1e-5):
    return (f(x + h) - f(x - h)) / (2 * h)
g_chosen   = num_grad(lambda v: dpo_loss(v, ref_r, ref_c, ref_r)[0], ref_c)
g_rejected = num_grad(lambda v: dpo_loss(ref_c, v, ref_c, ref_r)[0], ref_r)
print(f"dLoss/d logp(chosen)={g_chosen:+.4f} (negative: raise chosen), "
      f"dLoss/d logp(rejected)={g_rejected:+.4f} (positive: lower rejected)")

# 4. GRPO group-relative advantages
def grpo_advantages(rewards, eps=1e-8):
    r = np.asarray(rewards, float)
    return (r - r.mean()) / (r.std() + eps)

for rewards in ([1, 0, 0, 1], [1, 0, 0, 0], [1, 1, 1, 1], [0, 0, 0, 0]):
    print(f"GRPO rewards={rewards} -> advantages={np.round(grpo_advantages(rewards), 3).tolist()}")

# 5. pass@k, unbiased estimator (Chen et al. 2021)
def pass_at_k(n, c, k):
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)

for k in (1, 5, 10):
    print(f"pass@{k} with n=20 samples, c=3 correct: {pass_at_k(20, 3, k):.3f}")

# 6. KL-penalised reward as used in RLHF (per sequence)
def kl_penalised(reward, logp_policy, logp_ref, beta=0.05):
    return reward - beta * (logp_policy - logp_ref)
print(f"RLHF reward with KL: {kl_penalised(1.2, -30.0, -38.0):.2f} (raw 1.2, policy drifted 8 nats)")
```

**Output:**

```
SFT loss, response only: 0.800
SFT loss, all tokens (wrong): 1.192
BT: r_chosen=2.0, r_rejected=0.5 -> P(chosen)=0.818, loss=0.201
BT: r_chosen=0.5, r_rejected=0.5 -> P(chosen)=0.500, loss=0.693
BT: r_chosen=0.0, r_rejected=1.0 -> P(chosen)=0.269, loss=1.313
DPO at start: loss=0.6931 (= ln 2)
DPO after: implicit reward margin=1.00, loss=0.3133
dLoss/d logp(chosen)=-0.0500 (negative: raise chosen), dLoss/d logp(rejected)=+0.0500 (positive: lower rejected)
GRPO rewards=[1, 0, 0, 1] -> advantages=[1.0, -1.0, -1.0, 1.0]
GRPO rewards=[1, 0, 0, 0] -> advantages=[1.732, -0.577, -0.577, -0.577]
GRPO rewards=[1, 1, 1, 1] -> advantages=[0.0, 0.0, 0.0, 0.0]
GRPO rewards=[0, 0, 0, 0] -> advantages=[0.0, 0.0, 0.0, 0.0]
pass@1 with n=20 samples, c=3 correct: 0.150
pass@5 with n=20 samples, c=3 correct: 0.601
pass@10 with n=20 samples, c=3 correct: 0.895
RLHF reward with KL: 0.80 (raw 1.2, policy drifted 8 nats)
```

**What to practise writing from memory:** the masked SFT loss (part 1), the Bradley-Terry loss (part 2), the DPO loss (part 3) and GRPO advantages (part 4). Notice in part 4 that a group where every answer gets the same reward produces all-zero advantages: that is why reasoning-RL data is filtered by difficulty.

## B3.15 Explain it aloud: questions and model answers

Answer each out loud in under two minutes. The section with the full answer is in brackets.

### Concept checks

1. **Walk me through how a chat model is built after pretraining.** (B3.1) SFT on curated prompt–response pairs for format; preference tuning with a reward model plus RL, or DPO, for quality; RL with verifiable rewards for reasoning; safety data throughout; often several rounds.
2. **Why mask the prompt in the SFT loss?** (B3.2) The model should learn to produce answers, not user turns. Counting prompt tokens also dilutes the signal (0.80 vs 1.19 in the E1 example).
3. **What does the KL penalty do?** (B3.5) Keeps the policy near the SFT reference, where the reward model is reliable; preserves fluency; limits reward hacking. Too small and the policy hacks the RM, too large and it barely changes.
4. **DPO vs PPO?** (B3.6, B3.7) DPO is offline, needs only pairs plus a frozen reference, and is simple and cheap; PPO is online, needs a reward and value model, and is more general but memory-hungry and fiddly. DPO can over-fit and favour length; PPO can hack the RM.
5. **How is GRPO different from PPO?** (B3.9) No value model: the baseline is the mean reward of a group of answers to the same prompt, normalised by their std. KL goes into the loss. Natural for 0/1 verifier rewards; costs more generation.
6. **What is reward hacking and how do you detect it?** (B3.8) Optimising the proxy instead of the goal. Track reward, KL and length together against an evaluation the policy never trains on, and read samples.

### Applied and judgment questions

7. **You have 20k chosen/rejected pairs and one 8-GPU node. What do you run?** (B3.7, B3.12) SFT if needed, then DPO with β ≈ 0.1 and a very low learning rate; monitor held-out pair accuracy, chosen and rejected log-probs and length; then iterate with on-policy pairs judged by an RM or LLM judge.
8. **You want a small model that does maths well.** (B3.9, B3.10) If a strong reasoning teacher is available, distil it (SFT on verified teacher solutions, then on-policy distillation); otherwise RLVR with GRPO on problems filtered to mixed difficulty, with DAPO-style fixes.
9. **After RLHF, answers got longer and win rates rose, but users complain. What happened?** (B3.8, B3.13) Length hacking by the RM or judge. Check length-controlled win rates; rebalance pair lengths; add a length penalty or length-normalised objective; retrain the RM.
10. **Your safety training made the model refuse "how do I kill a Python process". Fix it.** (B3.11) Over-refusal: add helpful answers to borderline-but-safe prompts to SFT and preference data; measure over-refusal next to harmful compliance; balance safety and helpfulness rewards.
11. **Why did DeepSeek distil R1 into small models instead of running RL on them?** (B3.9) On Qwen-32B, distillation reached 72.6% AIME pass@1 against 47.0% for RL from the base model, at far lower cost.
12. **Can SFT teach the model our company's facts?** (B3.2) Poorly: unknown facts are learned slowly and raise hallucination. Use retrieval (Block 6) or continued pretraining (Block 2), and use SFT for format and behaviour.

### Quick research-literacy checks

- *What is RLAIF?* Preference labels from an AI judge guided by principles (Constitutional AI).
- *ORM vs PRM?* Outcome reward models score the answer; process reward models score each step.
- *On-policy vs off-policy distillation?* Student's own samples graded per token by the teacher, vs SFT on teacher outputs.
- *Does RL create new reasoning abilities?* Debated: pass@k studies suggest it mostly sharpens what the base model can already sample.

## B3.16 One-page cheat sheet

```
PIPELINE    base → SFT → preference tuning (RM + RL, or DPO) → reasoning RL (RLVR); repeat in rounds
SFT         next-token loss on response tokens only; chat template; small, diverse, high quality (LIMA: 1k)
            poor at adding facts: unknown facts learned slowly, raise hallucination → use RAG / continued PT
RM          LLM + scalar head; Bradley-Terry: loss = −log σ(r_chosen − r_rejected); usually 1 epoch
            ORM scores the answer; PRM scores each step; verifier checks exactly; LLM judge is flexible
OBJECTIVE   maximise E[reward] − β·KL(π ‖ π_ref); advantage = reward − baseline
PPO         4 models (policy, value trained; RM, reference frozen); clipped ratio, ε ≈ 0.2; GAE
            ~36 bytes/param for a 7B policy (computed); PPO-ptx reduces the alignment tax
DPO         loss = −log σ(β[(logπ−logπ_ref)(chosen) − (logπ−logπ_ref)(rejected)]); β ≈ 0.1; very low LR
            no RM, no RL loop, no generation; offline; can over-fit and favour length
            IPO: squared loss; KTO: thumbs up/down; SimPO: no reference, length-normalised; ORPO: SFT + odds ratio
HACKING     Goodhart; gold reward rises then falls with √KL (Gao); watch reward + KL + length + held-out eval
RLVR/GRPO   reward = program check; A_i = (r_i − mean)/std over G samples; no value model
            all-same group → zero signal → filter difficulty; DAPO: clip-higher, dynamic sampling,
            token-level loss, over-long shaping; Dr. GRPO drops length and std normalisation
R1          R1-Zero: RL only, AIME 15.6% → 71.0% (v1; 77.9% in revised paper); R1: cold-start SFT → RL → ~800k RS-SFT → RL
            distil > RL for small models (Qwen-32B: 72.6% vs 47.0%)
DISTIL      off-policy: SFT on teacher text (exposure bias); on-policy: student samples, teacher per-token
            reverse KL (Qwen3: 74.4% vs RL 67.6% AIME'24, 1,800 vs 17,920 GPU hours)
SAFETY      HHH; CAI = self-critique SFT + RLAIF; red-team → data; jailbreaks: role-play, obfuscation,
            many-shot, adversarial suffix, injection; always measure over-refusal too
EVAL        IFEval; AlpacaEval LC / Arena-Hard / Arena; pass@1 + pass@k; RewardBench; safety; forgetting
```

**Five things to know cold:** the KL anchor · what DPO removes · GRPO's group baseline · reward hacking signs · mask the prompt in SFT.

## B3.17 Self-check quiz

Try each before reading the answer key.

1. A reward model scores the chosen answer 1.0 and the rejected answer 3.0. What probability does it give the human's choice, and what is the loss?
2. With β = 0.1, training raises the chosen answer's log-probability by 2 nats and lowers the rejected one's by 3 nats, relative to the reference. What are the DPO margin and loss?
3. GRPO samples 8 answers; 2 are correct (reward 1) and 6 wrong (reward 0). What advantages do they get?
4. In the same setup, all 8 answers are correct. What does the model learn from this prompt, and what should the data pipeline do?
5. A model solves 4 of 10 samples of a problem. What are pass@1 and pass@3?
6. How many bytes per parameter of model state does training a 7B policy need with GRPO (policy plus frozen reference, no value model), compared with PPO's four models?
7. Name two things DPO removes from PPO-based RLHF, and two it keeps.
8. Your PPO run shows reward climbing, KL climbing fast, and answers getting longer. What's happening and what do you do?
9. Why might fine-tuning on a dataset of your company's internal facts make the model hallucinate more?
10. What two problems did DeepSeek-R1-Zero have, and how did R1 fix them?
11. When would you choose KTO over DPO?
12. What does on-policy distillation fix that SFT on teacher outputs doesn't?

### Answer key

1. P = σ(1.0 − 3.0) = σ(−2) ≈ **0.119**; loss = −log 0.119 ≈ **2.127**. The RM ranks the pair the wrong way round, so the loss is large.
2. Margin = 0.1 × (2 + 3) = **0.5**; loss = −log σ(0.5) ≈ **0.474** (down from ln 2 = 0.693 at the start).
3. Mean 0.25, std 0.433, so correct answers get **+1.732** and wrong ones **−0.577**.
4. **Nothing:** all advantages are zero. Filter out prompts the model always (or never) solves, as DAPO's dynamic sampling does.
5. pass@1 = 4/10 = **0.40**; pass@3 = 1 − C(6,3)/C(10,3) = 1 − 20/120 ≈ **0.833**.
6. GRPO: 16 (trained policy) + 2 (frozen reference) = **18 bytes/param, about 126 GB** for 7B. PPO: 2 × 16 + 2 × 2 = **36 bytes/param, about 252 GB**. Activations and generation memory come on top of both.
7. **Removes:** the separate reward model and the RL loop (no generation during training). **Keeps:** the frozen reference model and preference pairs (with β acting as the KL strength).
8. **Reward hacking** (likely length). Check a held-out human or judge evaluation and length-controlled win rate; raise β or stop earlier; rebalance length in the RM's data; retrain the RM on fresh samples.
9. Fine-tuning examples with facts the model doesn't already know are learned slowly, and learning them correlates with more hallucination (Gekhman et al. 2024). Use retrieval or continued pretraining for knowledge.
10. **Poor readability and language mixing.** R1 added a cold-start SFT on readable long-CoT data, a language-consistency reward, rejection-sampling SFT and a final RL stage for general use.
11. When you have only **single thumbs-up or thumbs-down labels**, not pairs.
12. **Exposure bias:** the student trains on its own samples, so it learns to recover from its own mistakes, with a dense per-token signal from the teacher.

## Sources

Numbers marked "computed" come from the B3.14 script. Everything else is from these papers and pages.

**Course material**

- [Stanford CS336](https://cs336.stanford.edu/) (lectures 15–16: SFT, RLHF, RLVR); [Stanford CME295](https://cme295.stanford.edu/syllabus/) (lectures 3–4); [IIT Delhi LLM course lectures](https://lcs2-iitd.github.io/ELL881-AIL821-2401/lectures/) (12.2–13.3, 19)

**Pipelines and SFT**

- [Ouyang et al. 2022, InstructGPT](https://arxiv.org/abs/2203.02155)
- [Zhou et al. 2023, LIMA](https://arxiv.org/abs/2305.11206)
- [Wei et al. 2021, FLAN](https://arxiv.org/abs/2109.01652); [Wang et al. 2022, Self-Instruct](https://arxiv.org/abs/2212.10560)
- [Gekhman et al. 2024, Does Fine-Tuning LLMs on New Knowledge Encourage Hallucinations?](https://arxiv.org/abs/2405.05904)
- [Touvron et al. 2023, Llama 2](https://arxiv.org/abs/2307.09288); [Llama 3 Team 2024](https://arxiv.org/abs/2407.21783) (post-training rounds, rejection sampling, DPO)
- [Lambert et al. 2024, Tulu 3](https://arxiv.org/abs/2411.15124) (SFT, DPO, RLVR, decontamination, dev vs unseen evals)

**Reward models and RL**

- [Christiano et al. 2017](https://arxiv.org/abs/1706.03741); [Stiennon et al. 2020](https://arxiv.org/abs/2009.01325)
- [Schulman et al. 2017, PPO](https://arxiv.org/abs/1707.06347)
- [Ahmadian et al. 2024, Back to Basics (RLOO)](https://arxiv.org/abs/2402.14740)
- [Lightman et al. 2023, Let's Verify Step by Step](https://arxiv.org/abs/2305.20050)
- [Gao et al. 2022, Scaling Laws for Reward Model Overoptimization](https://arxiv.org/abs/2210.10760)

**Direct preference methods**

- [Rafailov et al. 2023, DPO](https://arxiv.org/abs/2305.18290)
- [Azar et al. 2023, IPO](https://arxiv.org/abs/2310.12036); [Ethayarajh et al. 2024, KTO](https://arxiv.org/abs/2402.01306); [Meng et al. 2024, SimPO](https://arxiv.org/abs/2405.14734); [Hong et al. 2024, ORPO](https://arxiv.org/abs/2403.07691)
- [Tunstall et al. 2023, Zephyr](https://arxiv.org/abs/2310.16944)

**Reasoning**

- [Wei et al. 2022, Chain-of-Thought Prompting](https://arxiv.org/abs/2201.11903); [Wang et al. 2022, Self-Consistency](https://arxiv.org/abs/2203.11171)
- [Snell et al. 2024, Scaling LLM Test-Time Compute Optimally](https://arxiv.org/abs/2408.03314)
- [OpenAI 2024, Learning to Reason with LLMs (o1)](https://openai.com/index/learning-to-reason-with-llms/)
- [Shao et al. 2024, DeepSeekMath (GRPO)](https://arxiv.org/abs/2402.03300)
- [DeepSeek-AI 2025, DeepSeek-R1](https://arxiv.org/abs/2501.12948)
- [Yu et al. 2025, DAPO](https://arxiv.org/abs/2503.14476); [Liu et al. 2025, Understanding R1-Zero-Like Training (Dr. GRPO)](https://arxiv.org/abs/2503.20783)
- [Yue et al. 2025, Does RL Really Incentivize Reasoning Capacity Beyond the Base Model?](https://arxiv.org/abs/2504.13837)

**Distillation**

- [Agarwal et al. 2024, On-Policy Distillation of Language Models (GKD)](https://arxiv.org/abs/2306.13649)
- [Thinking Machines 2025, On-Policy Distillation](https://thinkingmachines.ai/blog/on-policy-distillation/)

**Safety**

- [Bai et al. 2022, Constitutional AI](https://arxiv.org/abs/2212.08073); [Bai et al. 2022, Training a Helpful and Harmless Assistant with RLHF](https://arxiv.org/abs/2204.05862)
- [Zou et al. 2023, Universal and Transferable Adversarial Attacks (GCG)](https://arxiv.org/abs/2307.15043)
- [Anthropic 2024, Many-shot Jailbreaking](https://www.anthropic.com/research/many-shot-jailbreaking)
- [Röttger et al. 2023, XSTest](https://arxiv.org/abs/2308.01263); [Inan et al. 2023, Llama Guard](https://arxiv.org/abs/2312.06674)

**Evaluation**

- [Zhou et al. 2023, IFEval](https://arxiv.org/abs/2311.07911); [Zheng et al. 2023, MT-Bench and Chatbot Arena](https://arxiv.org/abs/2306.05685)
- [Dubois et al. 2024, Length-Controlled AlpacaEval](https://arxiv.org/abs/2404.04475)
- [Lambert et al. 2024, RewardBench](https://arxiv.org/abs/2403.13787)
- [Chen et al. 2021, Codex and pass@k](https://arxiv.org/abs/2107.03374)
