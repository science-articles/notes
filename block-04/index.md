---
layout: default
title: "Block 4: Fine-tuning, PEFT, Quantization and Prompting"
---

# Block 4 Notes: Fine-tuning, PEFT, Quantization and Prompting

[← All notes](../) · [PDF](../pdfs/block-04-finetuning-peft-quantization.pdf)


## How to use these notes

Block 4 answers one question: **you have a capable model and a specific job — should you prompt it, retrieve for it, or train it, and if you train it, how do you do that cheaply and safely?** After this block you should be able to:

- choose between prompting, RAG and fine-tuning, and defend the choice;
- use prompting techniques well, and know their limits;
- explain LoRA's math, its memory savings and which layers to adapt;
- explain quantization (int8, int4, NF4), QLoRA, GPTQ and AWQ, and pick a format;
- explain pruning and distillation;
- plan a fine-tuning project end to end, using entity extraction as the worked case.

**Reading order (about 5 hours):**

1. B4.1–B4.2: the decision, and prompting. About 50 minutes.
2. B4.3–B4.5: fine-tuning cost, the PEFT family, LoRA. About 70 minutes.
3. B4.6–B4.8: quantization, QLoRA and PTQ, pruning and distillation. About 70 minutes.
4. B4.9–B4.11: entity extraction, the playbook, risks. About 60 minutes.
5. Code, the explain-it-aloud questions, cheat sheet, quiz. About 50 minutes.

**Must get right:**

- LoRA: W′ = W + (α/r)·B·A, B initialised to zero, trainable parameters r·(d\_in + d\_out) per matrix, merge for zero added latency
- Which layers to adapt: the original paper used W\_Q and W\_V; QLoRA found all linear layers are needed to match full fine-tuning
- Why QLoRA saves memory: a frozen 4-bit (NF4) base, bf16 adapters, double quantization, paged optimizers
- When to prompt vs RAG vs fine-tune: knowledge that changes → RAG; behaviour, format, style → fine-tune; latency and cost → a smaller fine-tuned model
- Absmax vs zero-point quantization, and why outliers force small blocks

**Coverage check (done before writing).** The outline was compared against IIT Delhi lectures 14.1–14.2 (PEFT; quantization, pruning, distillation), the NPTEL LLM course week 8 (prompting) and week 11 (parameter-efficient adaptation), the IIT Madras course's fine-tuning part (prompt tuning, multi-task fine-tuning, PEFT), Stanford CME295 lecture 3 (LoRA), and the Block 4 topic list including its frozen additions (prompting, compression, entity extraction).

**Where this block sits:**

- **Builds on Block 1:** which matrices exist (W\_Q, W\_K, W\_V, W\_O, the FFN) and their shapes.
- **Builds on Block 2:** 16 bytes per parameter, bf16, and in-context learning.
- **Builds on Block 3:** SFT is the usual job fine-tuning does; distillation and chain-of-thought training.
- **Feeds Block 5:** quantization for serving, and multi-LoRA serving.
- **Feeds Block 6:** RAG, the other side of the decision; fine-tuned embedders.
- **Feeds Block 7:** structured outputs and fine-tuned tool-callers.

**Running examples:**

- **E2 (TinyLM, 33.0M parameters):** LoRA r = 8 on W\_Q and W\_V (B4.5).
- **A 7B model (Llama-2-7B shape):** memory for full fine-tuning, LoRA and QLoRA (B4.3, B4.7).
- **X1:** an invoice sentence for entity extraction (B4.9).

## B4.1 Prompt, RAG or fine-tune? The decision

The cheapest fix that meets the bar wins. Prompting costs nothing to try; RAG adds infrastructure but keeps knowledge fresh; fine-tuning costs data and GPU time but changes behaviour, format and cost per call in ways a prompt can't.

![prompt, RAG or fine-tune](images/01-prompt-rag-finetune.png)

|  | Prompting | RAG | Fine-tuning |
| --- | --- | --- | --- |
| Fixes | Task framing, format (mostly) | Missing, private or changing knowledge; citations | Behaviour, style, strict formats, narrow skills, smaller/cheaper models |
| Doesn't fix | Knowledge the model lacks | Behaviour and format; reasoning skill | Fresh knowledge (it goes stale; SFT learns new facts poorly, Block 3) |
| Cost to change | Minutes | Re-index documents | Re-train (hours to days) |
| Latency per call | Long prompts cost tokens | Retrieval step + longer context | Shortest prompts; can use a smaller model |
| Data needed | A few examples | A document corpus | Hundreds to tens of thousands of examples |

**Three realistic combinations:**

- **Prompt + RAG:** most question-answering over company documents.
- **Fine-tune + RAG:** a model fine-tuned to use retrieved context well and answer in your format.
- **Fine-tune to replace a long prompt:** if every call carries a 2,000-token instruction block and examples, fine-tuning those in removes them from every request.

**One-line summary:** *"I'd start with prompting and an evaluation set. If the gap is knowledge, especially changing or private knowledge, RAG. If it's behaviour, format, style or a narrow skill — or cost and latency — fine-tune, usually with LoRA, and often combined with RAG."*

## B4.2 Prompting and in-context learning techniques

Prompting steers a frozen model through its context window. It relies on in-context learning, which pretraining produces (Block 2), and on instruction-following, which post-training adds (Block 3). It is the first thing to try, and the baseline every fine-tune must beat.

### The techniques that matter

| Technique | What you do | Evidence | When it helps |
| --- | --- | --- | --- |
| Zero-shot instruction | Describe the task clearly, with constraints and the output format | — | Instruction-tuned models, simple tasks |
| Few-shot (in-context examples) | Include k worked input→output examples | GPT-3 (Block 2) | Unusual formats, label sets, edge cases |
| Chain-of-thought (CoT) | Show or request step-by-step reasoning before the answer | Wei et al. 2022 | Multi-step maths and logic, mainly in large models |
| Zero-shot CoT | Add "Let's think step by step" | Kojima et al. 2022: MultiArith 17.7% → 78.7%, GSM8K 10.4% → 40.7% (text-davinci-002) | Same, without writing examples |
| Self-consistency | Sample several reasoning paths at temperature > 0, majority-vote the final answer | Wang et al. 2022 | Tasks with one checkable answer |
| Decomposition | Split into sub-questions or a pipeline of prompts | — | Long, multi-part tasks |
| Structured output | Specify a JSON schema; use constrained decoding | — | Extraction, tool calls (B4.9, Block 7) |

**Self-consistency, computed (B4.12):** five sampled answers "12, 12, 9, 12, 15" give the majority answer **12** with 3 votes. It costs 5× the tokens.

**Reasoning models change the advice:** models trained to think (Block 3, B3.9) already produce long chains of thought. Hand-written CoT exemplars matter less for them, and over-constraining their reasoning can hurt; give a clear goal and output format instead.

### Prompt sensitivity: why you need an evaluation set

- Sclar et al. (2024) found differences of up to **76 accuracy points** from meaning-preserving formatting changes (separators, spacing, casing) with LLaMA-2-13B in few-shot settings, and about 10 points on average across 50+ tasks.
- The sensitivity didn't go away with more examples, bigger models or instruction tuning, and the best format for one model wasn't the best for another.
- **So:** evaluate a prompt on a fixed test set, try several phrasings and formats, and report a range, not a single number. Compare models with each one's best prompt.

### Few-shot example design (practical rules)

1. **Cover the label space and edge cases**, not only easy examples.
2. **Match the real input distribution:** length, language, noise.
3. **Keep formats identical** across examples; the model copies format exactly.
4. **Order matters:** models are sensitive to example order and recency; shuffle when evaluating.
5. **Retrieve examples dynamically** (nearest neighbours of the input) when the task varies widely — this is RAG over examples.

### Structured output and constrained decoding

- **Instruction only:** "Respond in JSON with keys ..." usually works with strong models, but can fail at scale (missing brackets, extra prose).
- **Constrained decoding:** at each step, mask the logits of tokens that would break a grammar or JSON schema, so the output is always valid. Libraries and serving engines implement this (Block 5); many APIs offer a "structured outputs" mode.
- **Validate anyway:** parse, check types and allowed values, and retry or repair on failure.

### Where prompting runs out

- **Format reliability** at millions of calls a day.
- **Long instruction blocks** paid for on every call (cost and latency).
- **Behaviour the model resists** (house style, domain conventions) or skills it lacks.

These are the signals to fine-tune (B4.3 onward).

**One-line summary:** *"Few-shot examples teach format and labels; chain-of-thought and self-consistency help multi-step reasoning; constrained decoding guarantees valid JSON. But prompts are fragile — formatting alone moved accuracy by up to 76 points in one study — so I always measure on a fixed evaluation set and try several formats."*

## B4.3 What full fine-tuning costs

Full fine-tuning updates every weight, so it pays the same 16 bytes per parameter as pretraining (Block 2, B2.9): bf16 weights and gradients plus fp32 master weights and two Adam moments. Parameter-efficient methods freeze the base and train a tiny add-on, which removes almost all gradient and optimizer memory.

![7B training memory: full vs LoRA vs QLoRA](images/02-finetuning-memory.png)

**The arithmetic (computed, 6.74B parameters):**

```
Full fine-tuning:  16 B × 6.74B                          ≈ 107.8 GB
LoRA:              2 B × 6.74B (frozen bf16) + 16 B × 40.0M  ≈ 14.1 GB
QLoRA:             (4 + 0.127)/8 B × 6.74B (NF4) + 16 B × 40.0M ≈ 4.1 GB
```

- **Where LoRA saves:** no gradients or optimizer state for the 6.74B frozen weights. The 40.0M adapter parameters (r = 16, all linear layers; B4.5) cost only about 0.64 GB in full training state.
- **Where QLoRA saves more:** the frozen weights are stored in 4 bits (B4.6–B4.7).
- **What none of these shrink:** activations, which grow with batch × sequence length. Gradient checkpointing and FlashAttention (Block 2) handle those.

**Other costs of full fine-tuning:**

- **Storage and serving:** every task produces a full copy of the model (about 13.5 GB in bf16 for 7B). LoRA produces an adapter of tens of megabytes.
- **Forgetting:** updating every weight moves the model further from its base, so general skills drop more (B4.11).

**When full fine-tuning is still the right call:** large, high-quality datasets that teach a genuinely new domain or skill (code, a new language), where LoRA has been shown to fall short (B4.5), and you have the hardware.

**One-line summary:** *"Full fine-tuning a 7B model needs about 108 GB of model state at 16 bytes per parameter. LoRA freezes the base, cutting that to about 14 GB; QLoRA also stores the base in 4 bits, about 4 GB. Activations come on top in every case."*

## B4.4 The PEFT family

Parameter-efficient fine-tuning (PEFT) freezes the pretrained weights and trains a small number of new or selected parameters. One frozen base can then serve many tasks, each with a small add-on.

![the PEFT family](images/03-peft-family.png)

| Method | What is trained | Published result | Trade-off |
| --- | --- | --- | --- |
| Adapters (Houlsby et al. 2019) | Small bottleneck MLPs inserted after attention and FFN | Within 0.4% of full fine-tuning on GLUE, adding 3.6% parameters per task | Extra layers in series add inference latency |
| Prefix tuning (Li & Liang 2021) | Learned key/value vectors prepended in every layer | Competitive on generation tasks with about 0.1% of parameters | Uses up context; harder to optimise |
| Prompt tuning (Lester et al. 2021) | Learned embeddings prepended to the input only | Matches full model tuning once models reach billions of parameters (T5) | Weak at small scale |
| LoRA (Hu et al. 2021) | Low-rank matrices B·A added beside chosen weight matrices | Up to 10,000× fewer trainable parameters and 3× less GPU memory than full fine-tuning of GPT-3 175B, with no added inference latency | Rank limits how much it can learn (B4.5) |
| BitFit, IA3 | Only biases (BitFit) or learned activation-scaling vectors (IA3) | Very few parameters | Less capacity than LoRA |

**Why LoRA became the default:**

1. **No inference cost:** B·A can be merged into W after training.
2. **No context cost:** unlike prompt and prefix tuning, it doesn't consume sequence length.
3. **Works at every scale,** and is simple to apply to any linear layer.
4. **Swappable:** many adapters can share one base model in serving (B4.10).

**One-line summary:** *"PEFT freezes the base and trains a small add-on: adapters add bottleneck layers (latency), prefix and prompt tuning add learned vectors to the context (context cost), and LoRA adds a low-rank update beside the weights that can be merged away — which is why it's the default."*

## B4.5 LoRA in depth

LoRA's bet is that the *change* fine-tuning makes to a weight matrix has low rank, so it can be written as the product of two thin matrices.

### The math

```
W′ = W + ΔW = W + (α/r) · B · A        W: d_out × d_in (frozen)   B: d_out × r   A: r × d_in   r ≪ d
h  = W·x + (α/r) · B·(A·x)
trainable parameters per matrix = r · (d_in + d_out)
```

![LoRA on one weight matrix](images/04-lora.png)

- **Initialisation:** A is random Gaussian and B is zero, so B·A = 0 and training starts exactly at the pretrained model (checked in B4.12).
- **Scaling α/r:** keeps the update's size roughly stable when you change r, so you don't retune the learning rate. The original authors set α to the first r they tried and didn't tune it.
- **Merging:** after training, add (α/r)·B·A into W. The merged layer has the same shape and gives the same outputs (checked in B4.12), so inference costs nothing extra. Keep adapters unmerged when you want to swap them per request (B4.10).

### Worked examples (computed in B4.12)

| Model | Target matrices | r | Trainable LoRA parameters | Share of model |
| --- | --- | --- | --- | --- |
| E2 TinyLM (33.0M) | W\_Q (512×512) and W\_V (128×512, GQA) in 6 layers | 8 | 79,872 | 0.242% |
| 7B (Llama-2 shape) | All linear: q, k, v, o, gate, up, down in 32 layers | 16 | 39,976,960 | 0.59% |

For GPT-3 175B, the LoRA paper (r = 4, W\_Q and W\_V only) cut the checkpoint from 350 GB to 35 MB and training memory from about 1.2 TB to 350 GB, and trained about 25% faster than full fine-tuning.

### Why low rank works

- **Fine-tuning has a low intrinsic dimension:** Aghajanyan et al. (2021) tuned RoBERTa to 90% of full fine-tuning performance on MRPC by optimising only about 200 parameters projected back into the full space. Larger, better-pretrained models had lower intrinsic dimension.
- **The LoRA paper itself** found very small ranks (r of 1 or 2) enough for GPT-3 175B, whose full rank is 12,288.

### Which layers, and how big a rank

- **Original paper:** W\_Q and W\_V only, MLP frozen.
- **QLoRA's finding:** LoRA on *all linear layers* was required to match full fine-tuning; adapting only W\_Q and W\_V did not. This is now the usual default.
- **Rank:** 8–64 is common practice; QLoRA's chatbot runs used r = 64, α = 16 on all linear layers. Higher rank adds capacity; the layer choice usually matters more than the rank.

### Its limit: LoRA learns less and forgets less

Biderman et al. (2024) compared LoRA with full fine-tuning of Llama-2-7B on code and maths:

- **Learns less:** with common low-rank settings LoRA substantially underperformed full fine-tuning, especially on code (maths closed more of the gap), and needed longer training.
- **Forgets less:** LoRA preserved performance outside the target domain better than full fine-tuning, and regularised more strongly than dropout or weight decay.
- **Why:** full fine-tuning learned weight changes with 10–100× higher rank than typical LoRA settings.

**Practical reading:** LoRA is ideal for adapting behaviour, format and narrow skills; for teaching a large new domain from a big dataset, full fine-tuning (or high-rank LoRA on all layers) may be needed.

### Variants worth one line each

- **QLoRA:** LoRA on a 4-bit frozen base (B4.7).
- **DoRA:** splits each weight into magnitude and direction and applies LoRA to the direction.
- **rsLoRA:** scales by α/√r instead of α/r, which keeps high ranks stable.
- **LoRA+:** uses a larger learning rate for B than for A.

**One-line summary:** *"LoRA freezes W and learns ΔW = (α/r)·B·A with B starting at zero, so training starts at the pretrained model; it trains r·(d\_in + d\_out) parameters per matrix and merges back with no inference cost. It works because fine-tuning updates have low intrinsic rank. Apply it to all linear layers; and remember it learns less but forgets less than full fine-tuning."*

## B4.6 Quantization basics

Quantization stores numbers with fewer bits: weights (and sometimes activations and the KV cache) in int8, int4 or fp8 instead of bf16. It cuts memory and memory traffic, which matters most for decoding, where speed is limited by reading weights (Block 2, B2.9a; Block 5).

### Two basic schemes (computed in B4.12 on an 8-value vector)

```
Absmax (symmetric):    scale = 127 / max|x|            q = round(x · scale)          x ≈ q / scale
Zero-point (asymmetric): scale = 255 / (max x − min x)   zero = round(−min x · scale)   q = round(x · scale) + zero
```

- **Absmax:** v = \[1.2, −0.5, −4.3, 1.2, −3.1, 0.8, 2.4, 5.4\] gives scale 23.52 and q = \[28, −12, −101, 28, −73, 19, 56, 127\]; dequantised, 1.2 comes back as 1.191.
- **Zero-point:** uses the full 0–255 range even when values are skewed; here zero = 113 and 1.2 comes back as 1.217.
- **Trade-off:** absmax is simpler and cheaper to compute with; zero-point wastes fewer levels on skewed data (activations after ReLU, for example).

### Granularity, and why outliers force small blocks

One scale for a whole tensor is set by its largest value. A single outlier stretches the scale, and every normal value gets crushed into a few levels.

| Granularity | One scale per | Typical use |
| --- | --- | --- |
| Per-tensor | Whole matrix | Simple int8 |
| Per-channel (vector-wise) | Each row or column | LLM.int8, most weight quantization |
| Per-group / block-wise | Every 64–128 consecutive weights | int4 (GPTQ, AWQ use groups of 128 commonly), NF4 (blocks of 64) |

**Computed (B4.12):** 4,096 normal weights plus one outlier of 40, quantised to 4 bits. Per-tensor, the other weights' RMS error is **0.990** — about as large as the weights themselves. With one scale per block of 64, it falls to **0.163**.

**Outliers are real in LLMs:** Dettmers et al. (LLM.int8, 2022) found large-magnitude outlier features that emerge in all layers from about 6.7B parameters. They occupy only about 0.1% of feature dimensions but break naive int8. LLM.int8 keeps those dimensions in 16-bit and multiplies the remaining 99.9% in int8, preserving 16-bit accuracy up to 175B.

### NF4: levels shaped like the weights

![uniform int4 vs NF4-style levels](images/05-nf4-levels.png)

- **The idea (QLoRA):** pretrained weights are roughly normally distributed, so place the 16 levels at quantiles of a normal distribution, scaled to \[−1, 1\]. Each level then covers an equal share of weights; the paper calls this information-theoretically optimal for normal data. NF4 is also built so that zero is represented exactly.
- **Computed (B4.12):** on 20,000 normal weights, normal-quantile levels give RMS error **0.112** against **0.154** for evenly spaced levels. (B4.12 uses a simplified NF4-style construction; the real NF4 differs slightly in how it places zero.)

### The formats you'll meet

| Format | Bits per weight | Where it's used |
| --- | --- | --- |
| bf16 / fp16 | 16 | Training and default serving |
| int8 (LLM.int8, weight-only int8) | 8 | Halves memory; little quality loss |
| fp8 (E4M3) | 8 | Weights and activations on Hopper-class GPUs (Block 2) |
| int4 groups (GPTQ, AWQ) | about 4.1–4.25 with group scales | Weight-only serving of large models (B4.7) |
| NF4 + double quantization | about 4.13 | QLoRA's frozen base |
| GGUF k-quants | about 2–8 | CPU and laptop inference with llama.cpp |

**One-line summary:** *"Absmax scales by the largest magnitude; zero-point adds an offset to use the full range. A single outlier ruins per-tensor scales, and LLMs have systematic outlier features from about 6.7B, so we quantise in small groups or keep outlier dimensions in 16-bit. NF4 places levels at normal quantiles because that's how weights are distributed."*

## B4.7 QLoRA, and post-training quantization (GPTQ, AWQ)

Two different jobs use quantization: **QLoRA** quantizes a frozen base so you can *train* adapters on small hardware; **post-training quantization (PTQ)** methods like GPTQ and AWQ quantize a finished model so you can *serve* it cheaply.

### QLoRA (Dettmers et al. 2023)

**Headline:** fine-tuning a 65B model on a single 48 GB GPU, where regular 16-bit fine-tuning needs more than 780 GB. Their Guanaco model reached 99.3% of ChatGPT's level on the Vicuna benchmark after 24 hours on one GPU.

**The four pieces:**

1. **4-bit NormalFloat (NF4) frozen base,** in blocks of 64 weights (B4.6). Weights are dequantised to bf16 on the fly for each matrix multiply; gradients flow through them into the adapters.
2. **bf16 LoRA adapters** on all linear layers — the paper found this necessary to match full fine-tuning.
3. **Double quantization:** the per-block scales are themselves quantised (to 8 bits, in blocks of 256). That cuts their overhead from 0.5 to about 0.127 bits per parameter — about 3 GB saved on a 65B model.
4. **Paged optimizers:** optimizer state spills to CPU memory during memory spikes (long sequences) instead of crashing.

**A finding about data, not bits:** QLoRA's 9k-example OASST1 set beat a 450k-example subsample of FLAN v2 for chatbot quality; the authors concluded data quality matters far more than size.

**Costs:** dequantising every forward and backward pass makes QLoRA slower per step than LoRA on a bf16 base. Use it when memory, not time, is the constraint. After training, either keep the base in 4 bits with the adapter, or merge the adapter into a bf16 copy and re-quantize for serving.

### GPTQ (Frantar et al. 2022)

- **What:** one-shot, weight-only quantization to 3 or 4 bits using approximate second-order (Hessian) information. Each weight's rounding error is compensated by adjusting the weights not yet quantised, using a small calibration set.
- **Scale:** quantised OPT-175B and BLOOM-176B in about four GPU hours, with minimal increase in perplexity, and ran OPT-175B on a single A100.

### AWQ (Lin et al. 2023)

- **Observation:** weights are not equally important; protecting about 1% of salient weights greatly reduces quantization error.
- **The twist:** salient channels are found from the *activations* (large input activations), not from weight sizes.
- **How:** instead of keeping those weights in higher precision (slow on hardware), AWQ scales salient channels up before quantising and folds the inverse scale into the input, so all weights stay 4-bit. No backpropagation or reconstruction, so it generalises well; it is widely supported in serving engines.

### Choosing a quantization (more in B4.10 and Block 5)

| Goal | Usual choice |
| --- | --- |
| Fine-tune a large model on one GPU | QLoRA (NF4 base + LoRA) |
| Serve on fewer GPUs, keep quality | 8-bit weights, or 4-bit AWQ/GPTQ with groups of 128 |
| Faster large-batch serving on new GPUs | fp8 weights and activations |
| Laptop or CPU | GGUF quants with llama.cpp |
| Long contexts | Also quantise the KV cache (Block 5) |

**Always measure on your own task evaluation,** not just perplexity: small perplexity changes can hide large drops on maths, code or long-context tasks.

**One-line summary:** *"QLoRA freezes the base in 4-bit NF4 with double-quantised scales, trains bf16 LoRA adapters on all linear layers, and pages optimizer state — enough to fine-tune 65B on one 48 GB GPU. For serving, GPTQ quantises weights to 3–4 bits using second-order error compensation, and AWQ protects the \~1% of weights with large activations by rescaling channels."*

## B4.8 Pruning and distillation

Quantization shrinks each weight; pruning removes weights; distillation trains a smaller model to imitate a larger one. They are complementary, and the strongest small models often combine pruning with distillation.

### Pruning

| Kind | What is removed | Speed-up in practice |
| --- | --- | --- |
| Unstructured | Individual weights anywhere | Little on GPUs without sparse kernels; saves memory if stored sparse |
| Semi-structured (2:4) | 2 of every 4 consecutive weights | Supported by sparse tensor cores on recent NVIDIA GPUs |
| Structured | Whole heads, neurons, channels or layers | Real speed-up on any hardware; usually needs retraining |

**Methods to know:**

- **Magnitude pruning:** drop the smallest weights. A classic baseline that the Wanda authors found fails badly on LLMs even at modest sparsity.
- **SparseGPT (Frantar & Alistarh 2023):** one-shot pruning framed as layer-wise sparse regression, with weight updates to compensate. It pruned OPT-175B and BLOOM-176B to 50–60% unstructured sparsity in under 4.5 hours with minimal accuracy loss, and also supports 2:4 patterns. Larger models proved more compressible.
- **Wanda (Sun et al. 2023):** score each weight by |weight| × the norm of its input activation, compare within each output, and drop the lowest — no retraining or weight update. Motivated by the outlier features of B4.6, it beat magnitude pruning and was competitive with SparseGPT.

### Distillation (recap from Block 3, B3.10)

- **Logit (token-level) distillation:** the student matches the teacher's full next-token distribution (forward KL) on training text. Needs the teacher's logits and a shared tokenizer.
- **Sequence-level distillation:** SFT on the teacher's generated outputs; works across tokenizers and through APIs (check terms of use).
- **On-policy distillation:** the student generates, the teacher grades each token (Block 3).
- **Targeted distillation for one task family:** UniversalNER distilled ChatGPT's entity-recognition ability into much smaller models that beat ChatGPT by 7–9 F1 points on average across 43 NER datasets (B4.9).

### Pruning + distillation together

NVIDIA's Minitron work pruned a pretrained 15B model in depth and width, then retrained it with distillation on under 3% of the original data. Deriving 8B and 4B models this way needed up to 40× fewer training tokens per model than training from scratch, with up to 16% better MMLU than training from scratch at the same size.

**One-line summary:** *"Unstructured pruning saves little time on GPUs; 2:4 and structured pruning give real speed-ups. SparseGPT prunes in one shot with weight updates, Wanda uses |W| × activation norm without updates. Distillation transfers ability to a smaller model, and pruning then distilling (Minitron) is far cheaper than training small models from scratch."*

## B4.9 Worked use case: entity extraction from documents

Entity extraction turns unstructured text (invoices, contracts, reports, emails) into structured fields: organisations, people, dates, amounts, product codes. It is a common, high-value fine-tuning job, and it exercises every part of this block: prompting, structured output, fine-tuning, distillation and evaluation.

### Three ways to build it

| Approach | How it works | Strengths | Weaknesses |
| --- | --- | --- | --- |
| 1. Token classification (classic NER) | An encoder (BERT-style, Block 1) labels each token with BIO tags (B-TYPE begins an entity, I-TYPE continues it, O is outside); a CRF layer can enforce valid tag sequences | Fast, cheap, exact spans, strong with a few thousand labelled examples | Fixed entity types; needs labelled spans; weak at long-range reasoning |
| 2. Prompted LLM with a schema | Give the entity types, definitions and a JSON schema; few-shot examples; constrained decoding for valid JSON (B4.2) | No training; new types by editing the prompt; handles messy text and normalisation | Cost and latency per document; may invent entities; format drift |
| 3. Fine-tuned small model (often distilled) | Label data with a strong LLM, correct a sample by hand, then fine-tune a small model (LoRA) to emit the schema | Cheap, fast and consistent at scale; can beat the teacher on the narrow task | Needs a data pipeline and evaluation; retrain when types change |

**Evidence for approach 3:** UniversalNER distilled ChatGPT's NER ability into small LLaMA-based models using ChatGPT-labelled web text. On a 43-dataset benchmark across 9 domains, it beat ChatGPT by 7–9 F1 points on average and beat general instruction-tuned models like Alpaca and Vicuna by over 30.

### The X1 example and how to score it

![entity-level scoring on X1](images/06-entity-scoring.png)

- **Entity-level precision, recall and F1** with exact span and type match is the standard (CoNLL-style). Report it **per entity type**: an F1 of 0.9 overall can hide a 0.4 on the rare, expensive type.
- **Also useful:** partial-match scores (overlapping spans), field-level accuracy after normalisation ("12-Mar" → 2026-03-12; "USD 4,500" → 4500.00), and a **grounding check** that every extracted value actually appears in the source text — the cheapest guard against LLM-invented entities.

### Document-specific concerns

- **Getting text out:** PDF parsing, OCR for scans, and tables and layout often decide accuracy more than the model does. Layout-aware models or multimodal LLMs read the page image directly.
- **Long documents:** chunk with overlap, extract per chunk, then merge and deduplicate entities.
- **Normalisation and linking:** map surface forms to canonical values and to IDs in a database or knowledge graph (Block 6).
- **Relations:** "who owes whom how much" is relation extraction on top of entity extraction; schemas with nested fields capture it.

### A practical plan

1. **Define the schema** and annotation guidelines with examples of edge cases; build a hand-labelled evaluation set (a few hundred documents) and measure agreement between two annotators.
2. **Baseline with a prompted LLM** using the schema, few-shot examples and constrained decoding; score it.
3. **If cost, latency or consistency are a problem,** use the LLM to pre-label thousands of documents, have people correct a sample, and fine-tune a small model with LoRA.
4. **Evaluate per type,** check grounding, and watch production drift (new formats and vendors).

**One-line summary:** *"For extraction I'd define a schema and a hand-labelled evaluation set first, baseline with a prompted LLM plus constrained JSON decoding, then distil into a small fine-tuned model if cost or consistency demand it. I'd score entity-level precision, recall and F1 per type with exact span match, plus a grounding check that every value appears in the source."*

## B4.10 Practical playbook

### Data preparation

![fine-tuning data pipeline](images/07-data-pipeline.png)

1. **Evaluation set first:** decide the task metric and hand-label a held-out set before collecting any training data, so the training data can't shape the test.
2. **Source:** production logs, expert-written examples, or synthetic data from a stronger model followed by filtering (Block 3, B3.3). Check each source's licence and terms.
3. **Format** into the model's chat template, deciding which tokens carry loss (responses only, Block 3).
4. **Clean:** exact and near-duplicate removal, PII scrubbing, length checks, and removing anything that overlaps the evaluation set.
5. **Read samples by hand:** 50–100 per subset; check label consistency and balance across tasks or classes.
6. **Split without leakage:** by document, customer or time, never by random row when rows share a source.
7. **Size:** start small and curated; add data for the failure types the evaluation reveals.

### Recipe defaults

Tagged **\[P\]** for published settings and **\[C\]** for common practice (library defaults and community experience; tune for your case).

| Setting | Starting point |
| --- | --- |
| Target modules | All linear layers \[P: QLoRA found this necessary to match full fine-tuning\] |
| Rank r | 8–64 \[C\]; QLoRA chat runs used r = 64 \[P\] |
| α | 16 with r = 64 in QLoRA \[P\]; α = r or 2r \[C\] |
| Learning rate | About 1e-4 to 2e-4 for LoRA \[C\]; full fine-tuning needs roughly 10× lower \[C\] |
| Epochs | 1–3 \[C\]; LIMA picked checkpoints by output quality, not loss \[P\] |
| Effective batch | 16–128 sequences via gradient accumulation \[C\] |
| Precision | bf16 adapters; NF4 base if memory-bound (QLoRA) \[P\] |

### Training hygiene

- **Watch train and validation loss together;** a widening gap means over-fitting.
- **Evaluate on the task metric,** not only loss — loss and output quality can disagree (LIMA).
- **Check forgetting** on a slice of general benchmarks after each run (B4.11).
- **Keep the base frozen and version adapters** with the data and config that produced them.

### Serving fine-tuned models

| Option | When |
| --- | --- |
| Merge the adapter into the weights | One task, lowest latency; then quantise the merged model for serving |
| Keep adapters separate, swap per request | Many tasks or tenants sharing one base |
| Multi-LoRA serving (S-LoRA, vLLM) | Hundreds to thousands of adapters on one GPU fleet |

S-LoRA keeps all adapters in CPU memory, loads the ones active requests need, and batches requests for different adapters through the shared base. It reported up to 4× the throughput of earlier serving with naive LoRA support, and several orders of magnitude more adapters. This is how per-customer fine-tunes are served (multi-tenancy, Blocks 5 and 7).

### Tooling (as of late 2026)

Hugging Face PEFT (LoRA and variants) and TRL (SFT, DPO, GRPO trainers); bitsandbytes (8-bit and 4-bit, NF4); Axolotl and Unsloth (configurable or memory-optimised fine-tuning); GPTQ and AWQ toolkits for serving quantization; llama.cpp for GGUF.

**One-line summary:** *"Evaluation set first, then source, format, clean, hand-read, split without leakage and size by what the evaluation shows. LoRA on all linear layers with r of 16–64 and a learning rate around 1e-4 is a sane start. Merge for one task; keep adapters separate with S-LoRA-style serving for many."*

## B4.11 Risks: forgetting, over-fitting, leakage

| Risk | What it looks like | How to detect | How to reduce |
| --- | --- | --- | --- |
| Catastrophic forgetting | General skills drop: instruction following, maths, safety behaviour | Re-run a fixed slice of general benchmarks after each run | LoRA rather than full fine-tuning (it forgets less, B4.5); mix in general data; lower learning rate; fewer epochs |
| Over-fitting small data | Training loss keeps falling, validation loss rises, outputs copy training answers | Train/validation gap; exact-match overlap of outputs with training answers | Early stopping; more diverse data; lower rank or learning rate |
| Evaluation leakage | Great offline scores, poor production results | Check duplicates and near-duplicates between splits; split by source | Split by document, customer or time (B4.10 step 6); decontaminate |
| Hallucinated knowledge | Confident wrong facts after fine-tuning on new facts | Closed-book factual probes before and after | Put knowledge in retrieval; SFT teaches new facts poorly (Block 3) |
| Safety regression | Fine-tuned model complies with harmful requests it used to refuse | Run the base model's safety and over-refusal suites again | Include refusal and safe-completion examples; re-run safety evaluation before release |
| Quantization damage | Small perplexity change, large task drop (maths, code, long context) | Task evaluation of the quantised model, not only perplexity | Higher bits or smaller groups for sensitive layers; AWQ or GPTQ over plain rounding |

**The single most useful habit:** keep a fixed, versioned evaluation suite — task metric, general skills, safety — and run it on the base model, every fine-tune and every quantised variant.

**One-line summary:** *"Fine-tuning risks are forgetting, over-fitting, leakage, hallucinated knowledge, safety regressions and quantization damage. I guard against all of them with one habit: a fixed evaluation suite of task, general and safety tests run on the base model and on every variant."*

## B4.12 Code: tested numpy

The numpy script below runs with plain Python and numpy (`python block4_code.py`). Every number marked "computed" in this block comes from it.

```python
import math
from collections import Counter
import numpy as np

rng = np.random.default_rng(0)

# 1. LoRA forward pass, merge, and parameter count
def lora_forward(x, W, A, B, alpha, r):
    """y = x W^T + (alpha/r) * x A^T B^T   (W: d_out x d_in, A: r x d_in, B: d_out x r)"""
    return x @ W.T + (alpha / r) * (x @ A.T) @ B.T

d_in, d_out, r, alpha = 512, 512, 8, 16
W = rng.normal(0, 0.02, (d_out, d_in))
A = rng.normal(0, 0.02, (r, d_in))      # A random
B = np.zeros((d_out, r))                 # B zero -> update starts at exactly 0
x = rng.normal(0, 1, (4, d_in))
print("LoRA at init equals base:", np.allclose(lora_forward(x, W, A, B, alpha, r), x @ W.T))
B = rng.normal(0, 0.02, (d_out, r))      # pretend training moved B
W_merged = W + (alpha / r) * B @ A       # merge for zero-latency inference
print("Merged weight gives same output:", np.allclose(lora_forward(x, W, A, B, alpha, r), x @ W_merged.T))
print("Rank of the update B@A:", np.linalg.matrix_rank(B @ A))

def lora_params(shapes, r):
    return sum(r * (din + dout) for (dout, din) in shapes)

# E2 (TinyLM from Block 1): d=512, 6 layers, 8 heads, 2 KV heads (head dim 64)
e2_total = 33_004_032
e2 = lora_params([(512, 512), (128, 512)], 8) * 6            # Wq and Wv, r = 8
print(f"E2 LoRA r=8 on Wq,Wv: {e2:,} params = {100*e2/e2_total:.3f}% of {e2_total:,}")

# Llama-2-7B shape: d=4096, 32 layers, FFN 11008, full multi-head attention
attn = [(4096, 4096)] * 4                                    # q, k, v, o
mlp = [(11008, 4096), (11008, 4096), (4096, 11008)]          # gate, up, down
l7 = lora_params(attn + mlp, 16) * 32
print(f"7B LoRA r=16 on all linear layers: {l7:,} params = {100*l7/6.74e9:.2f}% of 6.74B")

# 2. Training memory for a 7B model (model state only, no activations)
N = 6.74e9
full = 16 * N
lora = 2 * N + 16 * l7                       # frozen bf16 base + adapters with fp32 Adam
qlora = N * (4 + 0.127) / 8 + 16 * l7        # NF4 base + double-quantised constants + adapters
for name, b in [("full fine-tuning", full), ("LoRA (bf16 base)", lora), ("QLoRA (NF4 base)", qlora)]:
    print(f"{name}: {b/1e9:.1f} GB")

# 3. Quantization: absmax (symmetric) and zero-point (asymmetric) int8
def absmax_q(x, bits=8):
    qmax = 2 ** (bits - 1) - 1
    s = qmax / np.abs(x).max()
    return np.round(x * s).astype(int), s

def zeropoint_q(x, bits=8):
    qmax = 2 ** bits - 1
    s = qmax / (x.max() - x.min())
    z = np.round(-x.min() * s)
    return np.clip(np.round(x * s + z), 0, qmax).astype(int), s, z

v = np.array([1.2, -0.5, -4.3, 1.2, -3.1, 0.8, 2.4, 5.4])
q, s = absmax_q(v)
print("absmax int8:", q.tolist(), f"scale={s:.3f}", "dequant:", np.round(q / s, 3).tolist())
q2, s2, z2 = zeropoint_q(v)
print("zero-point uint8:", q2.tolist(), f"scale={s2:.3f}, zero={z2:.0f}", "dequant:", np.round((q2 - z2) / s2, 3).tolist())

# 4. Why outliers hurt, and why small blocks help (4-bit, normal weights + one outlier)
w = rng.normal(0, 1, 4096)
w[7] = 40.0
def qerr(x, bits, block):
    out = np.empty_like(x)
    for i in range(0, len(x), block):
        b = x[i:i+block]; qq, ss = absmax_q(b, bits); out[i:i+block] = qq / ss
    mask = np.ones(len(x), bool); mask[7] = False
    return np.sqrt(np.mean((out - x)[mask] ** 2))
print(f"int4 RMS error (non-outlier weights): per-tensor {qerr(w,4,4096):.3f}, blocks of 64 {qerr(w,4,64):.3f}")

# 5. NF4-style levels (quantiles of a normal) vs uniform int4, on normal weights
from statistics import NormalDist
nd = NormalDist()
p = np.linspace(0.5 / 16, 1 - 0.5 / 16, 16)
levels = np.array([nd.inv_cdf(pi) for pi in p]); levels /= np.abs(levels).max()
def nearest(x, lv): return lv[np.abs(x[:, None] - lv[None, :]).argmin(1)]
wn = rng.normal(0, 1, 20000); sc = np.abs(wn).max()
uni = np.linspace(-1, 1, 16)
print(f"4-bit RMS error on normal weights: uniform {np.sqrt(np.mean((nearest(wn/sc, uni)*sc - wn)**2)):.4f}, "
      f"normal-quantile {np.sqrt(np.mean((nearest(wn/sc, levels)*sc - wn)**2)):.4f}")

# 6. Self-consistency: majority vote over sampled answers
samples = ["12", "12", "9", "12", "15"]
print("Self-consistency answer:", Counter(samples).most_common(1)[0])

# 7. Entity-level precision / recall / F1 from BIO tags (exact span + type match)
def spans(tags):
    out, start, typ = set(), None, None
    for i, t in enumerate(tags + ["O"]):
        if t.startswith("B-") or t == "O" or (t.startswith("I-") and t[2:] != typ):
            if start is not None:
                out.add((start, i, typ)); start = None
            if t.startswith("B-"):
                start, typ = i, t[2:]
    return out

gold = ["B-ORG", "I-ORG", "O", "B-DATE", "O", "B-AMT", "I-AMT", "O"]
pred = ["B-ORG", "I-ORG", "O", "B-DATE", "O", "B-AMT", "O",     "B-ORG"]
g, pr = spans(gold), spans(pred)
tp = len(g & pr); P = tp / len(pr); R = tp / len(g); F1 = 2 * P * R / (P + R)
print(f"Entities gold={sorted(g)} pred={sorted(pr)}")
print(f"Entity-level P={P:.3f} R={R:.3f} F1={F1:.3f}")
```

**Output:**

```
LoRA at init equals base: True
Merged weight gives same output: True
Rank of the update B@A: 8
E2 LoRA r=8 on Wq,Wv: 79,872 params = 0.242% of 33,004,032
7B LoRA r=16 on all linear layers: 39,976,960 params = 0.59% of 6.74B
full fine-tuning: 107.8 GB
LoRA (bf16 base): 14.1 GB
QLoRA (NF4 base): 4.1 GB
absmax int8: [28, -12, -101, 28, -73, 19, 56, 127] scale=23.519 dequant: [1.191, -0.51, -4.294, 1.191, -3.104, 0.808, 2.381, 5.4]
zero-point uint8: [145, 100, 0, 145, 32, 134, 176, 255] scale=26.289, zero=113 dequant: [1.217, -0.495, -4.298, 1.217, -3.081, 0.799, 2.396, 5.402]
int4 RMS error (non-outlier weights): per-tensor 0.990, blocks of 64 0.163
4-bit RMS error on normal weights: uniform 0.1537, normal-quantile 0.1119
Self-consistency answer: ('12', 3)
Entities gold=[(0, 2, 'ORG'), (3, 4, 'DATE'), (5, 7, 'AMT')] pred=[(0, 2, 'ORG'), (3, 4, 'DATE'), (5, 6, 'AMT'), (7, 8, 'ORG')]
Entity-level P=0.500 R=0.667 F1=0.571
```

### The same LoRA layer in PyTorch (untested here: no PyTorch in this environment)

It mirrors the tested numpy version above. In practice, use Hugging Face PEFT's `LoraConfig` rather than writing your own.

```python
import math, torch, torch.nn as nn

class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r=8, alpha=16):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False                                   # freeze W (and bias)
        self.A = nn.Parameter(torch.empty(r, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))     # zero init
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.scale = alpha / r

    def forward(self, x):
        return self.base(x) + self.scale * (x @ self.A.T) @ self.B.T

    @torch.no_grad()
    def merge(self):
        self.base.weight += self.scale * self.B @ self.A
```

**What to practise writing from memory:** the LoRA forward and merge (part 1), the trainable-parameter formula (part 1), absmax quantization (part 3) and entity-level F1 (part 7).

## B4.13 Explain it aloud: questions and model answers

Answer each out loud in under two minutes. The section with the full answer is in brackets.

### Concept checks

1. **Explain LoRA.** (B4.5) Freeze W; learn ΔW = (α/r)·B·A with r ≪ d, A random and B zero so training starts at the base model. It trains r·(d\_in + d\_out) parameters per matrix and merges back with no added latency. It works because fine-tuning updates have low intrinsic rank.
2. **How many LoRA parameters for r = 8 on one 4096×4096 matrix?** (B4.5) 8 × (4096 + 4096) = **65,536**, against 16.8M in the matrix (0.39%).
3. **Why does QLoRA save memory, and what does it cost?** (B4.7) NF4 frozen base (about 0.5 bytes per parameter), double-quantised scales, bf16 adapters, paged optimizers; it costs extra compute for dequantising every step.
4. **Absmax vs zero-point quantization?** (B4.6) Absmax scales by the largest magnitude around zero; zero-point adds an offset to use the full range for skewed data.
5. **Why do outliers matter for quantization?** (B4.6) One large value sets a per-tensor scale and crushes everything else into a few levels (RMS error 0.99 vs 0.16 with blocks of 64, computed). LLMs have systematic outlier features from about 6.7B, hence per-group scales, LLM.int8's 16-bit outlier path, and AWQ's channel scaling.
6. **Adapters vs prefix tuning vs LoRA?** (B4.4) Adapters add layers in series (latency); prefix and prompt tuning use up context; LoRA merges away.

### Applied and judgment questions

7. **A team wants to fine-tune a model on their product docs so it answers customer questions. Your advice?** (B4.1) Fine-tuning teaches facts poorly and they go stale; use RAG for the knowledge, and fine-tune only for tone, format or citation behaviour if prompting can't get there.
8. **You must fine-tune a 13B model on one 24 GB GPU.** (B4.3, B4.7) Full fine-tuning needs about 208 GB of model state; a bf16 LoRA base alone is 26 GB. QLoRA's NF4 base is about 6.7 GB, plus adapters and activations — use QLoRA with gradient checkpointing.
9. **Your LoRA fine-tune on code underperforms full fine-tuning. Why, and what next?** (B4.5) LoRA learns less: full fine-tuning learns updates with 10–100× higher rank. Apply LoRA to all linear layers, raise the rank, train longer — or use full fine-tuning if the dataset is large and forgetting is acceptable.
10. **Design an invoice-extraction system.** (B4.9) Schema and hand-labelled evaluation set; baseline with a prompted LLM and constrained JSON decoding; distil into a LoRA-tuned small model if cost or consistency require; score entity-level P/R/F1 per type plus a grounding check; handle OCR, layout and normalisation.
11. **After fine-tuning, the model started answering harmful requests. Why?** (B4.11) Fine-tuning can erode safety training; include refusal examples, re-run the safety and over-refusal suites, and gate releases on them.
12. **How would you serve 500 customer-specific fine-tunes?** (B4.10) One base model with LoRA adapters kept separate and swapped per request, S-LoRA-style batching across adapters; merge only when one adapter dominates.

### Quick research-literacy checks

- *What did LIMA and QLoRA both find about data?* Small, high-quality sets beat large, noisy ones.
- *GPTQ vs AWQ?* GPTQ compensates rounding error using second-order information; AWQ rescales channels with large activations.
- *SparseGPT vs Wanda?* Both prune in one shot; SparseGPT updates remaining weights, Wanda doesn't.
- *What is targeted distillation?* Distilling one capability (like NER) from a large model into a small one (UniversalNER).

## B4.14 One-page cheat sheet

```
DECIDE      prompt first; knowledge (changing/private) → RAG; behaviour/format/style/cost → fine-tune; often both
PROMPTING   few-shot (format, labels); CoT; zero-shot CoT "Let's think step by step"; self-consistency = majority vote
            formatting alone moved accuracy up to 76 pts (Sclar) → fixed eval set, several formats
            structured output: JSON schema + constrained decoding + validate
FULL FT     16 B/param → 7B ≈ 108 GB model state; LoRA ≈ 14 GB; QLoRA ≈ 4 GB (+ activations)
PEFT        adapters (series layers, latency) | prefix/prompt tuning (uses context) | LoRA (merges away) | BitFit, IA3
LoRA        W' = W + (α/r)·B·A; A random, B = 0; params r·(d_in + d_out) per matrix; merge → no latency
            all linear layers (QLoRA finding); r 8–64; LR ~1e-4; learns less, forgets less (Biderman)
            why: low intrinsic dimension (200 params → 90% on MRPC); variants DoRA, rsLoRA (α/√r), LoRA+
QUANT       absmax q = round(x·127/max|x|); zero-point adds offset; per-tensor < per-channel < per-group (64–128)
            outliers from ~6.7B (LLM.int8 keeps ~0.1% dims in 16-bit); NF4 = normal-quantile levels
QLoRA       NF4 base (blocks of 64) + double quant (0.5 → 0.127 bit/param) + bf16 LoRA + paged optimizers
            65B on one 48 GB GPU; 9k good examples beat 450k
PTQ         GPTQ: second-order error compensation, 3–4 bit, 175B in ~4 GPU-h; AWQ: protect ~1% salient channels
PRUNE       unstructured (memory) | 2:4 (sparse tensor cores) | structured (real speed-up); SparseGPT, Wanda
DISTIL      logit / sequence / on-policy; targeted (UniversalNER +7–9 F1 over ChatGPT); prune + distil (Minitron)
EXTRACTION  schema + eval set → prompted LLM + constrained JSON → distil to LoRA model; entity-level P/R/F1 per type
SERVE       merge for one task; multi-LoRA (S-LoRA) for many; measure quantised models on task evals
```

**Five things to know cold:** LoRA's formula and parameter count · all linear layers · QLoRA's four pieces · why outliers force small groups · RAG for knowledge, fine-tuning for behaviour.

## B4.15 Self-check quiz

Try each before reading the answer key.

1. How many trainable parameters does LoRA with r = 16 add to one 4096→11008 MLP matrix? To all three MLP matrices of one Llama-2-7B layer?
2. Why is B initialised to zero in LoRA?
3. Absmax-quantize \[0.5, −2.0, 1.0, 4.0\] to int8. What are the scale and the integers?
4. Your extractor finds 10 entities, 8 of them exactly right; the gold set has 12. What are precision, recall and F1?
5. Approximately how much memory do the weights of a 70B model need in bf16, and in 4-bit with group scales (about 4.25 bits per weight)?
6. Which adapter method adds inference latency, and which uses up context length?
7. What did QLoRA find about which layers LoRA must adapt?
8. Name the four components of QLoRA.
9. Why does unstructured pruning rarely speed up GPU inference?
10. A team wants the model to know this week's price list. Fine-tune or RAG?
11. What does AWQ use to decide which weights matter?
12. Give two reasons to keep LoRA adapters unmerged in production.

### Answer key

1. 16 × (4096 + 11008) = **241,664** per matrix; × 3 = **724,992** for gate, up and down.
2. So B·A = 0 at the start: the model begins exactly at the pretrained weights and training moves it smoothly from there.
3. Scale = 127 / 4.0 = **31.75**; q = round(x × 31.75) = **\[16, −64, 32, 127\]**; dequantised ≈ \[0.504, −2.016, 1.008, 4.0\].
4. P = 8/10 = **0.80**; R = 8/12 ≈ **0.667**; F1 = 2PR/(P + R) ≈ **0.727**.
5. bf16: 70B × 2 bytes = **140 GB**. 4-bit with groups: 70B × 4.25/8 ≈ **37 GB** (plus KV cache and activations to serve).
6. **Adapters** (layers in series) add latency; **prefix and prompt tuning** use up context.
7. LoRA on **all linear layers** was needed to match full fine-tuning; W\_Q and W\_V alone weren't enough.
8. **NF4 frozen base, double quantization, bf16 LoRA adapters (all linear layers), paged optimizers.**
9. Dense GPU kernels can't skip scattered zeros; you need 2:4 semi-structured sparsity (with sparse tensor cores) or structured pruning to save time.
10. **RAG:** the knowledge changes weekly, and fine-tuning teaches facts poorly and would need retraining every week.
11. **Activation magnitudes:** channels that receive large input activations are salient, so they are scaled up before quantization.
12. Swap adapters per request for many tasks or tenants on one base; update or roll back one adapter without touching the base; serve many with S-LoRA-style batching.

## Sources

Numbers marked "computed" come from the B4.12 script. Everything else is from these papers and pages.

**Course material**

- [IIT Delhi LLM course lectures](https://lcs2-iitd.github.io/ELL881-AIL821-2401/lectures/) (14.1–14.2); [NPTEL Introduction to LLMs syllabus](https://archive.nptel.ac.in/content/syllabus_pdf/106102576.pdf) (weeks 8, 11); [IIT Madras LLM course](https://cse.iitm.ac.in/~miteshk/llm-course.html); [Stanford CME295](https://cme295.stanford.edu/syllabus/) (lecture 3)

**Prompting**

- [Wei et al. 2022, Chain-of-Thought Prompting](https://arxiv.org/abs/2201.11903); [Kojima et al. 2022, Large Language Models are Zero-Shot Reasoners](https://arxiv.org/abs/2205.11916); [Wang et al. 2022, Self-Consistency](https://arxiv.org/abs/2203.11171)
- [Sclar et al. 2024, Quantifying Language Models' Sensitivity to Spurious Features in Prompt Design](https://arxiv.org/abs/2310.11324)

**Parameter-efficient fine-tuning**

- [Houlsby et al. 2019, Adapters](https://arxiv.org/abs/1902.00751); [Li & Liang 2021, Prefix-Tuning](https://arxiv.org/abs/2101.00190); [Lester et al. 2021, Prompt Tuning](https://arxiv.org/abs/2104.08691)
- [Hu et al. 2021, LoRA](https://arxiv.org/abs/2106.09685); [Aghajanyan et al. 2021, Intrinsic Dimensionality](https://arxiv.org/abs/2012.13255)
- [Biderman et al. 2024, LoRA Learns Less and Forgets Less](https://arxiv.org/abs/2405.09673)
- [Liu et al. 2024, DoRA](https://arxiv.org/abs/2402.09353); [Kalajdzievski 2023, rsLoRA](https://arxiv.org/abs/2312.03732); [Hayou et al. 2024, LoRA+](https://arxiv.org/abs/2402.12354)

**Quantization**

- [Dettmers et al. 2022, LLM.int8()](https://arxiv.org/abs/2208.07339)
- [Dettmers et al. 2023, QLoRA](https://arxiv.org/abs/2305.14314)
- [Frantar et al. 2022, GPTQ](https://arxiv.org/abs/2210.17323); [Lin et al. 2023, AWQ](https://arxiv.org/abs/2306.00978)

**Pruning and distillation**

- [Frantar & Alistarh 2023, SparseGPT](https://arxiv.org/abs/2301.00774); [Sun et al. 2023, Wanda](https://arxiv.org/abs/2306.11695)
- [Muralidharan et al. 2024, Minitron: Compact Language Models via Pruning and Knowledge Distillation](https://arxiv.org/abs/2407.14679)
- [Zhou et al. 2023, UniversalNER](https://arxiv.org/abs/2308.03279)

**Data and serving**

- [Zhou et al. 2023, LIMA](https://arxiv.org/abs/2305.11206)
- [Sheng et al. 2023, S-LoRA](https://arxiv.org/abs/2311.03285)
- [Hugging Face PEFT documentation](https://huggingface.co/docs/peft); [TRL documentation](https://huggingface.co/docs/trl)
