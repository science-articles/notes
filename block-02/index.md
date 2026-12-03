---
layout: default
title: "Block 2: Pretraining and Scaling"
---

# Block 2 Notes: Pretraining and Scaling

[← All notes](../) · [PDF](../pdfs/block-02-pretraining-and-scaling.pdf)


## How to use these notes

Block 2 answers one question: **how does a randomly initialised Transformer from Block 1 become a capable base model, and what decides its size, its data and its training recipe?** After this block you should be able to:

- write the pretraining loss;
- size a model and dataset for a compute budget;
- explain every line of a modern training recipe;
- estimate memory and GPU time on paper;
- pick a parallelism strategy.

**Reading order (about 5–6 hours; split across two sittings if needed):**

1. B2.1–B2.2: objectives, and the E1 sentence as training data. About 40 minutes.
2. B2.3: the data pipeline. About 50 minutes.
3. B2.4: scaling laws. About 50 minutes.
4. B2.5–B2.8: optimizer, schedule, numerics, stability. About 70 minutes.
5. B2.9–B2.10: memory, compute and distributed training. About 60 minutes.
6. B2.11–B2.12: evaluation and continued pretraining. About 30 minutes.
7. Code, then the explain-it-aloud questions, then the cheat sheet and quiz. About 60 minutes.

**Must get right:**

- Next-token loss with shifted targets
- The Chinchilla ratio (about 20 tokens per parameter) and why modern models train far past it
- Why warmup is needed
- AdamW vs Adam (decoupled weight decay)
- bf16 vs fp16
- Memory: about 16 bytes per parameter for mixed-precision Adam
- Training FLOPs: about 6 × parameters × tokens

**Where this block sits.** Block 2 builds on Block 1:

- the model and its parameter count (A9);
- the causal mask and shifted targets (A4, A10);
- pre-norm and the stability tricks (B2, C6).

Optimizers are covered from first principles in a later block, so B2.5 includes a short primer. Three later blocks pick up from here: Block 3 aligns the base model this block produces; Block 4 reuses the memory math for fine-tuning; Block 5 reuses the numerics and parallelism for serving.

**Coverage check (done before writing).** This outline was compared against the Stanford CS336 (Spring 2025) lectures on resource accounting, parallelism, scaling laws, evaluation and data, and against the Block 2 topic list. Topics added as a result:

- GPU throughput and MFU;
- filtering methods (KenLM perplexity, fastText classifiers, DSIR) and language identification;
- Bloom filters and MinHash with LSH;
- synthetic data, licensing and mid-training;
- IsoFLOP fitting, the critical batch size, µP and the WSD schedule;
- data-constrained scaling;
- benchmark contamination;
- communication collectives.

**Running examples:**

- **E1**, "I'm learning and I'm", as a training sequence (B2.2).
- **E2 (TinyLM)**, the 33M-parameter model from the Block 1 code, sized and costed in B2.4 and B2.9.

## B2.1 Pretraining objectives and how loss is measured

Pretraining is self-supervised: the labels come from the text itself, so any text works as training data. Three objectives matter. They map onto the three model families from Block 1 (A7).

| Objective | What is predicted | Which tokens give a loss | Used by |
| --- | --- | --- | --- |
| Causal LM (CLM, next-token) | Token t+1 from tokens 1..t | Every position | GPT, LLaMA and all decoder-only LLMs |
| Masked LM (MLM) | 15% of token positions selected (80% of them replaced by \[MASK\], 10% by a random token, 10% left unchanged), predicted from both sides | Only the selected \~15% | BERT, RoBERTa |
| Span corruption | Whole spans replaced by sentinel tokens; the decoder writes the missing spans | Only the dropped spans | T5 (encoder-decoder) |

**The CLM loss, written out:**

```
L = −(1/T) · Σ_t  log p_θ( x_(t+1) | x_1 … x_t )
```

It is the average cross-entropy between the model's predicted distribution at each position and the one-hot "true next token". Minimizing it is the same as maximizing the likelihood of the training text.

**Why CLM won for general-purpose models.** Every token in the corpus is a target, while MLM learns from only about 15%. The same objective is used at inference (generate the next token), so nothing changes between training and use. Prompting then turns any task into continuation (Block 1, B1).

### Reading a loss number

- **Perplexity = exp(average loss in nats).** A loss of 1.284 means perplexity 3.61: the model is, on average, as uncertain as choosing among about 3.6 equally likely tokens. Lower is better; a perfect model has perplexity 1.
- **Losses are only comparable with the same tokenizer.** A tokenizer with longer tokens has fewer, harder predictions per sentence. So you cannot compare the per-token loss of a 32k-vocabulary model with a 128k-vocabulary model.
- **Bits per byte (bpb) fixes this.** The Pile paper prefers bits per UTF-8 byte because it doesn't depend on the tokenizer:

```
bpb = (L_T / L_B) · loss / ln 2        L_T = tokens in the dataset, L_B = UTF-8 bytes
```

The Pile reports about 0.29335 GPT-2 tokens per byte. So a loss of 2.0 nats per token is 0.29335 × 2.0 / 0.693 = **0.846 bits per byte** (computed).

- **Loss vs downstream ability.** Loss falls smoothly with scale, but some benchmark scores appear to jump suddenly ("emergent abilities"). Schaeffer et al. (2023) argue that many such jumps come from the choice of metric: nonlinear or discontinuous metrics like exact match produce apparent emergence, while continuous metrics show smooth improvement. Treat "emergence" claims with care.

### What pretraining produces: in-context learning

A model trained only on next-token loss can do a new task from examples placed in the prompt, without any weight update. GPT-3 named this **in-context learning (ICL)** and showed it gets much stronger with scale:

- **Zero-shot:** an instruction only.
- **One-shot:** one worked example in the prompt.
- **Few-shot:** k examples in the prompt.

**What is known about why it works:**

- **Induction heads** (Olsson et al. 2022): attention circuits that find an earlier occurrence of the current token and copy what followed it. They form at the same point in training where in-context learning jumps (Block 1 mentions them).
- **Labels matter less than you'd think:** Min et al. (2022) found that randomly replacing the labels in few-shot demonstrations barely hurt accuracy. The format, the label space and the input distribution did most of the work.
- **Data properties drive it:** Chan et al. (2022) found ICL emerges when training data is "bursty" (items recur in clusters), as natural text is.

**Why it matters in this block:** ICL is a pretraining outcome, not a separate training stage. Prompting techniques that build on it (chain-of-thought, self-consistency) are in Block 4.

## B2.2 E1 as a training example

Block 1 (A10) ran "I'm learning and I'm" forward to predict the next word. Here the same sentence becomes training data. Take the 7-token text "I'm learning and I'm going" (illustrative split, as in Block 1).

**Inputs and targets are the same sequence shifted by one.** One forward pass gives 6 predictions and 6 losses at once, thanks to the causal mask.

| Position | Input token | Target | Toy p(target) | Loss = −ln p |
| --- | --- | --- | --- | --- |
| 0 | I | 'm | 0.300 | 1.204 |
| 1 | 'm | ▁learning | 0.050 | 2.996 |
| 2 | ▁learning | ▁and | 0.200 | 1.609 |
| 3 | ▁and | ▁I | 0.400 | 0.916 |
| 4 | ▁I | 'm | 0.850 | 0.163 |
| 5 | 'm | ▁going | 0.443 | 0.814 |

The probabilities are **toy values**: row 5 reuses Block 1's toy example, and the rest are chosen to show the pattern. The losses are computed. **Mean loss = 1.284, perplexity = 3.61.**

**What the numbers teach:**

- **Predictable continuations cost little.** After "…and I", the model is fairly sure "'m" comes next (p = 0.85, loss 0.16). Seeing "I'm" earlier in the same sentence helps; this is in-context copying at work.
- **Surprising ones cost a lot.** "learning" after "I'm" is one of thousands of possible words (p = 0.05, loss 3.0). Most of the training signal comes from such hard positions.
- **The gradient pushes every row at once.** It raises the probability of each true next token and lowers all others, through the same shared weights.

### How real training batches are built

- **Packing.** Documents are joined with an end-of-sequence token and cut into fixed-length sequences (for example 4,096 or 8,192 tokens), so no compute is wasted on padding.
- **Cross-document attention.** Inside a packed sequence, a token can by default attend to the previous, unrelated document. Llama 3 uses an attention mask that blocks attention between documents in the same sequence. Its authors report this mattered little in standard pretraining but became important for continued pretraining on very long sequences.
- **Loss masking.** Padding tokens (if any) carry no loss. In later stages, prompt tokens can be masked too: Block 3's supervised fine-tuning puts loss only on the answer tokens.
- **Batch size is counted in tokens.** "A 4M-token batch" means sequences × sequence length ≈ 4 million target tokens per optimizer step. Section B2.5 explains how big it should be.

## B2.3 The pretraining data pipeline

Modern pretraining corpora are mostly filtered web text plus curated sources. Data quality and mix move model quality as much as architecture does. The pipeline below is the common shape; the examples are what specific papers report.

![pretraining data pipeline · seven stages](images/01-data-pipeline.png)

### Stage 1. Sources

- **Web crawl** (Common Crawl snapshots): the bulk. FineWeb, for example, is about 15T tokens from 96 Common Crawl snapshots.
- **Curated sources:** code (GitHub), Wikipedia, books, scientific papers (arXiv), Q&A (StackExchange), and math.
- **Example mixes:** LLaMA-1 sampled CommonCrawl 67%, C4 15%, GitHub 4.5%, Wikipedia 4.5%, books 4.5%, arXiv 2.5% and StackExchange 2%. Llama 3's final mix is roughly 50% general knowledge, 25% math and reasoning, 17% code and 8% multilingual.
- **Synthetic data and distillation** (text generated by stronger models) is a growing share in recent pipelines.
- **Legal and policy questions** (copyright, licences, terms of service) are part of data work, not an afterthought. CS336 gives this a full lecture section.

**Named datasets worth recognising:**

| Dataset | What it is | Size |
| --- | --- | --- |
| C4 (T5, 2019) | Common Crawl with heuristic cleaning, English | about 750 GB of text |
| mC4 (mT5) | C4's recipe applied to 101 languages | multilingual |
| The Pile (EleutherAI) | 22 curated sources: papers, code, books, web, more | 825 GiB |
| RefinedWeb (Falcon) | Web only, heavily filtered and deduplicated (fuzzy MinHash plus exact substring) | 5T tokens; 600B released |
| RedPajama | Open reproduction of the LLaMA-1 data mix | 1.2T tokens |
| SlimPajama (Cerebras) | RedPajama after thorough deduplication | 627B tokens |
| Dolma (AI2, for OLMo) | Open multi-source corpus with its curation tools | about 3T tokens |
| FineWeb, FineWeb-Edu | Filtered Common Crawl; educational subset (Stage 4) | 15T; 1.3T tokens |
| The Stack (BigCode) | Permissively licensed source code | multi-terabyte |
| Sangraha (AI4Bharat) | Indian-language pretraining data, cleaned with the Setu pipeline | 251B tokens across 22 languages |

**Documented pipelines to know by name:** Gopher's quality rules (MassiveText), CCNet, RefinedWeb's, Llama 3's (this section), and Setu. Setu targets Indian languages: it cleans, filters and deduplicates, and adds translation and transliteration (romanized text). Setu's own filters are heuristic (NSFW-word ratio, script ratio, line-length and n-gram repetition checks). Separately, the same paper filters Sangraha's web-derived split with a CCNet-style KenLM perplexity filter.

**The lesson these datasets taught:** RefinedWeb showed that well-filtered, deduplicated web data alone can beat curated mixes; SlimPajama showed that removing about half of RedPajama by deduplication still gave a better model at the same token count.

### Stage 2. Extraction and language identification

- Raw pages are HTML. Extracting the main text (dropping menus, ads and boilerplate) materially affects quality.
- **Language ID:** a fastText classifier labels each document's language, and documents are kept or routed by language.

### Stage 3. Heuristic filters (cheap rules)

Llama 3, for example, removes:

- lines that appear more than 6 times in each bucket of 30M documents;
- documents with repetitive n-grams;
- documents with high "dirty word" counts;
- documents whose token distribution is an outlier (measured by KL divergence).

### Stage 4. Model-based quality filters

"Find documents in the raw pool that look like a high-quality target set." There are three families (CS336, lecture 14):

| Method | How it scores a document | Example |
| --- | --- | --- |
| Generative: n-gram LM perplexity | Train a KenLM model on high-quality text (e.g. Wikipedia); keep low-perplexity documents | CCNet |
| Discriminative: classifier | fastText or BERT-style classifier: high-quality vs random web | GPT-3, LLaMA/RedPajama; Llama 3 uses fastText and RoBERTa classifiers trained on Llama 2 labels |
| Importance resampling | Weight each document by p\_target(x) / p\_raw(x) using hashed n-gram features, then resample | DSIR, which reports selecting 100M documents from the Pile in about 4.5 hours |

**LLM-labelled classifiers are now standard.** FineWeb-Edu had Llama-3-70B-Instruct score about 460k pages for educational value on a 0–5 scale (460k per the paper; the dataset card says 500k), trained a small regression classifier on a frozen embedding model with those labels, and kept pages scoring 3 or more. That removed 92% of the data, leaving 1.3T tokens. Models trained on it did much better on knowledge and reasoning tests such as MMLU and ARC.

**Toxicity and safety filters** work the same way, for example fastText hate and NSFW classifiers in Dolma. **PII scrubbing** (emails, phone numbers, IDs) is common practice.

### Stage 5. Deduplication

**Why it matters:** Lee et al. (2021) found a single 61-word sentence repeated over 60,000 times in C4. Models trained on deduplicated data emitted memorized text about 10× less often, and reached the same or better accuracy in fewer steps.

**The three levels:**

1. **URL-level:** keep one copy per URL; Llama 3 keeps the most recent.
2. **Exact:** hash each document or span and drop repeated hashes. C4 removed repeated 3-sentence spans. **Bloom filters** check "have I seen this hash?" in fixed memory, with a tunable false-positive rate and no false negatives.
3. **Near-duplicate (fuzzy):** two documents that differ by a date or a footer are still duplicates. **MinHash** estimates Jaccard similarity from short signatures, and **LSH banding** finds candidate pairs without comparing all pairs. Llama 3 runs global MinHash. The Code section has a tested example.

```
Jaccard(A, B) = |shingles(A) ∩ shingles(B)| / |shingles(A) ∪ shingles(B)|
MinHash: P[ min h(A) = min h(B) ] = Jaccard(A, B)      (average over many hash functions)
LSH with b bands of r rows: P(pair becomes a candidate) = 1 − (1 − J^r)^b     (an S-curve around a threshold)
```

### Stage 6. Decontamination

Remove benchmark test items from training data, or evaluation results are inflated. GPT-3's method:

1. Find 13-gram overlaps between training documents and every test and dev set.
2. Cut each overlap plus a 200-character window around it.
3. Drop documents split into more than 10 pieces.
4. Ignore 13-grams that appear in more than 10 training documents, since those are boilerplate.

GPT-3 also reported that a filtering bug left some overlaps, and retraining was too expensive. Lee et al. found train-test overlap in more than 4% of standard validation sets.

### Stage 7. Mixing, tokenizing and annealing

- **Mixture weights** set how often each source is sampled. High-quality sources are often upsampled, meaning repeated for more epochs than web text.
- **Annealing:** at the very end of training, the learning rate decays to zero while the mix shifts toward high-quality data. Llama 3 reports this improved its 8B model on GSM8K and MATH, but the gains on 405B were negligible.
- **Stages of training:** CS336 describes pretraining → mid-training (targeted, higher-quality or longer-context data) → post-training (Block 3).

**Mid-training** is now a named stage between pretraining and post-training. It's a shorter run on a curated mix: high-quality web, math, code, instruction-like data, and often longer documents. For example, OLMo 2 released its mid-training mix (Dolmino) separately from its pretraining mix. Annealing (above) is usually where it happens.

**Synthetic data** in pretraining comes in three forms:

1. **Generated textbooks and exercises:** Phi-1 (Gunasekar et al. 2023, "Textbooks Are All You Need") trained a 1.3B code model largely on synthetic textbook-style data and reached 50.6% on HumanEval.
2. **Rephrasing web text:** a model rewrites noisy pages in a cleaner style (for example, "Wikipedia-like" or Q&A form), keeping the facts but improving the form.
3. **Distillation targets:** outputs of a stronger model, more common in mid- and post-training.

**The risk:** training each generation mostly on the previous one's outputs makes the distribution narrow and its tails vanish. Shumailov et al. (2024, *Nature*) call this **model collapse**. The usual guard is to keep real data in the mix and filter synthetic data for quality and diversity.

**One-line summary:** *"Pretraining data quality comes from three things: filtering (heuristics plus classifiers, often LLM-labelled), deduplication (exact plus MinHash near-duplicates), and the mix and annealing schedule. Each has a measurable effect: dedup cuts memorization roughly 10×, and FineWeb-Edu-style filtering lifts MMLU-type scores."*

## B2.4 Scaling laws: how big, and how long?

Scaling laws are empirical power-law fits that predict loss from model size N, data D and compute C. They let you run small experiments and choose the size and token count of the big run before spending the budget.

### The compute identity (memorize)

```
Training FLOPs  C ≈ 6 · N · D        (2N per token forward, 4N backward; N = parameters, D = training tokens)
```

Kaplan et al. (2020) define the training cost as about 6N FLOPs per token. CS336 derives the split: forward 2 × tokens × parameters, backward 4 × tokens × parameters. Check it: Llama 3's 405B model on 15.6T tokens gives 6 × 405e9 × 15.6e12 = 3.79 × 10²⁵ FLOPs, matching the 3.8 × 10²⁵ Meta reports.

### Kaplan et al. (2020): the first laws

- Loss follows a power law in each variable: about N^−0.076, D^−0.095 and C^−0.050. Each doubling gives a small, predictable gain.
- **"Larger models are significantly more sample-efficient."** Their compute-optimal recipe put most extra compute into model size (N grows as C^0.73) and stopped training well before convergence.

### Chinchilla (Hoffmann et al. 2022): the correction

- **Main finding:** for compute-optimal training, "the model size and the number of training tokens should be scaled equally." Double the compute, and grow both N and D by about √2.
- **Three independent methods** agree on this:
  1. fix model sizes and vary tokens;
  2. **IsoFLOP profiles**: fix the compute and vary the size, then find the minimum-loss size;
  3. fit a parametric loss.
- **The fitted loss (Approach 3):**

```
L(N, D) = E + A / N^α + B / D^β       E = 1.69, A = 406.4, B = 410.7, α = 0.34, β = 0.28
```

- E is the irreducible loss (the entropy of text). The two other terms are the penalties for a finite model and finite data.
- **The famous ratio:** Approach 1 (the paper's Table 3) puts the compute-optimal point for a 1B model at about 20B tokens (20.2B), the source of the **"\~20 tokens per parameter"** rule.
- **Proof by example:** Chinchilla (70B parameters, 1.4T tokens) used the same compute as Gopher (280B, 300B tokens) and outperformed it. Gopher was too big for its data.
- **The ratio isn't a constant.** Approach 3's own estimates use more tokens: 27B for 1B parameters and 410B for 10B. Minimizing the fitted formula above (computed) gives about 32 tokens per parameter at 10¹⁹ FLOPs, rising to about 78 at 10²³. Llama 3's own scaling-law fit pointed to 402B parameters on 16.55T tokens, about 41 tokens per parameter. Quote "\~20" as the rule of thumb, and know it depends on data and setup.

![IsoFLOP curves from the Chinchilla fit](images/02-isoflop-curves.png)

Read it like this: at a fixed budget, a model that is too small cannot use the data, and a model that is too big sees too few tokens. The minimum of each curve is the compute-optimal size. Chinchilla's Approach 2 finds these minima from real runs.

**Sizing a model for a budget with the 20× rule:** set D = 20N in C = 6ND, so C = 120N²:

```
N = √(C / 120),   D = 20 · N
```

**Worked example (TinyLM, E2):** 33.0M parameters (computed from the Block 1 config), so D ≈ 660M tokens and C ≈ 6 × 33.0M × 660M ≈ 1.3 × 10¹⁷ FLOPs. That is about 17 minutes on one A100 at 40% utilization (B2.9 shows the arithmetic).

### Why modern models train far past Chinchilla

Chinchilla minimizes *training* compute. But a deployed model is run billions of times, and inference cost grows with N. A smaller model trained on more tokens costs more to train but less to serve.

- Meta notes the Chinchilla-optimal data for an 8B model is about 200B tokens. Yet "both our 8B and 70B parameter models continued to improve log-linearly after we trained them on up to 15T tokens": 75× past Chinchilla, about 1,875 tokens per parameter.
- LLaMA-1 made the same point earlier: "the performance of a 7B model continues to improve even after 1T tokens."

**One-line summary:** *"Chinchilla tells you the compute-optimal split for training; production models deliberately over-train smaller models because inference, not training, dominates lifetime cost."*

### When you run out of unique data

Muennighoff et al. (2023) found that "training with up to 4 epochs of repeated data yields negligible changes to loss compared to having unique data." With more repetition, "the value of adding compute eventually decays to zero." This is why high-quality sources are upsampled a few times but not dozens of times.

### Scaling the other hyperparameters

- **Batch size:** there is a *critical batch size* beyond which bigger batches waste compute. Kaplan et al. put it at roughly 1–2M tokens at convergence for their largest models. McCandlish et al. (2018) show a measurable "gradient noise scale" predicts the largest useful batch, and that it rises as loss falls. So runs ramp the batch up:
  - GPT-3: from 32k tokens to full size over the first 4–12B tokens.
  - PaLM 540B: 1M → 2M → 4M tokens.
- **Learning rate:** the best LR shifts with width. µP (B2.5) makes it transfer from small to large models.

### How labs actually use scaling laws (CS336 lectures 9 and 11)

1. Train a ladder of small models across sizes and token counts, using a schedule that allows cheap re-use (WSD, B2.6).
2. Fit IsoFLOP minima, or a parametric L(N, D), and extrapolate to the target budget.
3. Choose N and D, adjusting for inference cost and available data.
4. Validate the extrapolation on one or two medium runs before the full run.

## B2.5 Optimization: AdamW and what is changing

Almost every open LLM is trained with AdamW, using nearly the same settings. Know the update rule, the standard values, and the three newer ideas: µP, Muon and Adafactor.

### AdamW, step by step

```
g   = ∇L(θ)                           gradient (after clipping)
m   = β₁·m + (1 − β₁)·g                first moment: momentum
v   = β₂·v + (1 − β₂)·g²               second moment: per-weight gradient scale
m̂   = m / (1 − β₁ᵗ),   v̂ = v / (1 − β₂ᵗ)    bias correction (m, v start at 0)
θ   = θ − η · ( m̂ / (√v̂ + ε)  +  λ·θ )       λ·θ = decoupled weight decay
```

- **Why Adam:** dividing by √v̂ gives every weight its own step size. Weights with large, noisy gradients take smaller steps.
- **Why the "W":** in plain Adam, L2 regularization is added to the gradient and then rescaled by √v̂, which weakens it for weights with large gradients. AdamW (Loshchilov & Hutter) applies the decay directly to the weights, outside the adaptive scaling.
- **Memory cost:** two extra fp32 numbers per parameter (m and v), which is 8 bytes. That is half of the 16 bytes per parameter in B2.9.

**Worked example (computed):** θ = \[1, −2\], g = \[0.5, 0.1\], η = 10⁻³, β = (0.9, 0.95), λ = 0.1, step 1.

- After bias correction, m̂ / √v̂ = g / |g| = \[1, 1\]. On the first step, every weight moves by about η whatever its gradient size.
- Decay adds ηλθ = \[0.0001, −0.0002\].
- Result: θ = \[0.9989, −2.0008\].

### The standard LLM settings

| Setting | GPT-3 (2020) | LLaMA-1 (2023) | Llama 3 405B (2024) |
| --- | --- | --- | --- |
| β₁, β₂ | 0.9, 0.95 | 0.9, 0.95 | AdamW |
| ε | 10⁻⁸ | — | — |
| Weight decay | 0.1 | 0.1 | — |
| Gradient clip (global norm) | 1.0 | 1.0 | — |
| Peak LR | model-dependent (6×10⁻⁴ at 125M down to 0.6×10⁻⁴ at 175B) | 3×10⁻⁴ (7B, 13B), 1.5×10⁻⁴ (33B, 65B) | 8×10⁻⁵ |
| Warmup | 375M tokens | 2,000 steps | 8,000 steps |
| Decay | cosine to 10% | cosine to 10% | cosine to 8×10⁻⁷ |

Dashes are values the papers don't state, not zeros.

**Patterns to say out loud:**

- **β₂ = 0.95, not the textbook 0.999.** A shorter memory for v lets the step size react faster when gradient scale changes. This is commonly credited with fewer instabilities at scale; the papers state the value rather than proving the reason.
- **Bigger models use smaller peak learning rates.**
- **Global-norm clipping at 1.0** (Pascanu et al. 2013): if the norm of all gradients together exceeds 1.0, scale them all down to norm 1.0. Direction is kept; only the length changes.
- **Weight decay is usually not applied** to biases, norm gains or (often) embeddings. This is a common implementation convention; check each codebase.

### µP: tune small, transfer to large

- **The problem:** with standard parameterization, the best learning rate drifts as the model gets wider, so you can't tune on a small model.
- **The idea:** µP (Maximal Update Parametrization, Yang et al. 2022) rescales initialization and per-layer learning rates by width so the optimal hyperparameters stay put. You tune a small proxy and copy the settings to the large model ("µTransfer").
- **The result:** they tuned a 40M-parameter proxy and transferred to GPT-3 6.7B, beating the published 6.7B numbers at a tuning cost of 7% of one pretraining run.
- **In practice:** CS336 lecture 11 covers µP alongside scaling-law recipes from Cerebras-GPT and MiniCPM, which used it.

### Muon: orthogonalized updates for matrices

- **The idea:** for each 2D weight matrix, take the momentum matrix and replace it with its nearest semi-orthogonal matrix, computed by a few Newton–Schulz iterations. All singular values of the update become about 1, so no single direction dominates.
- **Scope:** Muon updates the 2D hidden matrices. Embeddings, the output head and norm gains still use AdamW.
- **At scale:** Moonshot's "Muon is Scalable" (2025) added weight decay and per-shape update scaling, and reports about 2× the compute efficiency of AdamW in scaling-law experiments. They trained Moonlight, a 16B-total, 3B-active MoE, on 5.7T tokens with it.
- **Where it stands:** promising and increasingly used, but AdamW remains the default.

### Adafactor and memory-saving optimizers

- **The idea:** Adafactor (used for PaLM and T5) stores row and column averages instead of the full v matrix. For an n×m weight, that is O(n+m) memory instead of O(nm).
- **Memory-light alternatives:** 8-bit Adam states, and dropping momentum.
- **The trade:** less memory, sometimes less stability. ZeRO (B2.10) is the other way to cut optimizer memory: shard it instead of shrinking it.

### Lion: one state, sign updates

Lion (Chen et al. 2023) was found by an automated search over optimizer programs:

```
c = β₁·m + (1 − β₁)·g          interpolate momentum and gradient (β₁ = 0.9)
θ = θ − η · ( sign(c) + λ·θ )     every coordinate moves by exactly η (plus decay)
m = β₂·m + (1 − β₂)·g          update momentum (β₂ = 0.99)
```

- **Memory:** it keeps only momentum, so its state is half of Adam's.
- **Tuning:** the sign makes every update the same size, which is large. So its learning rate is typically 3–10× smaller than AdamW's, and its weight decay 3–10× larger, to keep η·λ similar.
- **Where it stands:** a known alternative with lower memory; AdamW is still the default.

**One-line summary:** *"AdamW with β = (0.9, 0.95), weight decay 0.1, global clip 1.0, warmup then decay. Peak LR shrinks with model size, which is the problem µP fixes by making LR transfer across widths. Muon is the main challenger: orthogonalized matrix updates, about 2× compute efficiency reported."*

## B2.6 Learning-rate schedules: warmup, cosine, WSD

Every LLM schedule has a warmup, a high-LR phase and a decay. The decay at the end is where much of the final loss improvement appears.

![learning-rate schedules: cosine vs WSD](images/03-lr-schedules.png)

### Warmup

- **What:** LR rises linearly from about 0 to the peak over the first steps: 375M tokens for GPT-3, 2,000 steps for LLaMA-1, 8,000 steps for Llama 3 405B.
- **Why:** at the start, the weights are random, gradients are large, and Adam's v estimate rests on very few samples. Full-size steps then can blow up the loss. Warmup is standard practice for this reason; the precise mechanism is still debated.

### Cosine decay (the long-time default)

```
lr(t) = lr_min + (lr_peak − lr_min) · ½ · (1 + cos(π · (t − t_warm) / (T − t_warm)))
```

- GPT-3 and LLaMA-1 decay to 10% of peak; Llama 3 405B goes from 8×10⁻⁵ to 8×10⁻⁷.
- **The catch:** the curve depends on the total length T. To compare five token budgets, you need five separate runs. And you can't cleanly extend a finished run.

### WSD: warmup → stable → decay

- **What:** MiniCPM (Hu et al. 2024) holds the LR constant at the peak for most of training, then decays it quickly at the end. They report the decay phase needs only about 10% of training to match or beat cosine, and the loss drops sharply during it.
- **Why it matters:**
  1. One long stable run serves many budgets. Branch a short decay off any checkpoint to get a finished model at that budget. This makes scaling-law sweeps (B2.4) much cheaper.
  2. Training can continue: resume the stable phase from before the decay when more data arrives.
  3. The decay phase pairs naturally with **annealing** on high-quality data (B2.3, Stage 7).
- **Where it shows up:** CS336 lecture 11 covers WSD in the MiniCPM and DeepSeek scaling recipes. DeepSeek LLM used a related multi-step schedule for the same reason.

### Other knobs that change over training

- **Batch-size ramp:** small batches early, large later (B2.4).
- **Sequence-length ramp:** train at short context first, extend at the end (B2.12). Attention cost grows with length, and most tokens don't need long context.

**One-line summary:** *"Warmup avoids early blow-ups while Adam's statistics are noisy. Cosine ties the schedule to a fixed T. WSD keeps LR flat and decays briefly at the end, so one run can be branched into many budgets and continued later, and the decay doubles as a high-quality annealing phase."*

## B2.7 Numerics: fp32, fp16, bf16, fp8 and mixed precision

Lower precision means less memory, less bandwidth and much higher tensor-core throughput. The art is keeping the few things that need precision (master weights, accumulations, the optimizer) in higher precision.

![floating-point bit layouts](images/04-float-formats.png)

### The formats

A float is (−1)^sign × 1.mantissa × 2^(exponent − bias).

- **Exponent bits** decide how large and how small a number can be: the range.
- **Mantissa bits** decide how finely values are spaced: the precision.

**What goes wrong in each (computed in numpy, see B2.13):**

| Test | fp16 | bf16 | Lesson |
| --- | --- | --- | --- |
| Store 1×10⁻⁸ (a tiny gradient) | **0** (underflow) | ≈ 1.0012×10⁻⁸ | fp16 loses tiny gradients unless you scale the loss |
| 1 + 0.001 | 1.001 | **1.0** (rounded away) | bf16 can't apply small updates to large weights, so keep fp32 master weights |
| Largest value | 65,504 | ≈ 3.4×10³⁸ | fp16 overflows on activation or loss spikes |

### Mixed-precision training (the standard recipe)

From Micikevicius et al. 2018, adapted for bf16:

1. Keep an **fp32 master copy** of the weights. Run the forward and backward passes with **bf16 (or fp16)** copies.
2. Have matrix multiplies **accumulate in fp32** inside the tensor cores, and output bf16.
3. Compute the **optimizer update in fp32**, then write new bf16 copies.
4. **fp16 only:** use **loss scaling**. Multiply the loss by S (e.g. 2¹⁶) so small gradients don't underflow, divide the gradients by S before the update, and skip the step and lower S if there's an inf or NaN. bf16's fp32-sized range makes this unnecessary, which is the main reason bf16 became the LLM default.
5. Keep sensitive operations in fp32: softmax, norms and loss computation are commonly upcast.

The original paper reports about 2× memory savings for activations and weights, with no loss in accuracy.

### Throughput: why precision drives speed

CS336 lecture 2 cites these peak tensor-core numbers:

- A100: about 312 TFLOP/s in bf16, versus about 19.5 TFLOP/s in plain fp32.
- H100 SXM: about 989 TFLOP/s dense in bf16, roughly double that in fp8.

TF32 (fp32 range with a 10-bit mantissa) is the A100's default for fp32 matrix multiplies.

### FP8 training at scale

- **Two fp8 formats:** E4M3 (more precision, max ±448) for weights and activations, and E5M2 (more range, max ±57,344) for gradients.
- **Scaling:** because fp8 range is tiny, tensors are multiplied by scale factors so their values fit.
- **DeepSeek-V3** trained in FP8 with fine-grained scaling: one scale per 1×128 activation tile and per 128×128 weight block, with higher-precision accumulation. Its full training took 2.788M H800 GPU-hours, of which pretraining on 14.8T tokens was 2.664M, and reported no irrecoverable loss spikes. Sensitive parts (embeddings, output head, norms, attention) stayed in higher precision.
- **Llama 3** kept bf16 training but did gradient reduce-scatter in **fp32** for numerical stability.

**One-line summary:** *"bf16 has fp32's 8-bit exponent, so no loss scaling, but only a 7-bit mantissa, so small updates vanish. That's why we keep fp32 master weights and fp32 optimizer state. fp16 needs loss scaling because tiny gradients underflow. FP8 is now viable with per-block scaling, as DeepSeek-V3 showed."*

## B2.8 Training stability: loss spikes and how runs survive

Large runs fail in two ways: numerical instability (loss spikes, divergence) and infrastructure failure (dead GPUs, network errors). Both are routine at scale and both have standard defences.

### Loss spikes

**What PaLM saw:** about 20 loss spikes in the 540B run, at irregular intervals, even with gradient clipping. Their fix:

1. Restart from a checkpoint about 100 steps before the spike.
2. Skip roughly 200–500 data batches around it.
3. The spike did not recur.

They concluded spikes come from particular data batches *combined with* a particular model state, not from "bad data" alone: the same batches were fine at other points in training.

### Architecture and optimizer defences

| Defence | What it stops | Where you see it |
| --- | --- | --- |
| Pre-norm (Block 1) | Gradients exploding through deep residual stacks | Every modern LLM |
| Gradient clipping at 1.0 | One huge step from one bad batch | GPT-3, LLaMA |
| Warmup | Large early steps while Adam's v is unreliable | All recipes |
| β₂ = 0.95 | Stale step-size estimates when gradient scale shifts | GPT-3, LLaMA |
| z-loss: add 10⁻⁴ · (log Z)² to the loss, where Z is the softmax normalizer | Output logits drifting very large | PaLM |
| QK-norm: normalize queries and keys before the dot product | Attention logits growing until softmax saturates | ViT-22B; OLMo 2 and other recent models |
| Logit soft-capping: cap · tanh(logits / cap) | Very large attention or output logits | Gemma 2 |
| No biases in linear layers | PaLM reports better stability for large models | PaLM, LLaMA |
| fp32 for softmax, norms, reductions | Overflow and lost precision (B2.7) | All recipes |

### What to monitor

- **Loss and gradient norm:** a gradient-norm surge usually comes before a loss spike.
- **Update-to-weight ratio** per layer: very large ratios mean the LR is too high for that layer.
- **Activation and logit magnitudes**, especially attention logits and the output softmax.
- **Throughput (tokens/s and MFU):** a sudden drop often means a slow or failing GPU, not a model problem.

### Infrastructure: the other kind of instability

- **Llama 3 405B** had 466 job interruptions in a 54-day window: 47 planned and 419 unexpected, mostly hardware (GPUs and their memory). Even so, it kept more than 90% effective training time.
- **What made that possible:**
  - frequent checkpointing;
  - fast automated restarts;
  - tools that find a slow or stuck GPU among thousands.

**One-line summary:** *"If my loss spikes, I'd check gradient norm and logit magnitudes first. To recover, roll back to a checkpoint before the spike and skip those batches, as PaLM did. To prevent it, use pre-norm, clipping, warmup, β₂ = 0.95, z-loss and QK-norm, plus fp32 for softmax and norms. At scale, half the battle is infrastructure: checkpoint often and restart automatically."*

## B2.9a GPU basics: why some operations are slow

A GPU has a small amount of very fast on-chip memory and a large, slower main memory. Whether an operation is limited by arithmetic or by memory traffic decides how fast it runs, and explains FlashAttention, kernel fusion and why decoding is slow.

### The memory hierarchy (A100 as the example)

| Level | Size | Bandwidth |
| --- | --- | --- |
| HBM (GPU main memory) | 40–80 GB | 1.5–2.0 TB/s |
| On-chip SRAM (shared memory) | 192 KB on each of 108 streaming multiprocessors | about 19 TB/s |

Every GPU kernel reads its inputs from HBM, computes in SRAM and registers, and writes outputs back to HBM. The A100 also does about 312 TFLOP/s of bf16 matrix math but only 19.5 TFLOP/s of other fp32 math. So a non-matmul FLOP costs about 16× more than a matmul FLOP.

### Arithmetic intensity and the roofline

```
arithmetic intensity = FLOPs performed / bytes moved to or from HBM
ridge point          = peak FLOP/s / memory bandwidth
```

- **Below the ridge:** the operation is **memory-bound**; it waits on data.
- **Above the ridge:** it is **compute-bound**; it waits on arithmetic.
- **A100 (80 GB):** 312e12 / 2.0e12 = **156 FLOPs per byte**. H100 SXM: 989e12 / 3.35e12 ≈ **295** (computed).

**Worked examples (computed), bf16 matrix multiply of (m×k)·(k×n):**

| Operation | m, k, n | Intensity (FLOPs/byte) | Bound |
| --- | --- | --- | --- |
| Big square matmul (training) | 4096, 4096, 4096 | about 1,365 | compute |
| 8 tokens through a 4096×4096 layer | 8, 4096, 4096 | about 8 | memory |
| 1 token through the same layer (decoding) | 1, 4096, 4096 | about 1 | memory |
| Elementwise ops (GELU, adding a residual, dropout) | — | below 1 | memory |

This is why training with large batches can reach 40–55% MFU, while generating one token at a time leaves the arithmetic units mostly idle (Block 5).

### What follows from this

- **Kernel fusion:** combine several elementwise steps into one kernel, so the data makes one trip to HBM instead of several. `torch.compile` does much of this automatically.
- **FlashAttention:** attention's T×T score matrix is memory-bound to write and read. FlashAttention computes attention in tiles inside SRAM and never writes that matrix to HBM. It is exact, and its paper reports a 7.6× speedup of attention on GPT-2. FlashAttention-2 reaches up to 225 TFLOP/s per A100 in end-to-end training (72% MFU).
- **Triton:** a Python-like language for writing custom GPU kernels without CUDA. CS336 has students write FlashAttention-2 in it.
- **Why bf16 helps twice:** half the bytes per value doubles arithmetic intensity, and the tensor cores are much faster at it.

**One-line summary:** *"Compare an op's FLOPs per byte with the GPU's ridge point, about 156 on an A100. Big matmuls are compute-bound; elementwise ops, attention's score matrix and single-token decoding are memory-bound. The fixes are fusion, tiling into SRAM as FlashAttention does, and bigger batches."*

## B2.9 Memory and compute accounting (back-of-envelope)

A common exercise is sizing a run on paper. You need four numbers: bytes per parameter, activation memory, FLOPs, and utilization (MFU).

![7B training memory, unsharded vs ZeRO-3](images/05-training-memory.png)

### 1. Model state: 16 bytes per parameter

```
bf16 weights 2 + bf16 grads 2 + fp32 master weights 4 + Adam m 4 + Adam v 4 = 16 bytes / parameter
```

This is the ZeRO paper's 2Ψ + 2Ψ + 12Ψ = 16Ψ for Ψ parameters. For 7B parameters that is 112 GB (computed), before a single activation. Inference needs only the 2-byte weights: 14 GB, plus the KV cache, which Block 5 (serving) covers.

### 2. Activations: they scale with batch × sequence length

Korthikanti et al. (2022) give activation memory per transformer layer, in bytes, with no recompute:

```
activations per layer ≈ s · b · h · (34 + 5 · a · s / h)      s = sequence length, b = micro-batch, h = hidden size, a = heads
```

The 5as/h term is the stored s×s attention scores. FlashAttention never stores those, so it leaves about 34·s·b·h.

**Worked example (computed):** a 7B-shaped model with h = 4096, a = 32, 32 layers, one 4,096-token sequence.

- With stored attention scores: about 3.25 GB per layer, so **104 GB** for 32 layers.
- Without them (FlashAttention): about 0.57 GB per layer, so **18 GB**.

**Activation (gradient) checkpointing:** store only each layer's input (2·s·b·h bytes, about 1.1 GB for all 32 layers here) and recompute the rest during the backward pass.

- **Cost:** about one extra forward pass, roughly 33% more compute.
- **Theory:** Chen et al. (2016) show memory can drop to O(√n) for n layers.
- **Better:** *selective* recomputation (Korthikanti et al.) recomputes only the cheap but memory-heavy attention parts. With sequence parallelism, it cut activation memory about 5× and removed over 90% of recompute overhead.

### 3. FLOPs and time

```
C = 6 · N · D                         (B2.4)
time = C / (number of GPUs · peak FLOP/s · MFU)
```

**Worked example (computed), TinyLM:** 33.0M parameters × 660M tokens gives C = 1.31×10¹⁷ FLOPs. On one A100 (312 TFLOP/s bf16) at 40% MFU: 1.31×10¹⁷ / (312×10¹² × 0.4) ≈ 1,047 s, about **17.5 minutes**.

**Worked example (computed), an 8B model on 15T tokens:** C = 7.2×10²³ FLOPs. That is about **506k H100 GPU-hours** at 40% MFU. Real runs need more, because of restarts, evaluation and lower utilization in practice.

### 4. MFU: how well you use the hardware

PaLM defined Model FLOPs Utilization:

```
MFU = (observed tokens per second × 6N) / (peak FLOP/s of all chips)
```

- **Model FLOPs only:** MFU counts just the FLOPs the model needs. Recomputation doesn't count, so you can't inflate it.
- **HFU (hardware FLOPs utilization)** does count recompute. PaLM 540B reached 46.2% MFU and 57.8% HFU.
- **Reference points:**
  - Megatron-LM: 52% of peak on 3,072 GPUs.
  - Korthikanti et al.: 54.2% MFU.
  - Llama 3 405B: 38–43% MFU.
  - CS336: 50% or more counts as good.

**One-line summary:** *"16 bytes per parameter for mixed-precision Adam, so 7B is 112 GB before activations, which already doesn't fit on one 80 GB GPU. Activations scale with batch × sequence; FlashAttention removes the s² term and checkpointing trades about 33% compute for memory. Time = 6ND / (GPUs × peak × MFU), with MFU typically 40–55%."*

## B2.10 Distributed training: DP, ZeRO/FSDP, TP, PP, SP/CP, EP

No single GPU holds a modern LLM's training state (B2.9), and no single GPU is fast enough. Training is split along several axes at once, and each split has a communication cost. The key thing to know is **what each split shards and what it communicates**.

![the four parallelism dimensions](images/06-parallelism.png)

### Communication primitives (know these four)

- **All-reduce:** every GPU ends with the sum of all GPUs' tensors. This is how gradients are averaged.
- **Reduce-scatter:** each GPU ends with the sum of *one shard*.
- **All-gather:** each GPU ends with all shards concatenated.
- **The identity:** all-reduce = reduce-scatter + all-gather. A ring all-reduce sends about 2·(N−1)/N times the data per GPU, nearly independent of the GPU count N. That's why data parallelism scales.

### Data parallel and ZeRO / FSDP

- **Plain DP (PyTorch DDP):** every GPU holds the full model and optimizer and processes a different micro-batch. Gradients are all-reduced, overlapped with the backward pass. The memory cost is 16Ψ per GPU, so it alone can't fit a 7B model on one GPU.
- **ZeRO** (Rajbhandari et al. 2020) removes that redundancy by sharding across the N\_d data-parallel GPUs:

| Stage | What is sharded | Memory per GPU (Ψ params) | Communication vs DP |
| --- | --- | --- | --- |
| ZeRO-1 | Optimizer states (12Ψ) | 4Ψ + 12Ψ/N\_d, up to 4× smaller | same |
| ZeRO-2 | + gradients | 2Ψ + 14Ψ/N\_d, up to 8× smaller | same |
| ZeRO-3 | + parameters | 16Ψ/N\_d, N\_d× smaller | about 1.5× |

- **ZeRO-3 at work:** before each layer runs, its parameters are all-gathered; after it runs, they are freed. **PyTorch FSDP** is the same idea, and Llama 3 used FSDP as its data-parallel dimension.
- **Worked example (computed):** 7B with ZeRO-3 across 8 GPUs gives 112 / 8 = **14 GB per GPU**.

**Offloading: using CPU memory and disk when GPUs run short.**

- **ZeRO-Offload** (Ren et al. 2021) keeps the fp32 optimizer state on the CPU and runs the Adam step there, while the GPU does forward and backward passes. That lets one GPU train much larger models (the paper trains 13B on a single V100), at some cost in speed.
- **ZeRO-Infinity** (Rajbhandari et al. 2021) extends this to NVMe disks.
- **When it's worth it:** few GPUs and a model that otherwise doesn't fit, typically fine-tuning. At pretraining scale, the CPU link is too slow, so sharding across GPUs is preferred.

### Tensor parallel (Megatron-LM)

- **How it splits:** each layer's matrices are split across GPUs.
  - MLP: the first matrix is split by columns, so each GPU computes part of the hidden units with no communication. The second is split by rows, and one all-reduce sums the partial outputs.
  - Attention: heads are divided among GPUs.
- **Cost:** two all-reduces per layer in the forward pass, on the critical path. That needs very fast links, so TP stays inside a node (NVLink), typically 8 GPUs (Narayanan et al. 2021).
- **Sequence parallelism** (Korthikanti et al. 2022): the parts TP doesn't split (LayerNorm, dropout) are split along the sequence instead, and the all-reduce becomes reduce-scatter + all-gather. The same traffic, but activations are no longer duplicated.

### Pipeline parallel

![pipeline schedule and bubble](images/07-pipeline-bubble.png)

- **How it splits:** layers are divided into K stages on different GPUs, and each batch is split into M micro-batches that flow through like an assembly line.
- **The bubble:** idle time at the start and end. GPipe shows it is O((K−1)/(M+K−1)) and negligible when M ≥ 4K.
- **Cheaper schedules:**
  - **1F1B** interleaves forwards and backwards, so fewer activations are held at once.
  - **Interleaved 1F1B** (Narayanan et al.) gives each GPU several smaller stages, which shrinks the bubble further at the cost of more communication.
- **Cost:** only activations at stage boundaries are sent (point-to-point), so PP works across nodes.

### Context parallel and expert parallel

- **Context parallel (CP):** for long sequences, the sequence is split across GPUs, which exchange keys and values to compute attention (ring attention is one form). Llama 3 added CP for its long-context stage.
- **Expert parallel (EP):** for MoE (Block 1), different experts live on different GPUs, and tokens are routed with all-to-all communication. DeepSeek-V3 and Mixtral-style models rely on it.

### Putting it together

Llama 3 405B used **4D parallelism**, ordered from the most to the least communication-hungry:

```
[TP inside a node] → [CP] → [PP across nodes] → [DP/FSDP outermost]
```

**Rule of thumb:** put the chattiest split on the fastest links. Start with FSDP. Add TP when a single layer or its activations don't fit. Add PP when the model doesn't fit even with TP inside a node. Add CP for very long sequences, and EP for MoE.

**One-line summary:** *"DP replicates and all-reduces gradients; ZeRO/FSDP shards optimizer state, gradients and finally parameters, so 7B drops to 14 GB per GPU on 8 GPUs. TP splits matrices and all-reduces every layer, so it stays on NVLink. PP splits layers and pays a bubble of (K−1)/(M+K−1), so use many micro-batches. CP splits sequences; EP splits experts."*

## B2.11 Evaluating a base model

A pretrained base model is judged two ways: intrinsic metrics (loss on held-out text) that move smoothly, and downstream benchmarks that are what people care about but are noisy and gameable. Chat-model evaluation (LLM-as-judge, human preference) is in Block 3.

### Intrinsic metrics

- **Held-out loss and perplexity** (B2.1): smooth and cheap. This is what scaling laws fit.
- **Bits per byte** makes models with different tokenizers comparable. The Pile paper's conversion:

```
bpb = (L_T / L_B) · loss / ln 2        L_T / L_B = tokens per byte (0.29335 for GPT-2's tokenizer on the Pile)
```

- **Domain-split loss:** loss on code, math, web, and other domains separately. This tells you which parts of the mix are working.

### Downstream benchmarks (base-model style)

| Benchmark | Tests | Format |
| --- | --- | --- |
| MMLU | Knowledge across 57 subjects | 4-way multiple choice |
| HellaSwag | Commonsense sentence completion | Choose the ending |
| ARC (Easy, Challenge) | Grade-school science | Multiple choice |
| GSM8K, MATH | Math word problems, competition math | Generate, check final answer |
| HumanEval, MBPP | Python code | Generate, run unit tests (pass@k) |

**Two ways to score a base model:**

1. **Log-likelihood ranking:** compute the probability the model assigns to each answer option, often length-normalized, and pick the highest. No generation needed, and it works on small models. This is how tools like EleutherAI's lm-evaluation-harness score multiple choice.
2. **Generation:** let the model write an answer, then check it by exact match or by running tests. Needed for math and code.

**Few-shot prompting:** put k worked examples in the prompt (GPT-3's setup). Results can shift with the prompt format, the number of shots and the answer format, so compare models under the same harness.

### Common pitfalls

- **Contamination:** test items in the training data inflate scores. Decontaminate by n-gram overlap (B2.3, Stage 6), and report results on a clean subset.
- **"Emergence" may be the metric:** Schaeffer et al. (2023) argue that many sudden jumps come from discontinuous metrics such as exact match. Under continuous metrics like per-token log-likelihood, the same models improve smoothly.
- **Small models are noisy on hard benchmarks:** near-chance accuracy hides real progress. Track loss on the benchmark's correct answers instead.
- **Predicting downstream performance:** Llama 3 fit a two-step model. First, compute predicts the negative log-likelihood of correct answers. Then that predicts accuracy. They used it to forecast the 405B model's reasoning score from much smaller runs.

**One-line summary:** *"During pretraining I'd watch held-out loss by domain, plus a few benchmarks scored by log-likelihood, since that's smooth even for small models. Before trusting any score I'd check for contamination, and I'd remember that apparent emergence can be an artifact of exact-match metrics."*

## B2.12 Continued pretraining, domain adaptation and long context

Most applied work doesn't pretrain from scratch. It continues pretraining an open model on new data: a domain, a language, or longer documents. The same objective (next-token loss) is used; what changes is the data, the learning-rate plan and the guard against forgetting.

### Domain- and task-adaptive pretraining (DAPT, TAPT)

- **The finding:** Gururangan et al. (2020), "Don't Stop Pretraining", continued pretraining RoBERTa on unlabeled text from four domains: biomedical, computer science, news and reviews. It improved downstream tasks in every domain, in both high- and low-resource settings.
- **TAPT:** continued pretraining on the task's own unlabeled text is far cheaper, and still helps. DAPT followed by TAPT worked best.
- **When to reach for it:** a domain with lots of unlabeled text and vocabulary the base model rarely saw (legal, clinical, scientific, internal documents). Fine-tuning alone (Block 3) teaches format and behaviour, but adds knowledge less efficiently.

### Doing continued pretraining without breaking the model

Ibrahim et al. (2024) studied the recipe for continuing to pretrain LLMs on new data. They found that a simple combination matches retraining from scratch on all the data, at a fraction of the compute:

1. **Re-warm** the LR back up (the old run ended near zero).
2. **Re-decay** it on the new data.
3. **Replay** a share of the original data to limit forgetting.

**Other guards:**

- **Watch general benchmarks** alongside domain ones. Forgetting shows up as falling general scores.
- **A new language or script** may need tokenizer extension: new tokens with newly initialized embeddings, which in turn need more training.
- **WSD schedules** (B2.6) make this easier: resume from a checkpoint saved before the decay.

### Long-context extension

**Why it's a separate stage:** attention cost grows with sequence length squared, and most documents are short. So models are pretrained at 4K–8K tokens and extended at the end.

**Llama 3's recipe:** after the main 8K-context run, it extended to 128K in **six stages**, using about 800B tokens. Each step up came only after short-context performance had fully recovered and the model passed needle-in-a-haystack tests at that length. Context parallelism (B2.10) made the long sequences fit.

**The positional part (RoPE, Block 1):** rotations at the new lengths must stay within what the model saw in training.

- **Position interpolation** (Chen et al. 2023): squeeze new positions into the trained range, then briefly fine-tune.
- **Raise the RoPE base ("ABF"):** slower rotations reach further. Llama 3 uses a base of 500,000.
- **YaRN:** scales frequency bands differently, so high-frequency (local) detail is kept.

**The data part:** upsample genuinely long documents (books, code repositories, long papers), and keep short data in the mix so short-context quality holds.

**How to evaluate it:**

- **Needle-in-a-haystack:** retrieve a planted fact at every depth and length.
- **Harder suites such as RULER:** multi-hop tracing and aggregation, where many models' effective context turns out shorter than advertised.

**One-line summary:** *"For a new domain I'd continue pretraining with LR re-warm and re-decay plus replay of general data, then fine-tune. For long context: extend at the end in stages, adjust RoPE (base frequency or interpolation), upsample long documents, and confirm both needle tests and short-context benchmarks."*

## B2.13 Code: tested, runnable numpy

Everything below runs with plain Python and numpy (`python block2_code.py`). The numbers quoted in this block come from this script or from the earlier one behind B2.1–B2.2. Each part is small enough to rewrite on a whiteboard.

```python
import hashlib, math, re
import numpy as np

# 1. Size a run: parameters, Chinchilla tokens, FLOPs, time
def params(d=512, L=6, heads=8, kv_heads=2, d_ff=1376, V=32000):
    dk = d // heads
    attn = d * d + 2 * d * kv_heads * dk + d * d      # Wq, Wk + Wv (GQA), Wo
    per_block = attn + 3 * d * d_ff + 2 * d           # + SwiGLU MLP + 2 RMSNorm gains
    return L * per_block + d, V * d                   # non-embedding (+ final norm), embedding

def plan(N, tokens_per_param=20, gpus=1, peak=312e12, mfu=0.4):
    D = tokens_per_param * N
    C = 6 * N * D
    return D, C, C / (gpus * peak * mfu)

ne, emb = params()
N = ne + emb
D, C, sec = plan(N)
print(f"TinyLM N={N:,}  D={D:.3e}  C={C:.3e}  time={sec:.0f}s")

# 2. Precision traps
print("fp16(1e-8) =", np.float16(1e-8))
bf16 = lambda x: (np.array(x, np.float32).view(np.uint32) & 0xFFFF0000).view(np.float32)  # truncation
print("bf16(1+1e-3) =", bf16(1 + 1e-3), "  fp16(1+1e-3) =", np.float16(1 + 1e-3))

# 3. MinHash + LSH for near-duplicate detection
def shingles(s, k=3):
    w = re.findall(r"\w+", s.lower())
    return {" ".join(w[i:i + k]) for i in range(len(w) - k + 1)}

def minhash(S, n=100):
    return np.array([min(int(hashlib.md5(f"{i}|{x}".encode()).hexdigest(), 16) for x in S)
                     for i in range(n)])

a = "the quick brown fox jumps over the lazy dog near the river bank today"
b = "the quick brown fox jumps over the lazy dog near the river bank yesterday"
A, B = shingles(a), shingles(b)
true_j = len(A & B) / len(A | B)
est_j = (minhash(A) == minhash(B)).mean()
print(f"Jaccard true={true_j:.3f} MinHash est={est_j:.3f}")
p_candidate = lambda J, b, r: 1 - (1 - J ** r) ** b
for J in (0.3, 0.5, 0.8):
    print(f"J={J}: P(candidate | b=20, r=5) = {p_candidate(J, 20, 5):.3f}")

# 4. LR schedules
def cosine(t, T, warm, peak=1.0, floor=0.1):
    if t < warm:
        return peak * t / warm
    return floor + (peak - floor) * 0.5 * (1 + math.cos(math.pi * (t - warm) / (T - warm)))

def wsd(t, T, warm, decay_frac=0.15, peak=1.0):
    start = T * (1 - decay_frac)
    if t < warm:
        return peak * t / warm
    return peak if t < start else peak * (T - t) / (T - start)

print("cosine at 50%:", round(cosine(50, 100, 5), 3), " WSD at 50%:", wsd(50, 100, 5))

# 5. One AdamW step
def adamw_step(w, g, m, v, t, lr=1e-3, b1=0.9, b2=0.95, eps=1e-8, wd=0.1):
    m = b1 * m + (1 - b1) * g
    v = b2 * v + (1 - b2) * g * g
    mh, vh = m / (1 - b1 ** t), v / (1 - b2 ** t)
    return w - lr * (mh / (np.sqrt(vh) + eps) + wd * w), m, v

w, m, v = adamw_step(np.array([1.0, -2.0]), np.array([0.5, 0.1]), np.zeros(2), np.zeros(2), t=1)
print("AdamW:", w.round(4))

# 6. Global-norm gradient clipping
def clip(grads, max_norm=1.0):
    norm = math.sqrt(sum(float((g ** 2).sum()) for g in grads))
    scale = min(1.0, max_norm / (norm + 1e-6))
    return [g * scale for g in grads], norm

gs, n = clip([np.array([3.0, 4.0]), np.array([0.0])])
print(f"clip: norm={n:.1f} -> {np.sqrt(sum((g**2).sum() for g in gs)):.3f}")

# 7. Training memory and pipeline bubble
print("7B AdamW state:", 16 * 7e9 / 1e9, "GB; ZeRO-3 over 8 GPUs:", 16 * 7e9 / 8 / 1e9, "GB")
bubble = lambda K, M: (K - 1) / (M + K - 1)
print("bubble K=4:", [round(bubble(4, M), 3) for M in (1, 4, 16, 64)])
```

**Output:**

```
TinyLM N=33,004,032  D=6.601e+08  C=1.307e+17  time=1047s
fp16(1e-8) = 0.0
bf16(1+1e-3) = 1.0   fp16(1+1e-3) = 1.001
Jaccard true=0.846 MinHash est=0.840
J=0.3: P(candidate | b=20, r=5) = 0.047
J=0.5: P(candidate | b=20, r=5) = 0.470
J=0.8: P(candidate | b=20, r=5) = 1.000
cosine at 50%: 0.587  WSD at 50%: 1.0
AdamW: [ 0.9989 -2.0008]
clip: norm=5.0 -> 1.000
7B AdamW state: 112.0 GB; ZeRO-3 over 8 GPUs: 14.0 GB
bubble K=4: [0.75, 0.429, 0.158, 0.045]
```

**What to practise writing from memory:** the AdamW step (part 5), global-norm clipping (part 6), the two schedules (part 4) and the 6ND sizing (part 1). MinHash/LSH (part 3) is the usual "design a dedup pipeline" follow-up. Be ready to explain why banding turns similarity into an S-shaped probability: b = 20, r = 5 gives 4.7% at J = 0.3, 47% at J = 0.5 and about 100% at J = 0.8.

## B2.14 Explain it aloud: questions and model answers

These questions test the whole block. Answer each out loud in under two minutes. The section that holds the full answer is in brackets.

### Concept checks

1. **Why next-token prediction, and why not MLM, for generative LLMs?** (B2.1) CLM trains on every position, and its training matches generation exactly. MLM sees both sides, so it suits encoders, but it trains on only about 15% of positions and can't generate left to right.
2. **What is perplexity, and why compare models in bits per byte?** (B2.1, B2.11) Perplexity is exp(mean token loss): the effective number of choices per token. Its value depends on the tokenizer. Bits per byte normalizes by text length in bytes, so models with different tokenizers become comparable.
3. **What does Chinchilla say, and why do Llama models break it?** (B2.4) For a fixed compute budget, scale parameters and tokens equally, about 20 tokens per parameter. Llama trains small models far longer (8B on 15T tokens, about 1,875 per parameter) because inference cost depends on model size and dominates over the model's life.
4. **Why does deduplication matter?** (B2.3) Duplicates waste compute and drive memorization (10× more verbatim output in Lee et al.), and they leak test data. Use exact hashing plus MinHash/LSH for near-duplicates.
5. **bf16 vs fp16?** (B2.7) Both use 16 bits. bf16 has fp32's exponent range, so no loss scaling, but less precision. fp16 has more precision but overflows at 65,504 and underflows small gradients, so it needs loss scaling.

### Back-of-envelope (show the arithmetic)

6. **How much memory to train a 7B model with Adam, and how would you fit it on 8×80 GB GPUs?** (B2.9, B2.10) 16 bytes per parameter gives 112 GB, before activations. ZeRO-3/FSDP over 8 GPUs gives 14 GB each. Add activation checkpointing and FlashAttention for activations.
7. **How long does it take to train an 8B model on 15T tokens with 1,024 H100s?** (B2.9) C = 6 × 8e9 × 15e12 = 7.2e23 FLOPs. Each GPU delivers 989e12 × 0.4 ≈ 4e14 FLOP/s, so 1,024 GPUs give about 4.05e17 FLOP/s. 7.2e23 / 4.05e17 ≈ 1.8M seconds, about **21 days**.
8. **Compute-optimal size for 10²² FLOPs?** (B2.4) N = √(C/120) = √(8.3e19) ≈ 9.1B parameters, and D = 20N ≈ 183B tokens.

### Debugging and judgment

9. **Your loss spikes at step 80k. What do you do?** (B2.8) Check gradient norm, LR and logit magnitudes. Roll back about 100 steps and skip the batches around the spike. If it recurs, lower the LR and add QK-norm or z-loss. Check whether one data source started at that point.
10. **MFU dropped from 45% to 30% overnight. Why?** (B2.8, B2.9) Most likely a straggler: a slow GPU, a bad link, or throttling. Other causes: data-loader stalls, or a configuration change such as a smaller micro-batch giving a bigger pipeline bubble. Profile per rank before touching the model.
11. **You must adapt a model to a domain with 50B tokens of in-house text. Plan it.** (B2.3, B2.12) Clean and deduplicate the data and decontaminate it against your evals. Continue pretraining with LR re-warm and re-decay plus about 5–10% general replay. Watch general benchmarks for forgetting. Then instruction-tune (Block 3). Compare the result against plain fine-tuning or RAG (a later block) before committing compute.
12. **When would you choose TP vs PP vs FSDP?** (B2.10) Start with FSDP. Add TP inside a node when layers or activations don't fit. Add PP across nodes when the model still doesn't fit, with enough micro-batches to keep the bubble small.

### Quick research-literacy checks

- *What is µP for?* Hyperparameter transfer across widths.
- *Why WSD?* Reusable checkpoints across token budgets, plus a clean annealing phase.
- *What's Muon?* Orthogonalized momentum for matrix weights, about 2× compute efficiency over AdamW reported.
- *Is emergence real?* Partly a metric artifact (Schaeffer et al.).

## B2.15 One-page cheat sheet

```
OBJECTIVE   loss = −(1/T) Σ log p(x_t | x_<t)     PPL = exp(loss)     bpb = (tokens/byte) · loss / ln 2
COMPUTE     C ≈ 6 N D   (2N forward + 4N backward per token)
CHINCHILLA  scale N and D equally; ~20 tokens/param; N = √(C/120), D = 20N
            L(N,D) = 1.69 + 406.4/N^0.34 + 410.7/D^0.28
PRACTICE    over-train small models for cheap inference (Llama 3 8B: 15T tokens ≈ 1,875/param)
REPEATS     ≤ 4 epochs of repeated data ≈ unique data (Muennighoff)
DATA        extract → lang-ID → heuristics → quality classifiers → dedup (exact + MinHash/LSH)
            → decontaminate (13-gram) → mix → anneal on high-quality data at the end
LSH         P(candidate) = 1 − (1 − J^r)^b
ADAMW       β = (0.9, 0.95), ε = 1e-8, wd 0.1, clip 1.0; peak LR falls as models grow
LION        sign(momentum mix), one state; LR 3–10× lower, wd 3–10× higher than AdamW
SCHEDULE    warmup → cosine to ~10%   or   warmup → stable → short decay (WSD)
MEMORY      16 bytes/param (2 + 2 + 4 + 4 + 4); 7B → 112 GB; ZeRO-3 on 8 GPUs → 14 GB each
ACTIVATIONS per layer ≈ s·b·h·(34 + 5as/h) bytes; FlashAttention drops the 5as/h term
TIME        C / (GPUs × peak × MFU);  A100 312 TF bf16, H100 989 TF dense bf16;  MFU 40–55% is good
GPU         intensity = FLOPs/byte; A100 ridge ≈ 156 → big matmul compute-bound, decode/elementwise memory-bound
PRECISION   bf16 = fp32 range, 7-bit mantissa; fp16 max 65504 → loss scaling; fp32 master weights
            fp8: E4M3 (±448) forward, E5M2 (±57344) gradients; per-block scales
STABILITY   pre-norm, clip, warmup, β₂ 0.95, z-loss, QK-norm, no biases; rollback + skip batches
PARALLEL    DP (all-reduce grads) | ZeRO 1/2/3 (shard opt / +grads / +params) | TP (in node)
            PP (bubble (K−1)/(M+K−1)) | SP/CP (sequence) | EP (experts)
CONTINUED   re-warm + re-decay LR + replay general data; long context: staged, RoPE base ↑, long docs
```

**Five numbers to know cold:** 6ND · 20 tokens per parameter · 16 bytes per parameter · β₂ = 0.95 · MFU around 40–50%.

## B2.16 Self-check quiz

Try each before reading the answer key below.

1. A model's mean token loss is 2.3 nats. What is its perplexity?
2. Why does a model trained with causal LM loss get a training signal from every position, but an MLM only from about 15%?
3. How many training FLOPs does a 70B model on 2T tokens take?
4. Under the 20× rule, what model size fits a 6×10²³ FLOP budget?
5. You find the same boilerplate paragraph in 2 million documents. Which pipeline stage should catch it, and with what technique?
6. In fp16, what happens to a gradient of 10⁻⁸, and what fixes it?
7. Why do we keep an fp32 copy of the weights when training in bf16?
8. With ZeRO-2 on 16 GPUs, how many bytes per parameter does each GPU hold for model state?
9. A pipeline has 8 stages and 8 micro-batches. What fraction of time is idle?
10. Which split — TP or PP — should cross node boundaries, and why?
11. What two things does WSD give you that cosine doesn't?
12. Your continued-pretraining run on legal text boosts legal QA but drops MMLU by 6 points. Name two fixes.

### Answer key

1. exp(2.3) ≈ **10.0**.
2. CLM predicts every next token, so every position has a target. MLM computes loss only on the masked positions.
3. 6 × 70e9 × 2e12 = **8.4×10²³ FLOPs**.
4. N = √(6e23 / 120) = √(5e21) ≈ **70.7B** parameters, trained on about 1.4T tokens. That's Chinchilla's own size.
5. Deduplication. Exact hashing of lines or paragraphs (like Llama 3's line-level dedup) catches it; MinHash catches near-copies.
6. It underflows to **0**. Loss scaling fixes it: multiply the loss by S before the backward pass and divide the gradients by S afterwards. Or switch to bf16.
7. bf16 has only 7 mantissa bits, so a small update such as 1 + 0.001 rounds back to 1. The fp32 master copy accumulates small updates correctly.
8. 2 (bf16 weights) + 14/16 (gradients + optimizer state, sharded) = **2.875 bytes**.
9. (8 − 1) / (8 + 8 − 1) = 7/15 ≈ **47%**. Use more micro-batches or interleaving.
10. **PP.** It only sends activations at stage boundaries, point to point. TP needs all-reduces inside every layer, so it must stay on fast in-node links.
11. Checkpoints that can be branched into finished models at many token budgets (and continued later), and a short decay phase that doubles as high-quality annealing.
12. Replay general data in the mix (and, if you can, re-warm and re-decay the LR more gently, with a lower peak). Also consider stopping earlier, or using a smaller learning rate.

## Sources

Numbers marked "computed" come from the B2.13 script. Everything else is from these papers and pages.

**Course material**

- [Stanford CS336: Language Modeling from Scratch](https://stanford-cs336.github.io/spring2025/) (lectures 2, 9, 11, 13–14: resource accounting, scaling laws, data, filtering and dedup)

**Scaling laws**

- [Kaplan et al. 2020, Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361)
- [Hoffmann et al. 2022, Training Compute-Optimal LLMs (Chinchilla)](https://arxiv.org/abs/2203.15556)
- [Muennighoff et al. 2023, Scaling Data-Constrained Language Models](https://arxiv.org/abs/2305.16264)
- [McCandlish et al. 2018, An Empirical Model of Large-Batch Training](https://arxiv.org/abs/1812.06162)
- [Schaeffer et al. 2023, Are Emergent Abilities a Mirage?](https://arxiv.org/abs/2304.15004)

**Model reports**

- [Brown et al. 2020, GPT-3](https://arxiv.org/abs/2005.14165) (Appendix B training details, Appendix C contamination)
- [Touvron et al. 2023, LLaMA](https://arxiv.org/abs/2302.13971)
- [Chowdhery et al. 2022, PaLM](https://arxiv.org/abs/2204.02311) (MFU, loss spikes, z-loss)
- [Llama 3 Team 2024, The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783) and [Meta's Llama 3 announcement](https://ai.meta.com/blog/meta-llama-3/)
- [DeepSeek-AI 2024, DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)
- [OLMo et al. 2024, 2 OLMo 2 Furious](https://arxiv.org/abs/2501.00656)
- [Hu et al. 2024, MiniCPM (WSD schedule)](https://arxiv.org/abs/2404.06395)

**Data**

- [Lee et al. 2021, Deduplicating Training Data Makes Language Models Better](https://arxiv.org/abs/2107.06499)
- [Penedo et al. 2024, The FineWeb Datasets](https://arxiv.org/abs/2406.17557)
- [Wenzek et al. 2019, CCNet](https://arxiv.org/abs/1911.00359)
- [Xie et al. 2023, Data Selection via Importance Resampling (DSIR)](https://arxiv.org/abs/2302.03169)
- [Gao et al. 2020, The Pile](https://arxiv.org/abs/2101.00027) (bits-per-byte conversion)

**Optimization and numerics**

- [Loshchilov & Hutter 2019, Decoupled Weight Decay (AdamW)](https://arxiv.org/abs/1711.05101)
- [Yang et al. 2022, Tensor Programs V (µP)](https://arxiv.org/abs/2203.03466)
- [Liu et al. 2025, Muon is Scalable for LLM Training](https://arxiv.org/abs/2502.16982)
- [Pascanu et al. 2013, On the Difficulty of Training RNNs (gradient clipping)](https://arxiv.org/abs/1211.5063)
- [Micikevicius et al. 2018, Mixed Precision Training](https://arxiv.org/abs/1710.03740)
- [Shazeer & Stern 2018, Adafactor](https://arxiv.org/abs/1804.04235)

**Distributed training and memory**

- [Rajbhandari et al. 2020, ZeRO](https://arxiv.org/abs/1910.02054)
- [Huang et al. 2019, GPipe](https://arxiv.org/abs/1811.06965)
- [Narayanan et al. 2021, Efficient Large-Scale Training on GPU Clusters (Megatron-LM)](https://arxiv.org/abs/2104.04473)
- [Korthikanti et al. 2022, Reducing Activation Recomputation](https://arxiv.org/abs/2205.05198)
- [Chen et al. 2016, Training Deep Nets with Sublinear Memory Cost](https://arxiv.org/abs/1604.06174)

**Adaptation and long context**

- [Gururangan et al. 2020, Don't Stop Pretraining (DAPT/TAPT)](https://arxiv.org/abs/2004.10964)
- [Ibrahim et al. 2024, Simple and Scalable Strategies to Continually Pre-train LLMs](https://arxiv.org/abs/2403.08763)
- [Chen et al. 2023, Position Interpolation](https://arxiv.org/abs/2306.15595)
- [Peng et al. 2023, YaRN](https://arxiv.org/abs/2309.00071)
- [Hsieh et al. 2024, RULER](https://arxiv.org/abs/2404.06654)

**Added after the course cross-check (GPU basics, datasets, ICL, Lion, offloading, synthetic data)**

- [Dao et al. 2022, FlashAttention](https://arxiv.org/abs/2205.14135) and [Dao 2023, FlashAttention-2](https://arxiv.org/abs/2307.08691) (memory hierarchy, speedups)
- [Tillet et al. 2019, Triton](https://www.eecs.harvard.edu/~htk/publication/2019-mapl-tillet-kung-cox.pdf)
- [Raffel et al. 2019, T5 and C4](https://arxiv.org/abs/1910.10683); [Xue et al. 2020, mT5 and mC4](https://arxiv.org/abs/2010.11934)
- [Penedo et al. 2023, RefinedWeb](https://arxiv.org/abs/2306.01116); [SlimPajama-DC](https://arxiv.org/abs/2309.10818); [Soldaini et al. 2024, Dolma](https://arxiv.org/abs/2402.00159); [Kocetkov et al. 2022, The Stack](https://arxiv.org/abs/2211.15533); [Rae et al. 2021, Gopher](https://arxiv.org/abs/2112.11446)
- [Khan et al. 2024, IndicLLMSuite (Sangraha, Setu)](https://arxiv.org/abs/2403.06350)
- [Olsson et al. 2022, In-context Learning and Induction Heads](https://arxiv.org/abs/2209.11895); [Min et al. 2022, Rethinking the Role of Demonstrations](https://arxiv.org/abs/2202.12837); [Chan et al. 2022, Data Distributional Properties Drive Emergent In-Context Learning](https://arxiv.org/abs/2205.05055)
- [Chen et al. 2023, Symbolic Discovery of Optimization Algorithms (Lion)](https://arxiv.org/abs/2302.06675)
- [Ren et al. 2021, ZeRO-Offload](https://arxiv.org/abs/2101.06840); [Rajbhandari et al. 2021, ZeRO-Infinity](https://arxiv.org/abs/2104.07857)
- [Gunasekar et al. 2023, Textbooks Are All You Need (Phi-1)](https://arxiv.org/abs/2306.11644); [Shumailov et al. 2024, AI models collapse when trained on recursively generated data](https://www.nature.com/articles/s41586-024-07566-y); [OLMo et al. 2024, 2 OLMo 2 Furious](https://arxiv.org/abs/2501.00656) (mid-training mix)
