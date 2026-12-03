---
layout: default
title: "Block 5: Inference Efficiency"
---

# Block 5 Notes: Inference Efficiency

[← All notes](../) · [PDF](../pdfs/block-05-inference-efficiency.pdf)

## How to use these notes

Block 5 answers one question: **once a model is trained, where do inference time and memory go, and which techniques cut them without changing the answers?** After this block you should be able to:

- explain prefill vs decode, and why decode is limited by memory bandwidth, not arithmetic;
- compute KV-cache memory for any model from its config;
- say what MQA, GQA and MLA trade for a smaller cache;
- explain FlashAttention, Flash-Decoding, continuous batching, PagedAttention and speculative decoding;
- choose decoding settings (greedy, beam, temperature, top-k, top-p) for a task;
- size a serving deployment: memory per GPU, parallelism, replicas and GPU-hours per million tokens.

**Reading order (about 5–6 hours; split across two sittings if needed):**

1. B5.1–B5.3: prefill vs decode, the KV cache, shrinking the cache. About 80 minutes.
2. B5.4–B5.5: FlashAttention and Flash-Decoding, decoding strategies. About 60 minutes.
3. B5.6–B5.9: batching and paging, speculative decoding, alternatives to autoregressive Transformers, serving metrics. About 70 minutes.
4. B5.10: the practical playbook. About 50 minutes.
5. Code, then Explain it aloud, then the cheat sheet and quiz. About 60 minutes.

**Must get right:**

- The KV-cache memory formula: 2 × layers × KV heads × head size × bytes, per token
- Why decoding is memory-bound
- What GQA trades off
- Prefill vs decode

**Where this block sits.**

- **Builds on Block 1:** attention shapes, the causal mask, MHA/GQA/MQA (B6), attention sinks (A4b), the generation loop (A10).
- **Builds on Block 2:** GPU memory hierarchy, arithmetic intensity and the roofline (B2.9a), bytes per parameter, tensor and pipeline parallelism (B2.10).
- **Builds on Block 4:** weight quantization (B4.6–B4.7), multi-LoRA serving (B4.10), constrained decoding for JSON (B4.2).
- **Feeds Block 6** (retrieval latency in RAG), **Block 7** (agent latency and cost) and **Block 13** (per-stage latency budgets in system design).

**Coverage check (done before writing).** The outline was compared against Stanford CS336 lecture 10 (Inference), Stanford CME295 lectures 2, 5 and 8 (sampling; LLM systems; diffusion LLMs), the IIT Madras LLM course (week 3 decoding strategies; week 8 fast attention and fast inference) and the IIT Delhi LLM course (efficient LLMs lecture and reading list; NPTEL week 5 decoding). Topics added as a result:

- MLA, cross-layer KV sharing and local attention as cache reducers;
- the throughput–latency trade-off as batch size grows;
- Flash-Decoding;
- KV-cache quantization;
- constrained decoding inside serving engines;
- speculative-decoding variants (Medusa, tree attention, prompt lookup, lookahead decoding) and diffusion LLMs.

**Running examples:**

- **E1**, "I'm learning and I'm", generated token by token with its cache shown (B5.2).
- **E2 (TinyLM)** and Llama-2 7B and 70B: KV-cache sizes (B5.2–B5.3).
- A 7B model on one H100: the roofline numbers behind prefill, decode and batching (B5.1).

**Notation:** L = layers, h = query heads, h\_kv = KV heads, d\_k = head size, b = batch size, s = tokens in context, N = parameters. "Computed" numbers come from the B5.11 script.

## B5.1 Prefill and decode: where inference time goes

Generating text has two phases with opposite bottlenecks. **Prefill** runs the whole prompt through the model in one parallel pass and is limited by arithmetic. **Decode** produces one token per pass and is limited by how fast weights and cached keys and values can be read from GPU memory.

Recall from Block 1 (A10): under the causal mask, adding a token cannot change earlier rows, so their keys and values can be cached. Prefill builds that cache; each decode step adds one row to it.

![Prefill vs decode](images/01-prefill-vs-decode.png)

### Arithmetic intensity in plain words

Block 2 (B2.9a) defined arithmetic intensity as FLOPs per byte moved from GPU memory (HBM), and the ridge point as peak FLOP/s divided by memory bandwidth. For an H100 SXM (989 TFLOP/s dense bf16, 3.35 TB/s) the ridge is about 295 FLOPs per byte.

- **Decode at batch 1:** every weight (2 bytes in bf16) is read to do about 2 FLOPs (one multiply-add) for the one new token. That is about **1 FLOP per byte**, roughly 300× below the ridge. The arithmetic units mostly wait for memory.
- **The floor:** a 6.74B-parameter model is 13.5 GB in bf16, so one step needs at least 13.5 GB ÷ 3.35 TB/s ≈ **4.0 ms**, at most about 249 tokens/s for one sequence (computed). No kernel trick beats this; only fewer bytes (quantization, Block 4) or more tokens per read (batching, speculative decoding) do.
- **Prefill:** 2,048 prompt tokens share one read of the weights, so intensity is about 2,048 FLOPs per byte, above the ridge. It is compute-bound: about 28 ms at peak FLOP/s for a 7B model (computed; real kernels reach a fraction of peak).

Pope et al. (2022) make the same split for PaLM: at small batch sizes, loading weights dominates decode time; during prefill, attention becomes compute-limited on its matrix multiplies. They also show how big the cache gets: for a 500B+ model with multi-head attention at batch 512 and 2,048 tokens, the KV cache totals 3 TB, three times the weights.

### Batching trades per-user speed for throughput

Batching b sequences reads the weights once for b tokens, so intensity rises roughly with b. But every sequence also brings its own KV cache, which must be read every step, so the gain flattens.

![Throughput vs per-user speed by batch size](images/02-batch-tradeoff.png)

Read it from left to right: batch 1 gives one user about 230 tokens/s. Batch 64 serves 64 users at about 41 tokens/s each, 2,608 tokens/s in total. Beyond that, total throughput barely rises, because the cache reads (b × context × bytes per token) now dominate the step. These are roofline estimates (B5.11 part 2), not measurements; real systems land below them.

**One-line summary:** "Prefill processes the prompt in parallel and is compute-bound; decode emits one token per pass and is memory-bound, about 1 FLOP per byte at batch 1. Batching raises throughput until KV-cache reads dominate, at the cost of each user's tokens per second."

## B5.2 The KV cache

The KV cache stores every past token's keys and values in every layer, so each decode step computes attention only for the new token. It saves recomputation, but its size, not arithmetic, usually decides how many sequences and how long a context fit on a GPU.

### What is stored, and why only the new row is computed

- **Stored:** for each layer and each KV head, one key vector and one value vector of size d\_k per token.
- **Why it is valid:** under the causal mask, no earlier position attends to a later one, so the keys and values of earlier tokens never change (Block 1, A10).
- **What a decode step does:** project the new token to q, k and v; append k and v to the cache; attend q over the whole cache; pass the result through the FFN. The B5.11 script checks that this gives exactly the same outputs as full causal attention.

![KV cache growing per decode step](images/03-kv-cache-steps.png)

### The memory formula (must get right)

```
KV-cache bytes = 2 × L × h_kv × d_k × bytes per value × s × b
                 (K and V) (layers) (KV heads) (head size)   (tokens) (sequences)
```

**Worked examples (computed, from the published configs):**

| Model | L | h\_kv | d\_k | Cache per token (bf16) | At length |
| --- | --- | --- | --- | --- | --- |
| Llama-2 7B (MHA) | 32 | 32 | 128 | 512 KiB | 4,096 tokens: 2.0 GiB per sequence |
| Llama-2 70B (GQA) | 80 | 8 | 128 | 320 KiB | the same model with 64 KV heads would need 2,560 KiB, 8× more |
| E2 TinyLM (GQA) | 6 | 2 | 64 | 3 KiB | 2,048 tokens: 6 MiB (24 MiB with 8 KV heads) |

**What it means for one GPU (computed):** a 7B model in bf16 leaves about 66.5 GB of an 80 GB H100. At 4,096 tokens per sequence that holds about 31 sequences' caches, before activations and framework overhead. Context length and batch size compete for the same memory.

### When the cache does not fit: eviction

- **Plain sliding window:** keep only the most recent W tokens. Block 1 (A4b) showed why this fails: Xiao et al. found quality collapses once the first tokens, the attention sinks, are evicted.
- **StreamingLLM:** keep the KV of the first four tokens plus a rolling window. The authors report stable language modelling on up to 4 million tokens with Llama-2, MPT, Falcon and Pythia, and up to 22.2× faster decoding than recomputing a sliding window.
- **What eviction cannot do:** an evicted token is gone. StreamingLLM keeps the model fluent over endless streams; it does not let the model recall what was evicted.

### Quantizing the cache

The cache can be stored in fewer bits, like the weights in Block 4.

- **KIVI** quantizes the cache to 2 bits: keys per channel and values per token, because keys have outlier channels. It needs no fine-tuning, and reports about 2.6× lower peak memory (including weights), up to 4× larger batches and 2.35–3.47× higher throughput.
- **FP8 KV caches** are a common option in serving engines (common practice; check your engine's documentation for supported formats).

**One-line summary:** "The KV cache stores K and V for every past token in every layer, so decode only computes the new token. Its size is 2 × layers × KV heads × head size × bytes per token, about 0.5 MB per token for Llama-2 7B, and it, not compute, limits batch size and context."

## B5.3 Shrinking the cache by design: MQA, GQA, MLA, cross-layer and local attention

The cache grows with layers × KV heads × head size, so architecture choices that cut any of those are the biggest single lever on serving memory. Recall from Block 1 (B6): GQA lets groups of query heads share one key-value head. Here is what that buys at serving time, and the newer ways to go further.

![MHA, GQA, MQA and MLA cache per token](images/04-kv-heads.png)

| Method | What is cached per token | Cache vs MHA | Trade-off | Used by |
| --- | --- | --- | --- | --- |
| MQA (Shazeer 2019) | 1 K/V head, shared by all query heads | h× smaller (64× for a 64-head model) | The paper reports much faster decoding with only minor quality loss; the GQA paper notes quality drops and training instability | PaLM |
| GQA (Ainslie et al. 2023) | h\_kv K/V heads, one per group | h / h\_kv × smaller (8× for Llama-2 70B) | Quality close to MHA at speed close to MQA; an existing MHA checkpoint can be uptrained with 5% of its pretraining compute | Llama 2 (34B, 70B), Llama 3, Mistral, Qwen2 |
| MLA (DeepSeek-V2) | One low-rank latent of keys and values (512 values) plus a small shared RoPE key (64) | 576 values per layer vs 32,768 for MHA with 128 heads of 128 | Extra projections; up-projections are absorbed into neighbouring matrices so full K and V are never built | DeepSeek-V2, DeepSeek-V3 |
| Cross-layer attention (Brandon et al. 2024) | K/V shared by adjacent layers | Another 2× on top of MQA | Nearly the same accuracy as plain MQA in their experiments | Research models |
| Local (sliding-window) layers | Only the last W tokens in local layers | Bounded by W, not by context length | Distant tokens are reachable only through global layers or stacking | Mistral 7B (window 4,096); Gemma 3 (5 local layers with a 1,024 window per global layer) |

**What the papers report at system level:**

- DeepSeek-V2's MLA cut the KV cache by 93.3% compared with DeepSeek 67B and raised maximum generation throughput 5.76×.
- Pope et al. found that multi-query attention, partitioned well across chips, enables up to 32× longer contexts for PaLM inference.

**How to choose (common practice):** GQA is the default for new dense models because it keeps MHA quality; MLA trades extra engineering for a much smaller cache; local layers suit long contexts where most layers need only recent tokens. KV-cache quantization (B5.2) stacks with all of these.

**One-line summary:** "MQA shares one K/V head across all query heads, GQA shares one per group, and MLA caches a compressed latent instead of K and V. Each shrinks the cache that limits batch size and context; GQA keeps quality close to MHA, which is why most open models use it."

## B5.4 FlashAttention and Flash-Decoding

Both kernels compute **exact** attention. They are faster because they move fewer bytes between GPU memory and the chip, not because they skip any arithmetic.

**Recall from Block 2 (B2.9a):** attention's T × T score matrix is memory-bound to write and read. FlashAttention computes attention in tiles held in on-chip SRAM and never writes that matrix to HBM; its paper reports a 7.6× speedup of the attention computation on GPT-2. FlashAttention-2 reaches up to 225 TFLOP/s per A100 in end-to-end training, 72% model FLOPs utilization.

### The trick that makes tiling exact: online softmax

Softmax needs the maximum and the sum over a whole row, but a tile sees only part of the row. Milakov and Gimelshein (2018) showed the max and normalizer can be computed in one pass by rescaling the running sum whenever a new maximum appears. FlashAttention applies the same rescaling to the partial output:

```
for each key/value block:
  m_new = max(m, max(s_block))                          running max
  ℓ_new = ℓ · exp(m − m_new) + Σ exp(s_block − m_new)     running sum, rescaled
  o_new = o · exp(m − m_new) + exp(s_block − m_new) · V_block
output = o / ℓ                                         divide once at the end
```

![FlashAttention tiling and Flash-Decoding](images/05-flash-attention-decoding.png)

### Why decoding needs Flash-Decoding

FlashAttention parallelizes over batch size and query length. In decoding the query length is 1, so at small batch sizes it occupies only a small part of the GPU; the authors of Flash-Decoding note that at batch size 1 it uses less than 1% of the GPU. Long contexts make this worse, because they force smaller batches.

**Flash-Decoding** adds parallelism over the cache's length:

1. Split the keys and values into chunks (views, no copying).
2. Run attention of the one query against each chunk in parallel, saving each chunk's output and its log-sum-exp.
3. Rescale each chunk's output by its log-sum-exp and add them up.

The authors report up to 8× faster decoding for very long sequences on CodeLlama 34B, measured from 512 to 64k tokens. The B5.11 script checks that combining 8 chunks this way gives exactly the full-softmax result.

**Trap:** calling FlashAttention or Flash-Decoding an approximation. Both are exact; they change the order of computation and the memory traffic, not the result (up to floating-point rounding).

**One-line summary:** "FlashAttention tiles attention through on-chip SRAM and uses an online softmax, a running max and sum, so the T × T matrix never reaches HBM. Flash-Decoding applies the same rescaling across chunks of the KV cache so a single decoding query can use the whole GPU. Both are exact."

## B5.5 Decoding strategies

The model outputs a probability distribution; the decoding rule picks a token from it. **Greedy and beam search** look for the most probable text; **sampling with temperature, top-k and top-p** trades a little probability for variety. The right choice depends on whether the task has one correct answer.

Recall from Block 1 (A10, step 5): softmax turns logits into probabilities, and dividing logits by a temperature below 1 sharpens the distribution. Below, Block 1's four toy logits get four more candidates, so the probabilities differ from Block 1's table.

![Temperature, top-k and top-p on toy logits](images/06-sampling.png)

**Worked numbers (computed, B5.11 part 5):**

- **Temperature:** p("going") is 0.490 at T = 0.7, 0.394 at T = 1.0 and 0.304 at T = 1.5. The distribution's entropy rises from 1.85 to 2.27 to 2.62 bits.
- **Top-k = 3:** keeps going, learning and trying, renormalised to 0.482, 0.357 and 0.161.
- **Top-p = 0.9:** the four most likely tokens sum to 0.889, short of 0.9, so the fifth ("here") is added; five tokens are kept.

| Method | What it does | Use it for | Watch out for |
| --- | --- | --- | --- |
| Greedy | Always take the most likely token | Extraction, classification-style answers, deterministic tests | Repetition loops in long open-ended text |
| Beam search (width B) | Keep the B most probable partial sequences; return the best | Translation, speech recognition, short outputs with one right answer | Holtzman et al. found maximisation-based decoding makes open-ended text degenerate and repetitive; B× the decode work |
| Temperature T | Divide logits by T before softmax | T < 1 for focused output; T > 1 for variety | High T brings in unlikely, off-topic tokens |
| Top-k | Keep the k most likely tokens, renormalise | A simple cap on the long tail | A fixed k is too small for flat distributions and too large for peaked ones (Holtzman et al.) |
| Top-p (nucleus) | Keep the smallest set whose probability reaches p, renormalise | Open-ended generation; the set adapts to the distribution's shape | Very high p readmits the tail |
| Repetition penalty | CTRL divides the logits of already-generated tokens by θ; the paper found greedy with θ ≈ 1.2 balanced truthfulness against repetition | Reducing loops | Also penalises words that legitimately repeat (names, code identifiers) |
| Constrained decoding | Mask any token that would break a grammar or JSON schema | Valid JSON, tool calls, enums (Block 4, B4.2) | Can force a valid but wrong answer; validate anyway |

**How constrained decoding runs inside a server:** Outlines (Willard and Louf 2023) compiles a regular expression or grammar into a finite-state machine and precomputes which vocabulary tokens each state allows, so masking costs O(1) per token on average. SGLang uses compressed finite-state machines for the same purpose.

**Starting points (common practice, tune per task):** greedy or T = 0 for extraction, code and evaluation runs; T around 0.7–1.0 with top-p 0.9–0.95 for chat; sampling at T > 0 when you need several diverse answers, as in self-consistency (Block 4).

**One-line summary:** "Greedy and beam search maximise probability and suit tasks with one right answer; for open-ended text they turn repetitive. Temperature reshapes the distribution, top-k cuts it to a fixed size and top-p to a probability mass, which adapts to how peaked it is. Constrained decoding masks invalid tokens to guarantee a format."

## B5.6 Batching and memory management: continuous batching and PagedAttention

B5.1 showed that bigger batches raise throughput. Two serving ideas make big batches practical when requests arrive at random times with random lengths: **schedule at every decode step**, and **store the KV cache in fixed-size pages** so no memory is reserved for tokens that never arrive.

### Static vs continuous batching

- **Static batching:** form a batch, run it until its longest request finishes, then start the next. Short requests finish early and their slots sit idle.
- **Continuous (iteration-level) batching:** the scheduler decides at every decode step which requests are in the batch. A finished request leaves immediately and a waiting one takes its slot. Orca (Yu et al., OSDI 2022) introduced this with "selective batching" (batch the matrix multiplies, handle attention per request) and reported a 36.9× throughput improvement over FasterTransformer at the same latency for GPT-3 175B.

![Static vs continuous batching](images/07-continuous-batching.png)

**Simulated (B5.11 part 7):** 64 requests with output lengths between 20 and 400 tokens on 8 slots. Static batching needs 2,846 steps with slots busy 53% of the time; continuous batching needs 1,734 steps at 88%.

New requests also need a prefill, which is long and compute-bound, while running requests decode. Servers interleave the two, often splitting a long prefill into chunks so decode steps are not stalled ("chunked prefill"; common practice in current engines, check your engine's documentation).

### PagedAttention: virtual memory for the KV cache

If each request reserves cache memory for its maximum length up front, most of that memory is never used. Kwon et al. (2023) measured that in existing systems only 20.4–38.2% of KV-cache memory held actual token states.

**PagedAttention (vLLM)** borrows the operating system's idea of pages:

- the cache is split into fixed-size **blocks** (16 tokens by default in vLLM);
- a **block table** maps each sequence's logical blocks to physical blocks anywhere in GPU memory;
- blocks are allocated only as tokens arrive, so at most one partly filled block per sequence is wasted;
- sequences can **share** blocks: parallel samples of one prompt share the prompt's blocks, and copy-on-write duplicates a block only when one sequence changes it. The paper reports memory savings of 6.1–9.8% for parallel sampling and 37.6–55.2% for beam search.

![Reserved vs paged KV memory](images/08-paged-attention.png)

The paper reports 2–4× higher throughput than FasterTransformer and Orca at the same latency. **Simulated (B5.11 part 8):** for 1,000 requests of 50–2,047 tokens, reserving the 2,048-token maximum leaves tokens filling 52% of the memory; paging in blocks of 16 raises that to 99.3%.

**One-line summary:** "Continuous batching schedules at every decode step, so finished requests leave and new ones join immediately instead of waiting for the longest request. PagedAttention stores the KV cache in fixed-size blocks mapped by a block table, which removes reservation waste and lets sequences share prefix blocks. Together they let a server run large batches, which is where throughput comes from."

## B5.7 Speculative decoding and its variants

A decode step is memory-bound (B5.1), so checking several tokens in one target pass costs about the same as generating one. **Speculative decoding** lets a cheap draft propose tokens and the target model verify them together, with an acceptance rule that keeps the target's output distribution **exactly**.

### The algorithm (Leviathan et al. 2023; Chen et al. 2023)

1. **Draft:** a small model q proposes γ tokens, one at a time.
2. **Verify:** the target p scores all γ positions, plus one more, in one parallel pass.
3. **Accept or reject, left to right:** keep drafted token x with probability min(1, p(x) / q(x)). At the first rejection, sample a replacement from norm(max(0, p − q)) and stop. If all γ pass, sample one extra token from the target's last position.

![Speculative decoding, one round](images/09-speculative-decoding.png)

**Why the output is unchanged:** Leviathan et al. prove that this rejection rule produces samples distributed exactly as the target's. The B5.11 script checks it empirically: with a draft that differs from the target, 400,000 simulated draws match the target distribution to within 0.0012, and the acceptance rate equals the predicted Σ min(p, q) = 0.867.

**How many tokens per target pass:** with α the average acceptance rate, the expected number of tokens per target pass is (1 − α^(γ+1)) / (1 − α), derived under the paper's simplifying assumption that acceptances are independent. For α = 0.867 (computed): 2.62 tokens at γ = 2, 3.84 at γ = 4 and 5.45 at γ = 8. Returns diminish, and each drafted token costs a draft-model pass.

**Reported speedups:** 2–3× on T5-XXL with identical outputs (Leviathan et al.); 2–2.5× decoding speedup on Chinchilla 70B in a distributed setup (Chen et al.).

**When it helps (follows from B5.1):** at small batch sizes, where the target is memory-bound and has spare compute. At large batch sizes the target is already busier with arithmetic, so the extra verification work buys less. Acceptance also drops when the draft and target disagree, for example at high temperature.

### Variants

| Variant | Where the draft comes from | Reported result | Exact? |
| --- | --- | --- | --- |
| Medusa (Cai et al. 2024) | Extra decoding heads on the target predict several future tokens; tree attention verifies several candidate continuations in one step | Medusa-1 over 2.2× without hurting quality (frozen backbone); Medusa-2 2.3–2.8× | Medusa-1 is described as lossless |
| Tree attention | Not a draft source: a tree-shaped attention mask lets the target check many candidate branches in one pass | Used inside Medusa and similar methods | Yes, with standard verification |
| Prompt lookup decoding | n-grams copied from the prompt itself; no draft model | 2–4× on input-grounded tasks such as summarization, document QA and code editing (author's repository; common practice, not peer-reviewed) | Yes, the target still verifies |
| Lookahead decoding (Fu et al. 2024) | Jacobi-style parallel guesses plus a pool of n-grams generated so far; no draft model or data store | Up to 1.8× on MT-Bench; up to 4× on code completion with several GPUs | Yes, described as exact |

**One-line summary:** "Speculative decoding drafts γ tokens cheaply and verifies them in one target pass, accepting each with probability min(1, p/q) and resampling from the leftover distribution on rejection, so the output matches the target exactly. It pays off when decode is memory-bound; Medusa, prompt lookup and lookahead decoding are draft-free variants."

## B5.8 Alternatives to autoregressive Transformers (overview, as of late 2026)

Everything above accepts one fact: an autoregressive Transformer emits one token per forward pass and keeps a cache that grows with context. Two families change that fact. Know what each changes and what it costs; neither has replaced the standard decoder for frontier models.

**State-space models and hybrids (recall Block 1, C1).**

- **What changes:** a fixed-size recurrent state replaces the growing KV cache, so memory per sequence does not grow with context, and each new token costs the same.
- **Reported:** Mamba claims linear scaling in sequence length and 5× higher inference throughput than Transformers, with a 3B model matching Transformers twice its size.
- **Cost:** the fixed state must compress the whole past, so exact recall of distant details is harder. Hybrids keep a few attention layers for that.

**Diffusion language models.**

- **What changes:** instead of writing left to right, the model starts from masked or noisy text and refines many positions in parallel over several steps, so one pass can produce many tokens. Stanford CME295 lecture 8 covers the continuous, discrete and masked variants.
- **LLaDA (Nie et al. 2025):** an 8B diffusion model trained from scratch. A forward process masks tokens and a Transformer learns to predict them. The authors report it is competitive with LLaMA3 8B on in-context learning, and that it addresses the reversal curse, beating GPT-4o on a reversal poem-completion task.
- **Mercury (Inception Labs 2025):** commercial diffusion coding models. The vendor's report cites independent measurements on H100 of 1,109 tokens/s for Mercury Coder Mini and 737 for Small, and up to 10× the speed of speed-optimized frontier models on average at comparable quality.
- **Cost and open questions:** the number of refinement steps trades speed against quality, and serving stacks are built around autoregressive decoding. Treat speed claims as vendor-reported until independently compared on your workload.

**One-line summary:** "State-space models replace the growing KV cache with a fixed-size state, which bounds memory but weakens exact long-range recall. Diffusion LLMs refine many tokens in parallel over a few steps instead of one token per pass; LLaDA showed an 8B model competitive with LLaMA3 8B. Both target the sequential, memory-bound decode loop."

## B5.9 Serving metrics

A serving system is judged per user (how fast the first token arrives, how fast the rest stream) and for the fleet (how many tokens per second, at what cost). Optimising one usually costs another, as the batching curve in B5.1 showed.

| Metric | Definition | Mainly driven by |
| --- | --- | --- |
| TTFT, time to first token | Request arrival to first output token. DistServe defines it as the duration of the prefill phase; in production it also includes queueing | Prompt length, prefill compute, queue depth, prefix-cache hits |
| TPOT, time per output token (also inter-token latency) | Average time per output token after the first, per request | Memory bandwidth, batch size, KV-cache size, speculative decoding |
| End-to-end latency | TTFT + TPOT × (output tokens − 1) | Both of the above, and output length |
| Throughput | Output tokens (or requests) per second across all users | Batch size, continuous batching, memory headroom |
| p50 / p95 / p99 latency | Percentiles over requests; targets (SLOs) are usually set on p95 or p99 (common practice) | Load spikes, long prompts, preemptions |
| Cost per 1M tokens | GPU-hours per 1M tokens × price per GPU-hour | Throughput per GPU |

**Worked example (computed from the B5.11 roofline):** a 7B model on one H100 at batch 64 and about 1,300 tokens of context has a TPOT floor of about 17 ms. A 300-token answer then takes at least 17 ms × 299 ≈ 5.1 s after the first token. At batch 1 the same answer would stream in about 1.3 s, but the GPU would serve one user instead of 64.

**Measuring them honestly (common practice):**

- Use a realistic mix of prompt and output lengths; averages hide the long requests that set p99.
- Report TTFT and TPOT separately; a single "latency" number mixes compute-bound and memory-bound phases.
- Load-test at the target request rate, not one request at a time.
- Count output tokens with the model's own tokenizer when comparing models.

**One-line summary:** "TTFT is mostly prefill and queueing; TPOT is the memory-bound decode step. Throughput comes from batching, which raises TPOT, so serving is a trade-off set by latency targets at p95 or p99. Cost per million tokens is GPU-hours times price divided by tokens served."

## B5.10 Practical playbook: deploying and sizing inference

Sizing a deployment is three questions in order: **does the model fit** (memory), **is each user fast enough** (TTFT and TPOT), and **is the fleet big enough** (throughput and cost). Defaults below are tagged **\[P\]** for published and **\[C\]** for common practice.

### 1. GPU memory budget

Memory per GPU = weights + KV cache + activations + framework overhead.

**Worked example (computed):** a 70B model with Llama-2 70B's cache shape (320 KiB per token), serving 16 concurrent sequences of 4,096 tokens, on 80 GB GPUs assuming 90% is usable.

| Weight format | Weights | KV cache | Total | 80 GB GPUs needed |
| --- | --- | --- | --- | --- |
| bf16 | 140 GB | 21.5 GB | 161 GB | 3 by memory; in practice 4, since tensor-parallel degree usually divides the head count evenly \[C\] |
| int8 | 70 GB | 21.5 GB | 91 GB | 2 |
| int4 with group scales (4.25 bits) | 37 GB | 21.5 GB | 59 GB | 1 |

Quantization (Block 4) decides how many GPUs a model needs; the KV cache decides how many users each copy can hold.

### 2. Distributed inference

![Parallelism for inference](images/10-inference-parallelism.png)

- **Tensor parallelism** splits every layer's matrices across GPUs, with an all-reduce in every layer, so it stays on fast in-node links (Block 2, B2.10). Because decode is memory-bound, each GPU reading a quarter of the weights also shortens each step: it cuts latency as well as fitting the model.
- **Pipeline parallelism** puts consecutive layers on different GPUs or nodes. One request still passes through every stage in turn, so it fits larger models but does not speed up a single request; it needs many requests in flight to keep stages busy.
- **Expert parallelism** places MoE experts on different GPUs and routes tokens with all-to-all communication; DeepSeek-V3 limits each token to at most 4 nodes to bound that traffic (Block 1, C2).
- **Replicas** copy the whole (possibly split) model behind a load balancer. Throughput scales with the number of copies; per-request latency does not change.

### 3. Prefill–decode disaggregation

Prefill is compute-bound and decode is memory-bound (B5.1), and on one GPU a long prefill stalls other users' decode steps. Disaggregation runs them on separate GPU pools and moves each request's KV cache from the prefill pool to the decode pool.

- **DistServe** reports serving 7.4× more requests, or meeting 12.6× tighter latency targets, than state-of-the-art systems \[P\].
- **Splitwise** reports up to 1.4× higher throughput at 20% lower cost, or 2.35× more throughput under the same power and cost budgets \[P\].
- **Cost:** the KV-cache transfer between pools, and two pools to size and balance.

### 4. Prefix and prompt caching

Many requests share a long prefix: a system prompt, tool definitions, a document being questioned, earlier chat turns.

- **vLLM automatic prefix caching** keeps the KV cache of earlier requests so a new request with the same prefix reuses it instead of recomputing; its docs name repeated questions over one long document and multi-round chat as the main wins \[P, documentation\].
- **SGLang's RadixAttention** keeps cached prefixes in a radix tree for reuse across calls; the SGLang paper reports up to 6.4× higher throughput for the whole system \[P\].
- **Design for it \[C\]:** put stable content first (system prompt, tools, documents) and per-request content last, so prefixes match byte for byte. Hosted APIs often expose the same idea as prompt caching.

### 5. Routing and cascades

Not every request needs the largest model. **FrugalGPT** sends a query through a cascade of models and stops once an answer is judged reliable; it reports matching the best single model (GPT-4) with up to 98% lower cost, or about 4% higher accuracy at the same cost \[P\]. In practice \[C\]: route by task type or a difficulty classifier, escalate on low confidence, and track quality per route.

### 6. Capacity planning, worked

![Capacity planning flow](images/11-capacity-planning.png)

**Queueing headroom \[C\]:** latency rises sharply as utilisation approaches 100%. In the simplest queue model (M/M/1), mean time in the system is 1 / (μ − λ) for service rate μ and arrival rate λ, which blows up as λ approaches μ. Plan for peak load with headroom, and autoscale on queue length or KV-cache usage rather than CPU.

### 7. Symptom → first fixes

| Symptom | Likely cause | First fixes |
| --- | --- | --- |
| High TTFT | Long prompts, queueing, prefill stalls | Prefix caching; chunked prefill; more prefill capacity or disaggregation |
| High TPOT | Memory-bound decode, large batch, big cache | Quantize weights or KV cache; GQA/MLA models; speculative decoding at low batch; smaller batch |
| Out-of-memory or frequent preemption | KV cache | Paged KV cache; KV quantization; lower max context; more GPUs or tensor parallelism |
| Low throughput | Small or static batches | Continuous batching; larger batch if TPOT allows |
| High cost | Oversized model for the traffic | Routing or cascades; distillation or LoRA on a smaller model (Block 4); quantization |

### 8. Framework landscape (as of late 2026; check current docs)

- **vLLM:** PagedAttention, continuous batching, prefix caching; broad model support.
- **SGLang:** RadixAttention prefix reuse and fast structured-output decoding.
- **TensorRT-LLM:** NVIDIA's optimised kernels and engines for its GPUs.
- **Hugging Face TGI:** serving integrated with the Hugging Face ecosystem.
- **llama.cpp:** CPU and laptop inference with GGUF quantized models (Block 4).

**One-line summary:** "Size inference in three steps: memory (weights plus KV cache decide the GPU count), latency (TTFT and TPOT at the chosen batch size) and throughput (tokens per second per GPU, then replicas and cost). Tensor parallelism inside a node fits big models and cuts latency; replicas add throughput; disaggregation, prefix caching and routing are the next levers."

## B5.11 Code: tested, runnable numpy

Everything below runs with plain Python and numpy (`python block5_code.py`). Every number marked "computed" in this block comes from this script; the roofline parts are estimates of upper bounds, not measurements.

```python
import math
import numpy as np

rng = np.random.default_rng(0)
GiB, MiB, KiB = 2**30, 2**20, 2**10

# 1. KV-cache size: 2 (K and V) x layers x KV heads x head size x bytes, per token
def kv_bytes_per_token(layers, kv_heads, head_dim, bytes_per=2):
    return 2 * layers * kv_heads * head_dim * bytes_per

l7 = kv_bytes_per_token(32, 32, 128)             # Llama-2 7B: MHA, 32 KV heads
l70 = kv_bytes_per_token(80, 8, 128)             # Llama-2 70B: GQA, 8 KV heads
l70_mha = kv_bytes_per_token(80, 64, 128)        # same model if it had 64 KV heads
e2 = kv_bytes_per_token(6, 2, 64)                # E2 TinyLM: 6 layers, 2 KV heads, d_k 64
e2_mha = kv_bytes_per_token(6, 8, 64)
print(f"Llama-2 7B : {l7/KiB:.0f} KiB/token; 4,096 tokens = {l7*4096/GiB:.2f} GiB per sequence")
free = 80e9 - 2 * 6.74e9                          # one 80 GB H100 after bf16 weights
print(f"  sequences of 4,096 tokens that fit in the remaining {free/1e9:.1f} GB: {free/(l7*4096):.1f}")
print(f"Llama-2 70B: {l70/KiB:.0f} KiB/token (GQA) vs {l70_mha/KiB:.0f} KiB/token if MHA -> {l70_mha/l70:.0f}x")
print(f"E2 TinyLM  : {e2*2048/MiB:.1f} MiB at 2,048 tokens (GQA, 2 KV heads) vs {e2_mha*2048/MiB:.1f} MiB if MHA")
mla, mha = 512 + 64, 2 * 128 * 128               # DeepSeek-V2 per layer, elements per token
print(f"MLA per layer: {mla} elements vs MHA (128 heads x 128) {mha} -> {100*mla/mha:.2f}%")

# 2. Roofline for one decode step of a 7B model on one H100 (bf16), batch b at context c
N, BW, PEAK = 6.74e9, 3.35e12, 989e12
def decode_step(b, ctx):
    flops = 2 * N * b                                  # matmul FLOPs, ignoring attention FLOPs
    bytes_ = 2 * N + b * ctx * l7                      # weights read once + every sequence's cache
    t = max(flops / PEAK, bytes_ / BW)
    return t, flops / bytes_
print("batch | step ms | tokens/s total | tokens/s per sequence | FLOPs/byte   (ctx 2,048)")
for b in (1, 8, 32, 64, 128, 256):
    t, ai = decode_step(b, 2048)
    print(f"{b:5d} | {t*1e3:7.2f} | {b/t:14,.0f} | {1/t:21,.0f} | {ai:6.1f}")
t1, _ = decode_step(1, 0)
print(f"batch-1 floor (weights only): {t1*1e3:.2f} ms/token = {1/t1:.0f} tokens/s")
pre_flops, pre_bytes = 2 * N * 2048, 2 * N
print(f"prefill of 2,048 tokens: {pre_flops/pre_bytes:.0f} FLOPs/byte (ridge {PEAK/BW:.0f}) -> compute-bound, "
      f"~{pre_flops/PEAK*1e3:.0f} ms at peak")

# 3. Incremental attention with a KV cache == full causal attention (one head)
def softmax(x):
    e = np.exp(x - x.max(-1, keepdims=True)); return e / e.sum(-1, keepdims=True)
T, d = 7, 16
X = rng.normal(size=(T, d)); Wq, Wk, Wv = (rng.normal(size=(d, d)) / 4 for _ in range(3))
Q, K, V = X @ Wq, X @ Wk, X @ Wv
mask = np.triu(np.ones((T, T), bool), 1)
full = softmax(np.where(mask, -np.inf, Q @ K.T / np.sqrt(d))) @ V
Kc, Vc, inc = [], [], []
for t in range(T):                                    # decode: one new token per step
    Kc.append(X[t] @ Wk); Vc.append(X[t] @ Wv)        # append only the new row to the cache
    q = X[t] @ Wq
    w = softmax(q @ np.array(Kc).T / np.sqrt(d))
    inc.append(w @ np.array(Vc))
print("cached decode matches full causal attention:", np.allclose(full, np.array(inc)))

# 4. Online softmax / Flash-Decoding: split the cache into chunks, combine with log-sum-exp
S = 4096
q = rng.normal(size=d); Kl = rng.normal(size=(S, d)); Vl = rng.normal(size=(S, d))
s = Kl @ q / np.sqrt(d)
ref = softmax(s) @ Vl
parts = []
for i in range(0, S, 512):                            # 8 chunks, computed independently
    si = s[i:i+512]; m = si.max(); e = np.exp(si - m)
    parts.append((m + np.log(e.sum()), (e / e.sum()) @ Vl[i:i+512]))
lse = np.array([p[0] for p in parts]); g = np.exp(lse - lse.max()); g /= g.sum()
combined = sum(gi * p[1] for gi, p in zip(g, parts))
print("split-KV attention (8 chunks) matches full softmax:", np.allclose(ref, combined))

# 5. Sampling: temperature, top-k, top-p on toy logits (E1 continued)
words = ["going", "learning", "trying", "not", "here", "so", "still", "excited"]
logits = np.array([3.2, 2.9, 2.1, 1.5, 1.0, 0.6, 0.3, 0.0])
def probs(lg, T=1.0, k=None, p=None):
    pr = softmax(lg / T)
    keep = np.ones_like(pr, bool)
    order = np.argsort(-pr)
    if k is not None:
        keep[:] = False; keep[order[:k]] = True
    if p is not None:
        cum = np.cumsum(pr[order]); n = int(np.searchsorted(cum, p) + 1)
        kp = np.zeros_like(keep); kp[order[:n]] = True; keep &= kp
    out = np.where(keep, pr, 0); return out / out.sum()
for name, kw in [("T=1.0", {}), ("T=0.7", {"T": 0.7}), ("T=1.5", {"T": 1.5}),
                 ("top-k=3", {"k": 3}), ("top-p=0.9", {"p": 0.9})]:
    pr = probs(logits, **kw)
    print(f"{name:9s}", " ".join(f"{w}={v:.3f}" for w, v in zip(words, pr)), f"| kept {int((pr>0).sum())}")
H = lambda pr: -(pr[pr > 0] * np.log2(pr[pr > 0])).sum()
print("entropy bits: T0.7 %.2f, T1.0 %.2f, T1.5 %.2f" % tuple(H(probs(logits, T=t)) for t in (0.7, 1.0, 1.5)))

# 6. Speculative decoding: acceptance rule keeps the target distribution exactly
p = probs(logits)                                     # target model
q = probs(np.array([3.0, 3.1, 1.5, 1.8, 0.5, 1.0, 0.2, 0.4]))   # draft model (different)
alpha = np.minimum(p, q).sum()
def spec_one(n):
    x = rng.choice(8, size=n, p=q)
    acc = rng.random(n) < np.minimum(1, p[x] / q[x])
    resid = np.maximum(p - q, 0); resid /= resid.sum()
    y = np.where(acc, x, rng.choice(8, size=n, p=resid))
    return np.bincount(y, minlength=8) / n, acc.mean()
emp, acc_rate = spec_one(400_000)
print(f"acceptance rate: theory {alpha:.3f}, simulated {acc_rate:.3f}; "
      f"max |empirical - target| = {np.abs(emp - p).max():.4f}")
for gam in (2, 4, 8):
    print(f"gamma={gam}: expected tokens per target pass = {(1 - alpha**(gam+1)) / (1 - alpha):.2f}")

# 7. Static vs continuous batching (toy simulation, 64 requests, 8 slots)
outs = rng.integers(20, 400, size=64)                 # output lengths in tokens
static_steps = sum(outs[i:i+8].max() for i in range(0, 64, 8))
slots, queue, steps, busy = [0]*8, list(outs), 0, 0
while queue or any(slots):
    for j in range(8):
        if slots[j] == 0 and queue: slots[j] = queue.pop(0)
    busy += sum(1 for s_ in slots if s_ > 0); steps += 1
    slots = [max(0, s_ - 1) for s_ in slots]
print(f"static batching: {static_steps} steps, slot use {outs.sum()/(static_steps*8):.0%}; "
      f"continuous: {steps} steps, slot use {outs.sum()/(steps*8):.0%}")

# 8. KV memory waste: reserve max length vs paged blocks of 16 tokens
lens = rng.integers(50, 2048, size=1000)
reserved = 2048 * len(lens)
paged = (np.ceil(lens / 16) * 16).sum()
print(f"used by tokens: reserve-to-max {lens.sum()/reserved:.0%}, paged(16) {lens.sum()/paged:.1%}")

# 9. Serving memory: 70B weights and KV cache
P70 = 70e9
for name, bpw in [("bf16", 16), ("int8", 8), ("int4 (+group scales, 4.25 bits)", 4.25)]:
    w = P70 * bpw / 8
    kv = 16 * 4096 * l70                              # 16 concurrent sequences of 4,096 tokens
    need = w + kv
    print(f"70B {name}: weights {w/1e9:.0f} GB + KV {kv/1e9:.1f} GB = {need/1e9:.0f} GB "
          f"-> {math.ceil(need / (80e9 * 0.9))} x 80 GB GPUs at 90% usable")

# 10. Capacity planning (decode-bound estimate; replace the assumptions with a benchmark)
qps, out_tok, in_tok = 20, 300, 1000
need_tps = qps * out_tok
b, ctx = 64, in_tok + out_tok
t, _ = decode_step(b, ctx)
per_gpu = 0.5 * b / t                                 # assume 50% of roofline in practice
gpus = math.ceil(need_tps / per_gpu)
print(f"need {need_tps:,} output tokens/s; roofline at batch {b}: {b/t:,.0f} tok/s, assume 50% -> "
      f"{per_gpu:,.0f} tok/s per GPU -> {gpus} GPUs; GPU-hours per 1M output tokens = {1e6/per_gpu/3600:.3f}")
print(f"per-sequence speed at batch {b}: {1/t:.0f} tokens/s -> TPOT {t*1e3:.1f} ms (roofline)")
t1, _ = decode_step(1, ctx)
print(f"300-token answer after the first token: batch 64 {t*299:.1f} s, batch 1 {t1*299:.1f} s (roofline)")
```

**Output:**

```
Llama-2 7B : 512 KiB/token; 4,096 tokens = 2.00 GiB per sequence
  sequences of 4,096 tokens that fit in the remaining 66.5 GB: 31.0
Llama-2 70B: 320 KiB/token (GQA) vs 2560 KiB/token if MHA -> 8x
E2 TinyLM  : 6.0 MiB at 2,048 tokens (GQA, 2 KV heads) vs 24.0 MiB if MHA
MLA per layer: 576 elements vs MHA (128 heads x 128) 32768 -> 1.76%
batch | step ms | tokens/s total | tokens/s per sequence | FLOPs/byte   (ctx 2,048)
    1 |    4.34 |            230 |                   230 |    0.9
    8 |    6.59 |          1,214 |                   152 |    4.9
   32 |   14.28 |          2,241 |                    70 |    9.0
   64 |   24.54 |          2,608 |                    41 |   10.5
  128 |   45.05 |          2,841 |                    22 |   11.4
  256 |   86.08 |          2,974 |                    12 |   12.0
batch-1 floor (weights only): 4.02 ms/token = 249 tokens/s
prefill of 2,048 tokens: 2048 FLOPs/byte (ridge 295) -> compute-bound, ~28 ms at peak
cached decode matches full causal attention: True
split-KV attention (8 chunks) matches full softmax: True
T=1.0     going=0.394 learning=0.292 trying=0.131 not=0.072 here=0.044 so=0.029 still=0.022 excited=0.016 | kept 8
T=0.7     going=0.490 learning=0.319 trying=0.102 not=0.043 here=0.021 so=0.012 still=0.008 excited=0.005 | kept 8
T=1.5     going=0.304 learning=0.249 trying=0.146 not=0.098 here=0.070 so=0.054 still=0.044 excited=0.036 | kept 8
top-k=3   going=0.482 learning=0.357 trying=0.161 not=0.000 here=0.000 so=0.000 still=0.000 excited=0.000 | kept 3
top-p=0.9 going=0.422 learning=0.313 trying=0.141 not=0.077 here=0.047 so=0.000 still=0.000 excited=0.000 | kept 5
entropy bits: T0.7 1.85, T1.0 2.27, T1.5 2.62
acceptance rate: theory 0.867, simulated 0.867; max |empirical - target| = 0.0012
gamma=2: expected tokens per target pass = 2.62
gamma=4: expected tokens per target pass = 3.84
gamma=8: expected tokens per target pass = 5.45
static batching: 2846 steps, slot use 53%; continuous: 1734 steps, slot use 88%
used by tokens: reserve-to-max 52%, paged(16) 99.3%
70B bf16: weights 140 GB + KV 21.5 GB = 161 GB -> 3 x 80 GB GPUs at 90% usable
70B int8: weights 70 GB + KV 21.5 GB = 91 GB -> 2 x 80 GB GPUs at 90% usable
70B int4 (+group scales, 4.25 bits): weights 37 GB + KV 21.5 GB = 59 GB -> 1 x 80 GB GPUs at 90% usable
need 6,000 output tokens/s; roofline at batch 64: 3,755 tok/s, assume 50% -> 1,877 tok/s per GPU -> 4 GPUs; GPU-hours per 1M output tokens = 0.148
per-sequence speed at batch 64: 59 tokens/s -> TPOT 17.0 ms (roofline)
300-token answer after the first token: batch 64 5.1 s, batch 1 1.3 s (roofline)
```

**What to practise writing from memory:** the KV-cache formula (part 1), decoding with a cache and checking it against full attention (part 3), the temperature, top-k and top-p sampler (part 5) and the speculative acceptance rule (part 6). Part 4 is the online-softmax idea behind FlashAttention and Flash-Decoding; be ready to explain why the log-sum-exp makes the chunks combine exactly.

## B5.12 Explain it aloud: questions and model answers

Answer each out loud in under two minutes. The section with the full answer is in brackets.

### Concept checks

1. **Why is decoding memory-bound?** (B5.1) Each decode step reads every weight to produce one token per sequence: about 2 FLOPs per 2 bytes, so about 1 FLOP per byte, far below an H100's ridge of about 295. The arithmetic units wait for memory. Batching shares each weight read across sequences, until the KV-cache reads dominate.
2. **Prefill vs decode?** (B5.1) Prefill runs the whole prompt in one parallel pass, is compute-bound and sets TTFT. Decode runs one token per pass, is memory-bound and sets TPOT.
3. **Write the KV-cache formula and size it for Llama-2 7B.** (B5.2) 2 × layers × KV heads × head size × bytes per token: 2 × 32 × 32 × 128 × 2 = 512 KiB per token, so 2 GiB for a 4,096-token sequence.
4. **What does GQA trade off?** (B5.3) Fewer K/V heads shrink the cache by h / h\_kv (8× for Llama-2 70B) and speed up decode, at a small quality cost compared with MHA; MQA is the extreme with more quality loss and some training instability.
5. **Is FlashAttention an approximation?** (B5.4) No. It tiles attention through SRAM and uses an online softmax (running max and sum), so the result is exact; it is faster because it never writes the T × T matrix to HBM.
6. **Top-k vs top-p?** (B5.5) Top-k keeps a fixed number of tokens; top-p keeps the smallest set whose probability reaches p, so it adapts to how peaked the distribution is.
7. **How does speculative decoding keep the output unchanged?** (B5.7) Each drafted token is accepted with probability min(1, p/q); on rejection the replacement is drawn from norm(max(0, p − q)). This rejection rule makes the output distribution exactly the target's.

### Back-of-envelope (show the arithmetic)

1. **What is the fastest a 13B bf16 model can decode for one user on one H100?** (B5.1) 26 GB of weights ÷ 3.35 TB/s ≈ 7.8 ms per token, about 129 tokens/s, before any cache reads.
2. **Can a 70B model serve 16 users with 4k context on one 80 GB GPU?** (B5.10) In bf16, no: 140 GB weights + 21.5 GB cache. In int4 with group scales, about 37 GB + 21.5 GB = 59 GB fits at 90% usable memory.
3. **20 requests/s, 300 output tokens each: how many GPUs?** (B5.10) 6,000 tokens/s needed; at an estimated 1,877 tokens/s per H100 for a 7B model at batch 64, that is 4 GPUs before headroom. Then check TPOT (about 17 ms floor) against the latency target.

### Debugging and judgment

1. **TTFT is fine at low load but terrible at peak. Why?** (B5.6, B5.9, B5.10) Queueing and long prefills blocking the batch. Check queue depth; add chunked prefill or prefill capacity; use prefix caching for shared prompts; consider disaggregation.
2. **TPOT doubled after you raised the max batch size. Is that a bug?** (B5.1) No: larger batches raise total throughput but each step reads more KV cache, so per-user speed drops. Choose the batch size from the TPOT target.
3. **The server keeps running out of KV memory at long contexts. Options?** (B5.2, B5.3, B5.6) Paged KV cache; quantize the cache; cap max context or batch; use a GQA or MLA model; add tensor parallelism to spread the cache.
4. **Would you add speculative decoding to a high-throughput batch service?** (B5.7) Probably not first: at large batch the target is less memory-bound, so verification is no longer free. It shines for low-latency, low-batch serving with a well-matched draft.
5. **Your chatbot sends the same 3,000-token system prompt every time. What do you do?** (B5.10) Put it first and keep it byte-identical so prefix caching reuses its KV cache, cutting TTFT and prefill compute for every request.

### Quick research-literacy checks

- What is MLA? Caching one compressed latent per token instead of K and V (DeepSeek-V2).
- What is Flash-Decoding? Splitting the KV cache across chunks for one query and combining with log-sum-exp.
- What does Orca contribute? Iteration-level scheduling: continuous batching.
- What does PagedAttention borrow from operating systems? Paging: fixed-size blocks and a block table.
- What is disaggregation? Separate GPU pools for prefill and decode (DistServe, Splitwise).
- What are diffusion LLMs? Models that refine many tokens in parallel over several steps instead of one token per pass (LLaDA, Mercury).

## B5.13 One-page cheat sheet

```
PHASES      prefill: whole prompt, parallel, compute-bound → TTFT
            decode: 1 token/pass, memory-bound (~1 FLOP/byte at batch 1) → TPOT
FLOOR       TPOT ≥ weight bytes / HBM bandwidth (7B bf16 on H100: 13.5 GB / 3.35 TB/s ≈ 4.0 ms)
BATCHING    throughput ↑ with batch until KV reads dominate; per-user tokens/s ↓
KV CACHE    bytes/token = 2 × L × h_kv × d_k × bytes   (Llama-2 7B: 512 KiB; 70B GQA: 320 KiB)
            total = per token × tokens × sequences; it, not compute, caps batch and context
EVICTION    sliding window breaks (sinks); StreamingLLM keeps 4 sink tokens + recent window
SHRINK      MQA (1 KV head) | GQA (h_kv groups, ~MHA quality) | MLA (latent, DeepSeek-V2 −93.3%)
            cross-layer KV sharing (2× more) | local layers | KV quantization (KIVI 2-bit)
FLASH       exact; tiles in SRAM + online softmax (running max m, sum ℓ); never writes T×T to HBM
            Flash-Decoding: split KV into chunks, combine with log-sum-exp; up to 8× long-context decode
DECODING    greedy/beam: max probability, repetitive on open text; T rescales logits
            top-k fixed count; top-p smallest set reaching p; constrained decoding masks invalid tokens
BATCHING    continuous (Orca): schedule every step | PagedAttention (vLLM): 16-token blocks + block table
SPECULATIVE draft γ tokens, target verifies in 1 pass; accept min(1, p/q); else sample norm(max(0, p−q))
            exact target distribution; tokens/pass = (1 − α^(γ+1)) / (1 − α); best at low batch
            variants: Medusa heads + tree attention | prompt lookup | lookahead decoding
METRICS     TTFT, TPOT, E2E = TTFT + TPOT × (n − 1), throughput, p95/p99, GPU-hours per 1M tokens
SERVING     memory = weights + KV + activations + overhead; quantize to fit, TP in node, PP across nodes,
            EP for MoE, replicas for load; disaggregate prefill/decode; prefix caching; cascades
CAPACITY    QPS × output tokens → tokens/s → / per-GPU benchmark → GPUs → check TPOT/TTFT → cost
```

**Five things to know cold:** the KV-cache formula · decode is memory-bound · prefill vs decode · what GQA trades · speculative decoding is exact.

## B5.14 Self-check quiz

Try each before reading the answer key.

1. A model has 40 layers, 8 KV heads and head size 128, served in bf16. What is its KV cache per token, and for 4 sequences of 8,192 tokens?
2. Why does decoding at batch size 1 use only a tiny fraction of a GPU's arithmetic?
3. What is the lowest possible time per token for a 13B bf16 model on a GPU with 3.35 TB/s, at batch 1?
4. A model has 32 query heads and 4 KV heads. How much smaller is its cache than the same model with MHA?
5. Apply top-p = 0.8 to probabilities \[0.5, 0.2, 0.15, 0.1, 0.05\]. Which tokens are kept, and with what probabilities?
6. Apply temperature 2 to logits \[2, 1, 0\]. What are the probabilities?
7. A draft is accepted with average rate α = 0.8 and drafts γ = 4 tokens. About how many tokens does each target pass produce?
8. The draft gives token x probability 0.4 and the target gives it 0.1. With what probability is x accepted?
9. Why does static batching waste GPU time, and how does continuous batching fix it?
10. With 16-token blocks, how many blocks does a 1,000-token sequence use, and how many slots are wasted?
11. Which metric does prefix caching improve most, TTFT or TPOT, and why?
12. Name two situations where speculative decoding gives little speedup.
13. Why do serving systems separate prefill and decode onto different GPUs?
14. What does StreamingLLM keep in the cache, and what can it not do?
15. Why does tensor parallelism reduce per-token latency for a memory-bound model, while pipeline parallelism does not?

### Answer key

1. 2 × 40 × 8 × 128 × 2 = **163,840 bytes = 160 KiB per token**; × 8,192 × 4 = **5.0 GiB**.
2. Each step reads every weight to do about 2 FLOPs per weight per sequence: about **1 FLOP per byte**, while the GPU needs about 295 FLOPs per byte (H100) to keep its arithmetic units busy.
3. 26 GB ÷ 3.35 TB/s ≈ **7.8 ms**, about **129 tokens/s**.
4. **8×** (32 / 4).
5. Cumulative 0.5, 0.7, 0.85: the first three are kept, renormalised to **0.588, 0.235, 0.176**.
6. softmax(\[1, 0.5, 0\]) = **0.506, 0.307, 0.186**.
7. (1 − 0.8⁵) / (1 − 0.8) ≈ **3.36 tokens**.
8. min(1, 0.1 / 0.4) = **0.25**.
9. A static batch runs until its longest request ends, so slots of finished requests sit idle; continuous batching admits a waiting request at the very next step (Orca's iteration-level scheduling).
10. ⌈1,000 / 16⌉ = **63 blocks** = 1,008 slots, so **8 slots** (0.8%) are wasted.
11. **TTFT:** a cached prefix skips most of the prefill; TPOT is a decode cost and barely changes.
12. Any two: large batches (the target is less memory-bound); a poorly matched draft (low acceptance); high-temperature sampling; very short outputs.
13. Prefill is compute-bound and decode is memory-bound; on shared GPUs, long prefills stall decode steps. Separate pools can be sized and scheduled for each (DistServe, Splitwise), at the cost of moving the KV cache.
14. It keeps the first four tokens (attention sinks) plus a rolling window of recent tokens. It keeps generation stable over very long streams but **cannot recall evicted tokens**.
15. With tensor parallelism each GPU reads only its share of every layer's weights each step, so the memory-bound step gets shorter. With pipeline parallelism a request still passes through every stage in turn, so its per-token time does not drop.

## Sources

Numbers marked "computed" come from the B5.11 script. Every other figure was checked against the source below before writing. Model shapes come from the published configs.

**Course material**

- [Stanford CS336, Spring 2025](https://stanford-cs336.github.io/spring2025/): lecture 10, Inference ([lecture notes](https://github.com/stanford-cs336/spring2025-lectures/blob/main/lecture_10.py))
- [Stanford CME295 syllabus](https://cme295.stanford.edu/syllabus/): lectures 2 (sampling), 5 (LLM systems), 8 (diffusion LLMs)
- [IIT Madras LLM course](https://cse.iitm.ac.in/~miteshk/llm-course.html): week 3 (decoding strategies), week 8 (fast attention and fast inference)
- [IIT Delhi LLM course lectures](https://lcs2-iitd.github.io/ELL881-AIL821-2401/lectures) and the [NPTEL course plan](https://archive.nptel.ac.in/content/syllabus_pdf/106102576.pdf) (week 5 decoding)

**Inference fundamentals and the KV cache**

- [Pope et al. 2022, Efficiently Scaling Transformer Inference](https://arxiv.org/abs/2211.05102)
- [Xiao et al. 2023, Efficient Streaming Language Models with Attention Sinks](https://arxiv.org/abs/2309.17453)
- [Liu et al. 2024, KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache](https://arxiv.org/abs/2402.02750)
- Llama 2 configs: [7B](https://huggingface.co/NousResearch/Llama-2-7b-hf/raw/main/config.json) and [70B](https://huggingface.co/NousResearch/Llama-2-70b-hf/raw/main/config.json) (public copies of Meta's gated configs)
- [NVIDIA H100 product page](https://www.nvidia.com/en-us/data-center/h100/) (80 GB, 3.35 TB/s; dense bf16 is half the listed sparse figure)

**Attention variants**

- [Shazeer 2019, Fast Transformer Decoding: One Write-Head is All You Need (MQA)](https://arxiv.org/abs/1911.02150)
- [Ainslie et al. 2023, GQA](https://arxiv.org/abs/2305.13245)
- [DeepSeek-AI 2024, DeepSeek-V2 (MLA)](https://arxiv.org/abs/2405.04434)
- [Brandon et al. 2024, Reducing Transformer Key-Value Cache Size with Cross-Layer Attention](https://arxiv.org/abs/2405.12981)

**Kernels**

- [Dao et al. 2022, FlashAttention](https://arxiv.org/abs/2205.14135); [Dao 2023, FlashAttention-2](https://arxiv.org/abs/2307.08691)
- [Milakov and Gimelshein 2018, Online normalizer calculation for softmax](https://arxiv.org/abs/1805.02867)
- [Dao et al. 2023, Flash-Decoding for long-context inference](https://pytorch.org/blog/flash-decoding/)

**Decoding**

- [Holtzman et al. 2020, The Curious Case of Neural Text Degeneration (nucleus sampling)](https://arxiv.org/abs/1904.09751)
- [Keskar et al. 2019, CTRL (repetition penalty)](https://arxiv.org/abs/1909.05858)
- [Willard and Louf 2023, Efficient Guided Generation for LLMs (Outlines)](https://arxiv.org/abs/2307.09702)

**Batching and memory**

- [Yu et al. 2022, Orca (OSDI)](https://www.usenix.org/conference/osdi22/presentation/yu)
- [Kwon et al. 2023, Efficient Memory Management for LLM Serving with PagedAttention (vLLM)](https://arxiv.org/abs/2309.06180)

**Speculative decoding**

- [Leviathan et al. 2023, Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192)
- [Chen et al. 2023, Accelerating LLM Decoding with Speculative Sampling](https://arxiv.org/abs/2302.01318)
- [Cai et al. 2024, Medusa](https://arxiv.org/abs/2401.10774)
- [Fu et al. 2024, Lookahead Decoding](https://arxiv.org/abs/2402.02057)
- [Prompt lookup decoding (repository)](https://github.com/apoorvumang/prompt-lookup-decoding)

**Alternatives**

- [Gu and Dao 2023, Mamba](https://arxiv.org/abs/2312.00752)
- [Nie et al. 2025, Large Language Diffusion Models (LLaDA)](https://arxiv.org/abs/2502.09992)
- [Inception Labs 2025, Mercury](https://arxiv.org/abs/2506.17298)

**Serving systems**

- [Zhong et al. 2024, DistServe](https://arxiv.org/abs/2401.09670); [Patel et al. 2024, Splitwise](https://arxiv.org/abs/2311.18677)
- [Zheng et al. 2024, SGLang (RadixAttention)](https://arxiv.org/abs/2312.07104); [vLLM automatic prefix caching docs](https://docs.vllm.ai/en/stable/features/automatic_prefix_caching.html)
- [Chen et al. 2023, FrugalGPT](https://arxiv.org/abs/2305.05176)
- [Narayanan et al. 2021, Efficient Large-Scale Training on GPU Clusters (Megatron-LM)](https://arxiv.org/abs/2104.04473) (tensor parallelism within a node)
