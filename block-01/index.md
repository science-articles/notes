---
layout: default
title: "Block 1: Transformer Architecture"
---

# Block 1 Notes: Transformer Architecture

[← All notes](../) · [PDF](../pdfs/block-01-transformer-architecture.pdf)

**Status: frozen.** Coverage was checked against the Stanford CS336 architecture lecture and the d2l.ai attention chapter, and every model-specific fact against its source. From now on, only error corrections are made, and each one is logged in Sources.

## How to use these notes

Block 1 (Thu, Dec 3) aims for one outcome: you can draw a Transformer from memory, give the tensor shape at every step, and say why each design choice exists and why modern LLMs changed it. These notes cover all of that without outside reading.

**Reading order (about 2.5 hours, plus a 30-minute check):**

1. Part A, the vanilla Transformer (2017): tokenization, then embeddings, positions, attention, multi-head, FFN, residuals and LayerNorm, then the three model families and how data flows through each. About 75 minutes.
2. Worked shape trace and parameter count (A8–A9); redo both on paper. Then A10, "I'm learning and I'm" through a decoder, which ties everything together. About 50 minutes.
3. Part B, the modern LLM block and why each change happened. About 30 minutes. Then Part C, overviews (efficient attention, MoE, multimodal, long context, stability). About 40 minutes.
4. Using each family in practice, including sentence embeddings. About 15 minutes.
5. Code. Type the decoder block yourself once. Then Explain it aloud: say the three spoken answers aloud with a timer. About 35 minutes.
6. The cheat sheet, then the quiz with answers covered. About 30 minutes.

**Must get right.** These are the points most worth mastering:

- Shapes at every step
- Why divide by √d\_k
- The causal mask
- Why positional information is needed
- Pre-norm vs post-norm, and why pre-norm trains more stably
- LayerNorm normalizes over features per token, not over the batch, and has a learnable gain and bias
- About 12d² parameters per block
- Encoder vs decoder vs encoder-decoder

**Notation used throughout:** B = batch size, T = sequence length (target length in a decoder), S = source length, d = d\_model (hidden size), h = number of heads, d\_k = d / h = per-head size, d\_ff = FFN hidden size, V = vocabulary size, N = number of blocks (layers).

## Where this block sits

Block 1 is the foundation of the LLM track of these notes. Almost every later block reuses something from here.

| Idea from this block | Reused in |
| --- | --- |
| Causal mask, shifted targets (A4, A10) | Block 2: the CLM training loss. Block 5: why generation only computes the new token |
| Softmax and temperature (A4, A10) | Block 5: sampling. Block 8: temperature scaling for calibration. Block 6: InfoNCE |
| √d\_k as variance preservation (A4) | Block 9: Xavier and He initialization use the same argument |
| Residuals, LayerNorm, pre-norm (A6, B2) | Block 2: warmup and stability. Block 9: vanishing gradients, BatchNorm |
| Parameter count, 2N and 6N FLOPs (A9) | Block 2: compute budgets. Block 4: LoRA's trainable share. Block 5: memory |
| GQA and MQA (B6) | Block 5: the KV-cache memory formula |
| LM head + scalar head on last token (A2, practice section) | Block 3: reward models |
| Bi-encoders, cross-encoders, pooling (practice section) | Block 6: retrieval and reranking. Block 12: two-tower candidate generation |

The running example **E1, "I'm learning and I'm"**, starts in section A10 below and continues in Blocks 2, 3, 5 and 7.

## Part A: The vanilla Transformer (2017)

The original Transformer (Vaswani et al., "Attention Is All You Need", 2017) is an encoder-decoder model for machine translation. It dropped recurrence entirely and used only attention plus per-token MLPs. That made training parallel across positions, which RNNs could not do.

**The problem it solved.** RNNs and LSTMs process tokens one at a time, so training is sequential and slow. Information between distant tokens must pass through many steps, so it fades. Attention connects every pair of positions in one step (path length 1) and runs all positions in parallel on a GPU.

**Base configuration (memorize):**

| Hyperparameter | Base model | Big model |
| --- | --- | --- |
| d\_model (d) | 512 | 1024 |
| Heads (h) | 8 | 16 |
| d\_k = d / h | 64 | 64 |
| d\_ff | 2048 (4d) | 4096 |
| Encoder blocks / decoder blocks | 6 / 6 | 6 / 6 |
| Dropout | 0.1 | 0.3 |
| Parameters | \~65M | \~213M |
| Vocabulary | \~37k shared BPE (En-De) | same |

**End-to-end story for one translation pair** ("I love tea" → "Ich liebe Tee"):

1. **Tokenize** both sentences into integer IDs.
2. **Encoder input:** look up an embedding for each source token, multiply by √d, and add the sinusoidal positional encoding. The result has shape (B, S, d).
3. **Encoder, 6 blocks:** each block runs bidirectional self-attention (every source token sees every other source token) and then a position-wise FFN. Each sublayer is wrapped as LayerNorm(x + Sublayer(x)). The output is the **memory**: one contextual vector per source token, shape (B, S, d).
4. **Decoder input:** the target sentence shifted right by one, starting with a start token: `<s> Ich liebe`. Embed it, scale it and add positions, giving (B, T, d).
5. **Decoder, 6 blocks:** each block runs (a) **masked** self-attention over the target prefix, (b) **cross-attention**, where queries come from the decoder and keys and values come from the encoder memory, and (c) an FFN. Every decoder block uses the same final encoder output.
6. **LM head:** a linear projection to vocabulary size (B, T, V), then softmax. Position t predicts target token t+1.
7. **Training:** cross-entropy against the unshifted target `Ich liebe Tee </s>`, with all positions computed in parallel (teacher forcing).
8. **Inference:** run the encoder once. Then generate one token at a time, append each to the decoder input, and stop at `</s>`.

The diagram below shows the whole model. The sections after it go through each component in order.

![vanilla encoder-decoder Transformer · data flow top to bottom](images/01-vanilla-transformer.png)

Read it top to bottom: the source is encoded once into memory M. At each decoder block, cross-attention is the only place the target looks at the source.

## A1. Tokenization

Tokenization turns text into a sequence of integer IDs from a fixed vocabulary of subword units. Subwords sit between characters and words. Characters give sequences that are too long. Words give a vocabulary that is too large and cannot handle unseen words. Subwords keep frequent words whole and split rare words into pieces, so nothing is ever truly out of vocabulary.

![tokenization · encoding a string, and how BPE learns merges](images/02-tokenization.png)

**The three algorithms to know:**

| Algorithm | How the vocabulary is built | Used by |
| --- | --- | --- |
| BPE (Byte-Pair Encoding) | Start from characters or bytes. Repeatedly merge the most frequent adjacent pair into a new token until the vocabulary reaches the target size. At encode time, apply the learned merges in order. | GPT-2 (byte-level, 50,257 tokens), LLaMA-3 (tiktoken-style, \~128k), most modern LLMs |
| WordPiece | Like BPE, but it picks the merge that most increases training-data likelihood, roughly count(ab) / (count(a)·count(b)). Word-internal pieces carry a `##` prefix. | BERT (about 30,000 per the paper; 30,522 in the released bert-base vocabulary) |
| Unigram LM | Start from a large candidate set and prune the tokens whose removal hurts likelihood least. It is probabilistic, so a word can have several segmentations. | Implemented in SentencePiece alongside BPE (Kudo 2018). SentencePiece-based models include T5 and ALBERT, but their papers don't say which algorithm they used, so neither is cited here as a unigram example |

**SentencePiece** is a library, not an algorithm. It runs BPE or Unigram on raw text and treats the space as a normal symbol (▁), so it needs no language-specific pre-tokenizer. LLaMA-1 and LLaMA-2 used SentencePiece BPE with 32k tokens.

**Byte-level BPE** starts from the 256 byte values instead of Unicode characters. Any string, including emoji and code, can be encoded, so there is never an unknown token.

**Vocabulary-size trade-off (a common question):**

- A **larger V** gives shorter sequences: more text fits in the context, and attention, which costs O(T²), gets cheaper. Multilingual text and code compress better. The costs are a larger embedding and LM-head matrix (V·d parameters each) and a slower softmax. Rare tokens also see few training updates.
- A **smaller V** has the opposite costs: longer sequences and more steps per word.
- The trend has been upward: 32k (LLaMA-2), then 128k (LLaMA-3), with strongly multilingual models at about 151k (Qwen2) to 256k (Gemma).

**Special tokens:** BERT uses `[CLS]` (a summary slot at position 0), `[SEP]` (segment separator), `[PAD]` and `[MASK]`. GPT-style models use `<bos>` and `<eos>`, and chat models add role and turn markers from a chat template. Padding tokens must be masked in attention and ignored in the loss.

**Known failure modes:** digits split inconsistently, which hurts arithmetic (LLaMA, for example, splits every number into individual digits). Non-English scripts, including Indian languages, cost more tokens per word, which means higher cost and less effective context. Leading spaces change the token ("tea" and " tea" are different IDs). Rare "glitch" tokens can have undertrained embeddings.

## A2. Token embeddings and the LM head

The embedding layer is a learned lookup table E with shape (V, d). Token ID i maps to row E\[i\]. That equals multiplying a one-hot vector by E, but the lookup is far cheaper.

![embedding table and LM head · weight tying](images/03-embedding-lm-head.png)

```
ids (B, T)  →  lookup E[ids]  →  X (B, T, d)
```

**Why the original multiplies by √d.** Embeddings are initialized with small values. The sinusoidal positional encoding has entries in \[-1, 1\]. Scaling the embedding by √d (about 22.6 for d = 512) keeps the token signal from being swamped by the position signal when the two are added. Modern models with RoPE add nothing to the embeddings, so they mostly drop this scaling. Gemma's reference implementation is an exception: it still scales embeddings by √d.

**The LM head** maps the final hidden state of each position back to a score for every vocabulary token:

```
logits = H · W_Uᵀ                 shape (B, T, V)
p(next token | prefix) = softmax(logits at position t)
```

Here W\_U has shape (V, d). Modern decoder-only models apply a final normalization layer before the LM head.

**Weight tying** means W\_U = E: the same matrix embeds input tokens and scores output tokens. The original paper shared one matrix across the encoder embedding, the decoder embedding and the pre-softmax projection.

- **Why tie:** it saves V·d parameters and acts as a regularizer, because a token's input meaning and output meaning are kept consistent. In GPT-2 small, the tied matrix is 50,257 × 768 ≈ 38.6M parameters, about 31% of the 124M total. (The GPT-2 paper listed this model as 117M; the released checkpoint has about 124M, the figure most tools use.)
- **Why many large models untie** (LLaMA, for example): at billions of parameters the saving is a small fraction. Separate matrices give the model more freedom, because input and output roles differ somewhat.

**What an embedding means after training:** tokens used in similar contexts end up with nearby vectors. These are *static* embeddings, one vector per token regardless of context. The Transformer layers then make them *contextual*, so "bank" in "river bank" and "bank loan" end up with different vectors after a few layers.

## A3. Positional encoding: why it is needed and the original schemes

**Why positional information is needed (must get right).** Self-attention is *permutation-equivariant*. If you shuffle the input tokens, every output is shuffled the same way and its values do not change. That happens because attention scores depend only on the content of q and k, never on where the tokens sit. Without positions, "dog bites man" and "man bites dog" give the same set of vectors. The FFN is per-token, so it adds no order either. Order must be injected explicitly.

![why positions are needed · what sinusoidal PE looks like](images/04-positional-encoding.png)

Each position gets a unique pattern across fast and slow waves, much like the digits of a counter.

(A causal mask leaks some implicit position information, because a token can count how many tokens it sees. One study found that decoders with no positional encoding at all (NoPE) can represent both absolute and relative position, and generalized to longer inputs better than explicit schemes (Kazemnejad et al., 2023). Production models still use explicit positions, now mostly RoPE.)

**Sinusoidal encoding (original paper).** It has no parameters and is added to the embeddings:

```
PE(pos, 2i)   = sin( pos / 10000^(2i/d) )
PE(pos, 2i+1) = cos( pos / 10000^(2i/d) )
```

- Each pair of dimensions (2i, 2i+1) is a sine and cosine at one frequency. The wavelengths form a geometric series from 2π up to 10000·2π. Low dimensions change fast and high dimensions change slowly, much like the digits of a binary counter.
- **Key property:** for any fixed offset k, PE(pos + k) is a linear function (a 2-D rotation per frequency pair) of PE(pos). The authors hoped this would make *relative* positions easy to learn. RoPE later builds directly on this rotation idea.
- It is deterministic and works for any length in principle. In practice, models extrapolate poorly beyond the lengths they were trained on.
- Shape: a (T, d) table, broadcast-added to (B, T, d).

**Learned absolute embeddings** (BERT, GPT-2) use a trainable table P with shape (L\_max, d), added like the sinusoids. They are simple and performed about the same in the original paper. They have a hard limit: no row exists for positions beyond L\_max (512 for BERT, 1024 for GPT-2).

**Relative schemes (bridge to Part B).** These encode the distance between tokens rather than absolute slots, which suits language better: "three tokens back" matters more than "position 517". Examples include T5's learned bias per distance bucket, ALiBi's linear distance penalty added to scores, and RoPE (now the default, covered in Part B). They are applied inside attention, not added to the input.

## A4. Scaled dot-product self-attention

Attention lets each token build its new representation as a weighted average of the other tokens' values. The weights come from how well its query matches each key. Think of it as a soft dictionary lookup: the query asks "what am I looking for?", each key says "what do I contain?", and each value says "what do I hand over if chosen?".

```
Attention(Q, K, V) = softmax( Q·Kᵀ / √d_k  +  M ) · V
```

![scaled dot-product attention · one head](images/05-attention-one-head.png)

**Step by step for one head, with shapes:**

| Step | Computation | Shape |
| --- | --- | --- |
| Input | X | (B, T, d) |
| Projections | Q = XW\_Q, K = XW\_K, V = XW\_V, each W is (d, d\_k) | (B, T, d\_k) each |
| Scores | QKᵀ / √d\_k | (B, T, T): row i holds query i's score against every key j |
| Mask | add M, with 0 = allowed and −∞ = blocked | (B, T, T) |
| Weights | softmax over the last axis (over keys) | (B, T, T), each row sums to 1 |
| Output | weights · V | (B, T, d\_k) |

**Why divide by √d\_k (must get right).** Assume the components of q and k are independent with mean 0 and variance 1. Then q·k = Σ qᵢkᵢ is a sum of d\_k terms, each with variance 1, so Var(q·k) = d\_k and the standard deviation is √d\_k. With d\_k = 64, raw scores have a standard deviation of about 8. Softmax over logits that large is nearly one-hot, or *saturated*. Its gradient, which is proportional to p(1 − p), is then almost zero for every entry, so learning stalls. Dividing by √d\_k brings the variance back to 1, which keeps the softmax in a range where gradients flow. It is a variance-preserving rescale, not a learned temperature.

**Masks: two kinds, both applied before softmax**

- **Padding mask:** sequences in a batch are padded to the same length, and pad positions must not be attended to. Set the score to −∞ in every *key* column that is a pad. Shape (B, 1, 1, S) broadcast over heads and queries.
- **Causal (look-ahead) mask, must get right:** in a decoder, position i may attend only to positions j ≤ i. Set the score to −∞ where j > i, which is the strict upper triangle of the T×T matrix. After softmax those weights are exactly 0.

![causal mask and padding mask](images/06-masks.png)

**Why the causal mask matters.** It lets the model train on all T next-token predictions *in parallel* in one forward pass (teacher forcing). No position can cheat by seeing the token it must predict. Training then matches inference, where future tokens do not exist yet.

**Why add −∞ before softmax rather than zero out after:** zeroing weights after softmax would leave rows that no longer sum to 1. Adding −∞ before softmax renormalizes over the allowed keys automatically. In practice, use a large negative number or the dtype minimum, because a row that is entirely −∞ gives NaN.

**Cost.** Computing scores costs O(T²·d) time, and storing the T×T matrix costs O(T²) memory per head. This quadratic cost is the core scaling problem behind FlashAttention, sparse attention and long-context work (Block 5).

**Self-attention vs cross-attention:** in self-attention Q, K and V all come from the same sequence. In cross-attention Q comes from one sequence (the decoder) and K and V come from another (the encoder memory), so the score matrix is (T, S).

## A4b. Attention sinks: where attention goes when nothing matches

Trained LLMs put a surprisingly large share of attention on the **first few tokens**, even when those tokens carry no useful meaning. These tokens are called **attention sinks**. They are a direct side effect of the softmax in A4, and they matter in practice for long-context and streaming inference (Block 5).

![attention sinks · schematic map and three KV-cache policies](images/07-attention-sinks.png)

### Why they appear

- **Softmax must spend all of its weight.** Each row of attention weights sums to exactly 1. When a head's query matches nothing useful in the context, it cannot attend to "nothing"; the weight has to land somewhere. Xiao et al. (2023) attribute sinks to exactly this sum-to-one constraint.
- **The first tokens are the natural dumping ground.** Under the causal mask (A4), the first token is visible to every later token, so it is the easiest place for training to learn to park unused attention (also Xiao et al.).
- **Sinks act like a learned bias, not content.** Later analyses describe sink tokens as behaving like key biases that absorb excess attention and contribute little to the value output (Gu et al., 2024). They are linked to "massive activations": a handful of hidden-state values far larger than the rest (about 10,000× the median in LLaMA2-7B; the paper's abstract gives 100,000× as an example), which concentrate attention on their tokens and act as implicit bias terms (Sun et al., 2024).
- **It's the normalization that causes it.** Gu et al. report that when softmax is replaced by sigmoid attention, which has no sum-to-one normalization, sinks did not emerge in models up to 1B parameters. They also report that sinks emerge only after effective optimization on enough training data.

### Why you care in practice

- **The sliding-window trap:** a natural way to cap KV-cache memory is to keep only the most recent W tokens. Xiao et al. found that the model's quality **collapses** once the sequence exceeds the window and the first token's keys and values are evicted, even though that token means nothing semantically.
- **The StreamingLLM fix:** keep the KV of the **first four tokens** (the sinks) plus a rolling window of recent tokens. Positions are assigned by place in the cache, not in the original text. The authors report stable language modelling on up to 4 million tokens with Llama-2, MPT, Falcon and Pythia, and up to 22.2× speedup over re-computing a sliding window. Block 5 covers this as a KV-cache eviction policy.
- **Designing sinks in:** Xiao et al. show that adding a dedicated learnable "sink" token at the start of every training sample further improves streaming. OpenAI's gpt-oss models go further: their model card says each attention head has a **learned bias in the softmax denominator**, which "enables the attention mechanism to pay no attention to any tokens".

### The learned-sink softmax (as in gpt-oss)

```
Plain softmax:          w_j = exp(s_j) / Σ_k exp(s_k)                 weights always sum to 1
Softmax with a sink b:  w_j = exp(s_j) / ( exp(b) + Σ_k exp(s_k) )    weights sum to less than 1
```

The extra term exp(b) acts as an invisible token that soaks up attention, so a head can choose to attend weakly to everything. Tested in NumPy, for a query with no strong match (scores 0.1, −0.2, 0.0, 0.05):

| Variant | Weights on the 4 tokens | Total attention used |
| --- | --- | --- |
| Plain softmax | 0.278, 0.206, 0.252, 0.264 | 1.000 (forced) |
| Sink logit b = 0 | 0.222, 0.165, 0.201, 0.211 | 0.799 |
| Sink logit b = 2 | 0.097, 0.072, 0.088, 0.093 | 0.350 |

```python
import numpy as np
def softmax_with_sink(s, b):          # s: scores for real tokens, b: learned sink logit (one per head)
    m = max(s.max(), b)
    e = np.exp(s - m)
    return e / (np.exp(b - m) + e.sum())
```

**One-line summary:** *"Softmax forces every head to spend all its attention, so trained models learn to dump unused attention on the first tokens. That's why naive sliding-window KV caches break when those tokens are evicted. The fixes are to keep the sink tokens (StreamingLLM) or to give each head an explicit sink term in the softmax (as gpt-oss does)."*

## A5. Multi-head attention (MHA)

Multi-head attention runs h smaller attentions in parallel, each in its own d\_k = d/h subspace, then concatenates the results and mixes them with W\_O. Total compute is about the same as one full-width head, but each head can learn a different pattern of who looks at whom.

```
head_i = Attention( X·W_Q(i), X·W_K(i), X·W_V(i) )
MHA(X) = Concat(head_1, …, head_h) · W_O
```

![multi-head attention · split, attend, concat, mix](images/08-multi-head-attention.png)

**How it is actually implemented** (the reshape trick worth being able to write):

| Step | Operation | Shape (d = 512, h = 8, d\_k = 64) |
| --- | --- | --- |
| 1 | Q = X W\_Q with one big W\_Q of shape (d, d); same for K, V | (B, T, 512) |
| 2 | reshape to split heads | (B, T, 8, 64) |
| 3 | transpose heads forward | (B, 8, T, 64) |
| 4 | scores = Q Kᵀ / √64 (batched over B and h) | (B, 8, T, T) |
| 5 | mask, softmax over last axis | (B, 8, T, T) |
| 6 | multiply by V | (B, 8, T, 64) |
| 7 | transpose back and reshape (concat heads) | (B, T, 512) |
| 8 | output projection W\_O, shape (d, d) | (B, T, 512) |

**Why several heads instead of one big one:**

- One softmax produces one weighted average per query. If a token needs to gather from its subject *and* its previous token at the same time, one head must blur the two. Several heads can each attend sharply to a different place.
- Heads specialize. Probing studies find heads that track the previous token, syntactic dependencies, coreference, and "induction" (copying what followed an earlier occurrence of the current token, which Olsson et al. (2022) hypothesize drives much of in-context learning, while calling their evidence for large models preliminary).
- W\_O is what lets the heads' outputs interact. Without it, each head's output would land in a fixed slice of the vector.

**Parameters:** W\_Q, W\_K, W\_V and W\_O are each d × d, so **4d²** (plus 4d if there are biases). This does not depend on h: more heads just slices the same matrices more finely.

**Trade-off in h:** more heads give more patterns but a smaller d\_k per head, so each head's dot product is lower-rank. Too many tiny heads hurt quality. Models with d\_k = 64 or 128 are the norm.

**Bridge to Part B:** in MHA every head has its own K and V. At inference those K and V are cached for every past token, which makes the cache large. MQA and GQA share K and V across heads to shrink it.

## A6. FFN, residual connections and LayerNorm

Attention moves information *between* tokens. The FFN processes each token *on its own*. Residuals and LayerNorm are what let you stack dozens of these layers and still train them.

![FFN shape · LayerNorm vs BatchNorm pooling](images/09-ffn-layernorm.png)

### Position-wise feed-forward network

```
FFN(x) = max(0, x·W1 + b1) · W2 + b2        W1: d × d_ff,   W2: d_ff × d
```

- The same two-layer MLP is applied to every position independently, so it is equivalent to a 1×1 convolution. It expands to d\_ff = 4d (2048), applies the nonlinearity, then projects back to d. Shape: (B, T, d) → (B, T, d\_ff) → (B, T, d).
- It holds about **two-thirds of each block's parameters** (8d² of 12d²).
- **Its role:** attention is mostly a weighted averaging step and is linear in V. The FFN supplies the per-token nonlinear transformation. Interpretability work views FFN layers as key-value memories that store much of the model's factual knowledge.
- ReLU in the original; GELU in BERT and GPT-2; SwiGLU in modern LLMs (Part B).

### Residual connections

Every sublayer is wrapped as x + Sublayer(x), so each layer learns a *correction* to its input rather than a whole new representation.

- **Gradient highway:** the derivative of x + F(x) with respect to x is I + ∂F/∂x. The identity term means gradients reach early layers undiminished, even through dozens of layers. This is the same idea as ResNets.
- **Residual stream view:** treat the d-dimensional vector per token as a shared channel or "bus". Each attention and FFN layer reads from it and adds its output back. Embeddings write first, and the LM head reads last.
- Residuals require every sublayer's output to have the same width d. That is why W\_O and W\_2 project back to d.

### LayerNorm (must get right)

For **each token's vector** x ∈ ℝ^d separately:

```
μ     = (1/d) · Σ_j x_j                  mean over the d features
σ²    = (1/d) · Σ_j (x_j − μ)²          variance over the d features
LN(x) = γ ⊙ (x − μ) / √(σ² + ε)  +  β     γ, β learnable, size d
```

- The statistics are computed **over the d features of one token**, not over the batch and not over time. Each of the B×T vectors is normalized independently.
- **γ (gain) and β (bias)** are learnable vectors of length d, initialized to 1 and 0. They let the network undo or rescale the normalization when useful. That gives 2d parameters per LayerNorm.
- **Why LayerNorm and not BatchNorm for sequences:** BatchNorm uses statistics across the batch. Those are noisy with small batches, awkward with variable-length padded sequences, and must be swapped for running averages at inference. LayerNorm depends on nothing but the token itself, so it behaves identically in training and inference, for any batch size, including batch size 1 during generation.
- **Purpose:** it keeps activations at a stable scale from layer to layer, which smooths optimization.

### Post-norm: the original arrangement

The 2017 paper applied LayerNorm **after** adding the residual:

```
x ← LN( x + Dropout(Sublayer(x)) )
```

This works but is hard to train deep: it needs a careful learning-rate warmup. Almost every modern model moved LayerNorm *inside* the residual branch (pre-norm). Part B explains why, with a diagram.

**Dropout** in the original (rate 0.1) was applied to each sublayer's output before the residual add, and to the sum of embeddings and positional encodings. The paper also used label smoothing of 0.1.

## A7. Encoder vs decoder vs encoder-decoder: how data flows and what comes out

All three families are built from the same parts. What separates them is the **attention mask** and **whether cross-attention exists**. Those two choices decide what each output vector has seen, and so what the model is good for.

![the three families · input → stack → output → use](images/10-three-families.png)

Dashed arrows are the generation loop: decoders feed their own output back in, while an encoder produces its vectors in one pass.

### Encoder-only (BERT, RoBERTa, DeBERTa, sentence encoders)

**Flow:**

1. Input: `[CLS] the river bank flooded [SEP]` → token embeddings + segment embeddings + positions → (B, T, d).
2. N blocks, each with **bidirectional** self-attention (padding mask only) and an FFN. In every layer, every token attends to every token, both left and right.
3. Layer by layer, each vector absorbs more context: early layers capture local and syntactic patterns, later layers more semantic, task-relevant ones.

**What the final encoder block outputs:** a sequence of **contextual token vectors H, shape (B, T, d)**, one per input token and the same length as the input. Each vector encodes its token *in the context of the whole sentence*. There is no single sentence vector unless you make one: take the `[CLS]` position or pool (mean) over tokens.

**Pretraining:** masked language modelling (MLM). Mask about 15% of tokens and predict them from both sides. BERT also used next-sentence prediction, which RoBERTa later showed was unnecessary.

**How the output is consumed:** a classifier on the `[CLS]` or pooled vector (sentiment, intent), a per-token classifier on each vector (NER, POS tagging), start and end pointers over the vectors (extractive QA), or the pooled vector as a sentence embedding (search, RAG). Encoders **cannot generate text** naturally, because nothing was trained to predict the next token.

### Decoder-only (GPT, LLaMA, Mistral, Qwen, Claude-style LLMs)

**Flow:**

1. Input: `<bos> The capital of France is` → embeddings (+ positions) → (B, T, d).
2. N blocks, each with **causal** (masked) self-attention and an FFN. Token t sees only tokens 1..t.
3. Final norm → LM head → **logits (B, T, V)**.

**What the final block outputs:** hidden states (B, T, d), where **the vector at position t summarizes only the prefix up to t**. Each is projected to a distribution over the next token. Only the **last position** has seen the entire input, which matters when you use decoders for embeddings (see "Using each family in practice").

**Training:** feed the whole sequence once. Position t's logits are scored against token t+1 (shifted targets), so a sequence of T tokens gives T training signals in one pass.

**Inference loop:** (a) **prefill:** run the whole prompt in parallel and take the last position's logits; (b) sample a token; (c) append it and run only the new token, reusing cached K and V from earlier positions (the KV cache, Block 5); (d) repeat until `<eos>`.

### Encoder-decoder (original Transformer, T5, BART, Whisper)

**Flow:**

1. The **encoder** reads the source with bidirectional attention, **once**, and produces memory M with shape (B, S, d).
2. The **decoder** reads the target prefix. Each decoder block has three sublayers:
   1. **Masked self-attention** over the target prefix (causal mask), shape (B, h, T, T)
   2. **Cross-attention:** Q from the decoder state, **K and V from the encoder memory M**. The score matrix is (B, h, T, S), with no causal mask on the source (only padding). This is where the decoder "reads" the source.
   3. **FFN**
3. Final decoder output → LM head → logits (B, T, V) over the next target token.

**Key details worth knowing:**

- **Every** decoder layer cross-attends to the **final** encoder layer's output, not to the matching encoder layer.
- Each decoder layer has its own cross-attention W\_K and W\_V, so each layer projects M differently.
- At inference the encoder runs once. The cross-attention K and V for M are computed once and reused for every generated token.
- Pretraining is usually span corruption (T5: replace spans with sentinels and generate the missing spans) or denoising (BART).

### Side-by-side

|  | Encoder-only | Decoder-only | Encoder-decoder |
| --- | --- | --- | --- |
| Self-attention mask | Bidirectional (padding only) | Causal | Encoder bidirectional; decoder causal |
| Cross-attention | No | No | Yes, decoder → encoder memory |
| Final output | Contextual vector per input token (B, T, d) | Next-token logits per position (B, T, V) | Next-token logits over target (B, T, V) |
| Each output vector has seen | Whole input | Its own prefix | Whole source + target prefix |
| Pretraining objective | MLM | Next-token prediction (CLM) | Span corruption / denoising |
| Natural tasks | Classification, NER, embeddings, reranking | Generation, chat, reasoning, any task via prompting | Translation, summarization, speech-to-text |
| Examples | BERT, RoBERTa, DeBERTa, MiniLM, BGE, E5 | GPT, LLaMA, Mistral, Qwen, Gemma | Original Transformer, T5, BART, Whisper |

**One-line answer for "encoder vs decoder":** *An encoder gives every token a representation conditioned on the whole input, which suits understanding tasks. A decoder gives every position a prediction of the next token conditioned only on the past, which suits generation. An encoder-decoder uses the first to read a source and the second to write a target, joined by cross-attention.*

## A8. Worked shape trace (redo this on paper)

This traces one concrete example through every layer: batch B = 2, source length S = 10, target length T = 8, d = 512, h = 8, d\_k = 64, d\_ff = 2048, V = 32,000. Being able to say these shapes aloud is the single most-tested Block 1 skill.

### Decoder-only block (GPT/LLaMA style), input of B = 2 sequences of T = 8 tokens

| # | Step | Operation | Output shape |
| --- | --- | --- | --- |
| 1 | Token IDs | integers | (2, 8) |
| 2 | Embedding lookup | E\[ids\], E is (32000, 512) | (2, 8, 512) |
| 3 | Add positions (or RoPE later, inside attention) | + PE\[:8\] broadcast from (8, 512) | (2, 8, 512) |
| 4 | Norm (pre-norm) | per token, over 512 features | (2, 8, 512) |
| 5 | Q, K, V projections | x · W, each W is (512, 512) | (2, 8, 512) each |
| 6 | Split heads | reshape → (2, 8, 8, 64), transpose | (2, 8, 8, 64) = (B, h, T, d\_k) |
| 7 | Scores | Q Kᵀ / √64 | (2, 8, 8, 8) = (B, h, T, T) |
| 8 | Causal mask + softmax | add −∞ above diagonal, softmax over last axis | (2, 8, 8, 8) |
| 9 | Weighted values | weights · V | (2, 8, 8, 64) |
| 10 | Merge heads | transpose, reshape | (2, 8, 512) |
| 11 | Output projection | · W\_O (512, 512) | (2, 8, 512) |
| 12 | Residual add | x + attn\_out | (2, 8, 512) |
| 13 | Norm | per token | (2, 8, 512) |
| 14 | FFN up | · W\_1 (512, 2048), then activation | (2, 8, 2048) |
| 15 | FFN down | · W\_2 (2048, 512) | (2, 8, 512) |
| 16 | Residual add | x + ffn\_out | (2, 8, 512) |
| — | Repeat steps 4–16 for N blocks | shape never changes inside the stack | (2, 8, 512) |
| 17 | Final norm | per token | (2, 8, 512) |
| 18 | LM head | · W\_Uᵀ (512 → 32000) | (2, 8, 32000) |
| 19 | Loss | cross-entropy vs targets shifted by one, shape (2, 8) | scalar |

Two invariants worth stating: **the block maps (B, T, d) → (B, T, d)**, which is why blocks stack, and **the only T×T object is the attention matrix**, which is where the quadratic cost lives. Here it holds 2 × 8 × 8 × 8 = 1,024 numbers. At T = 8,192 it would be 2 × 8 × 8192² ≈ 1.07 billion numbers per layer if materialized, which is why FlashAttention never stores it.

### Extra shapes in an encoder-decoder (source S = 10, target T = 8)

| Step | Shape |
| --- | --- |
| Source IDs → embeddings | (2, 10) → (2, 10, 512) |
| Encoder self-attention scores (bidirectional, padding mask only) | (2, 8, 10, 10) |
| Encoder output = memory M | (2, 10, 512) |
| Decoder masked self-attention scores | (2, 8, 8, 8) |
| Cross-attention: Q from decoder | (2, 8, 8, 64) |
| Cross-attention: K, V from M | (2, 8, 10, 64) each |
| Cross-attention scores | **(2, 8, 8, 10) = (B, h, T, S)**, rectangular |
| Cross-attention output after merge and W\_O | (2, 8, 512), back to the decoder's length |
| Logits | (2, 8, 32000) |

The cross-attention output has the **decoder's** length T, because there is one query per target position. The source length S disappears inside the weighted sum.

### Encoder-only output for a classification head

H (2, 10, 512) → take position 0 (`[CLS]`) or mean-pool over non-pad tokens → (2, 512) → linear layer → (2, num\_classes).

## A9. Parameter count: where "\~12d² per block" comes from

One standard block has about **12d² parameters**: 4d² in attention and 8d² in the FFN. Biases and norms add only O(d), which is negligible.

![parameter budget per block](images/11-parameter-budget.png)

| Component | Matrices | Parameters |
| --- | --- | --- |
| Attention | W\_Q, W\_K, W\_V, W\_O, each d × d | 4d² (+ 4d biases) |
| FFN with d\_ff = 4d | W\_1: d × 4d, W\_2: 4d × d | 8d² (+ 5d biases) |
| 2 LayerNorms | γ, β each of size d | 4d |
| **Block total** |  | **≈ 12d²** |
| Decoder block in an encoder-decoder | adds cross-attention, another 4d² | ≈ 16d² |

**Whole model:**

```
P ≈ N · 12d²   +   V·d (tied embeddings)
               [+ V·d more if untied]   [+ L_max·d for learned positions]
```

**Sanity checks you can do by hand:**

- **GPT-2 small** (d = 768, N = 12, V = 50,257, 1,024 learned positions, tied): blocks 12 × 12 × 768² ≈ 84.9M; embeddings 50,257 × 768 ≈ 38.6M; positions 1,024 × 768 ≈ 0.8M. Total ≈ 124M, which matches.
- **Original base Transformer** (d = 512, 6 + 6 layers, \~37k shared vocabulary): encoder 6 × 12d² ≈ 18.9M; decoder 6 × 16d² ≈ 25.2M; shared embedding 37,000 × 512 ≈ 18.9M. Total ≈ 63M, close to the reported 65M.
- **LLaMA-2 7B** (d = 4,096, N = 32, d\_ff = 11,008 with SwiGLU, so three FFN matrices, V = 32,000, untied): attention 4d² ≈ 67.1M; FFN 3 × 4,096 × 11,008 ≈ 135.3M; per block ≈ 202M; × 32 ≈ 6.48B; embeddings plus LM head 2 × 32,000 × 4,096 ≈ 0.26B. Total ≈ 6.74B, the published "7B".

**Why SwiGLU still gives about 12d²:** SwiGLU uses three matrices instead of two. Models set d\_ff ≈ (8/3)d, so 3 · d · (8/3)d = 8d², the same budget as a 4d ReLU FFN. LLaMA-2 7B uses 11,008 ≈ 2.69d. **With GQA,** W\_K and W\_V shrink to d × (n\_kv · d\_k), so attention drops below 4d².

**Two takeaways to say aloud:**

- Parameters scale with **d² · N** and do **not** depend on sequence length T. Compute and memory for attention depend on T².
- Rule of thumb for compute: a forward pass costs about **2P FLOPs per token**, and training (forward plus backward) about **6P FLOPs per token**. This feeds directly into Block 2's scaling laws.

## A10. Worked example: "I'm learning and I'm" through a decoder

This section follows one prompt through a modern decoder-only LLM (the LLaMA-style block from Part B), from raw text to the next word. It then shows the same sentence as a training example. Shapes use d = 4,096 (as in LLaMA-2 7B) so the numbers feel real; the logic is identical for any size.

![E1 through a decoder · one column per token](images/12-e1-through-decoder.png)

**About the numbers in this section:** the shapes and the visibility table are exact. The token split is **illustrative**, because the true split depends on the tokenizer and none is installed in this workspace (code to check it yourself is at the end). The logits in step 5 are **toy values** I chose to show the arithmetic; the probabilities and loss computed from them were run in code.

### Step 1. Tokenize

```
"I'm learning and I'm"  →  [ I ] [ 'm ] [ ▁learning ] [ ▁and ] [ ▁I ] [ 'm ]      T = 6
```

- Many models also prepend a `<bos>` token, giving T = 7. It is left out here for clarity.
- **Notice:** both `'m` tokens get the **same ID**. At this stage nothing tells them apart. Only position and context will.

### Step 2. Look up embeddings

- IDs (1, 6) → rows of the embedding table E (V × 4,096) → **X with shape (1, 6, 4096)**.
- The two `'m` rows are still **identical vectors**: embeddings are static.
- In a LLaMA-style model **nothing is added for position here**. Position enters later, inside attention, through RoPE. (The 2017 model would add sinusoidal PE at this step instead.)

### Step 3. Pass through each of the N blocks (N = 32 for LLaMA-2 7B)

Every block does the same six things, and the shape stays (1, 6, 4096) throughout:

1. **RMSNorm** each token's vector.
2. **Project** each token to q, k and v, then split into heads: (1, 32, 6, 128).
3. **RoPE** rotates each q and k by its own position. From here on, the two `'m` tokens behave differently in attention, because one sits at position 1 and the other at position 5.
4. **Causal attention:** each position mixes the value vectors of itself and every earlier position, weighted by query-key match. Who can see whom:

| Position | Token | Can attend to |
| --- | --- | --- |
| 0 | I | I |
| 1 | 'm | I, 'm |
| 2 | ▁learning | I, 'm, ▁learning |
| 3 | ▁and | I, 'm, ▁learning, ▁and |
| 4 | ▁I | I, 'm, ▁learning, ▁and, ▁I |
| 5 | 'm | all six tokens |

5. **Add** the attention output back into the residual stream, then **RMSNorm** again and apply the **SwiGLU FFN** to each token separately, and **add** that too.
6. Pass the result to the next block.

**What the layers make possible here (mechanism, not a measured result):** position 5 ("'m") can attend back to position 2 ("learning"). It sees that the earlier "I'm" was followed by "learning". A head that copies "what followed the last occurrence of my token" (an induction head, A5) would push the prediction toward "learning". Other heads and the FFN layers add general knowledge: after "I'm learning and I'm", phrases like "going" or "trying" are common English continuations.

### Step 4. Final norm and LM head

- After block N: final RMSNorm → H with shape (1, 6, 4096) → LM head → **logits with shape (1, 6, 32000)**.
- **Every row is a prediction of the next token given only that row's prefix:** row 0 predicts what follows "I", row 2 what follows "I'm learning", and **row 5 what follows the full prompt**.
- At inference only **row 5** is used. Rows 0–4 matter for training (step 7) and are cached during generation (step 6).

### Step 5. From logits to the next token

Suppose row 5's logits for four candidate words are as below. These are **toy values**, and the real vocabulary has 32,000 entries. Softmax turns them into probabilities:

| Candidate | Toy logit | Probability at temperature 1.0 | Probability at temperature 0.7 |
| --- | --- | --- | --- |
| going | 3.2 | 0.443 | 0.514 |
| learning | 2.9 | 0.328 | 0.335 |
| trying | 2.1 | 0.148 | 0.107 |
| not | 1.5 | 0.081 | 0.045 |

- **Greedy decoding** picks "going". **Sampling** picks "learning" about a third of the time at temperature 1.0.
- Lower temperature divides the logits by a number below 1, which sharpens the distribution toward the top choice (0.443 → 0.514). Top-k, top-p and their trade-offs are covered in Block 5.

### Step 6. Append and repeat (the generation loop)

1. Append the chosen token: "I'm learning and I'm going", so T = 7.
2. Run the model again and read the logits of the **new last row**.
3. Repeat until the model emits `<eos>` or hits a length limit.

**Why this is not as wasteful as it sounds:** under the causal mask, adding token 7 cannot change rows 0–5. Their keys and values can therefore be **stored and reused** (the KV cache), and each new step only computes the new token's row. The first pass over the whole prompt is called **prefill**; each later one-token step is a **decode** step. Block 5 covers the cache size formula and why decode is memory-bound.

![the generation loop · prefill, pick, append, decode](images/13-generation-loop.png)

### Step 7. The same sentence as training data

If the training text is "I'm learning and I'm going" (7 tokens):

| Position | Input token | Target (next token) |
| --- | --- | --- |
| 0 | I | 'm |
| 1 | 'm | ▁learning |
| 2 | ▁learning | ▁and |
| 3 | ▁and | ▁I |
| 4 | ▁I | 'm |
| 5 | 'm | ▁going |

- Inputs are tokens 0–5 and targets are tokens 1–6: the same sequence **shifted by one**.
- One forward pass gives **6 predictions and 6 losses at once**. That parallelism exists only because the causal mask stops each row from seeing its own target. In general, a T-token training sequence gives T − 1 predictions.
- The loss at position 5 is −ln p("going"). With the toy logits above, that is −ln 0.443 = **0.814**. Training adjusts every weight to make this smaller, summed over all positions and billions of sequences. Block 2 picks up here.

### Check the real token split yourself (untested here)

```python
# pip install tiktoken   (OpenAI's tokenizer library; cl100k_base is a GPT-4-era encoding)
import tiktoken
enc = tiktoken.get_encoding("cl100k_base")
ids = enc.encode("I'm learning and I'm")
print(ids)
print([enc.decode([i]) for i in ids])   # the actual token strings
```

Run it and compare with the illustrative split above. Different tokenizers (LLaMA's SentencePiece, GPT's tiktoken) split "I'm" differently, which is exactly why token counts vary between models.

## Part B: From the 2017 Transformer to the modern LLM block

A 2024–2026 open LLM (LLaMA-3, Mistral, Qwen, Gemma, DeepSeek) is still the 2017 block at heart. About eight targeted changes, each fixing a specific problem, turn it into the modern recipe: **decoder-only + pre-norm + RMSNorm + RoPE + SwiGLU + GQA + no biases**, with MoE at the largest scales.

![2017 block vs modern LLM block](images/14-vanilla-vs-modern-block.png)

| Component | 2017 vanilla | Modern default | Problem it solves |
| --- | --- | --- | --- |
| Overall shape | Encoder-decoder | Decoder-only | One simple objective on unlimited unlabeled text; every task becomes text-in, text-out |
| Norm placement | Post-norm | Pre-norm | Unstable gradients in deep stacks; heavy warmup dependence |
| Norm type | LayerNorm | RMSNorm | Same quality, fewer operations, faster |
| Positions | Sinusoidal, added to input | RoPE, applied to Q and K in every layer | Relative position, better length behaviour, extendable context |
| FFN activation | ReLU | SwiGLU (gated) | Better quality at the same parameters and compute |
| K/V heads | One per query head (MHA) | Shared across query groups (GQA) | KV-cache memory and decode bandwidth |
| Biases | Everywhere | Mostly removed | Simplicity and stability; little quality lost |
| Dropout | 0.1 | \~0 in pretraining | Single pass over huge data, so overfitting is not the bottleneck |
| Context | 512 | 8k–128k+ | FlashAttention, RoPE scaling, sliding windows |
| FFN at large scale | Dense | Mixture-of-Experts (some models) | More parameters without more compute per token |

### B1. Encoder-decoder → decoder-only

- **Training signal:** next-token prediction turns every token of raw text into a label. No pairing or masking scheme is needed, and nothing is wasted (MLM learns from only the \~15% of masked tokens).
- **Generality:** with in-context learning and instruction tuning, one decoder handles classification, translation, QA and code by framing each as text continuation. This was GPT-3's main finding, and it removed the need for task-specific architectures.
- **Simplicity at scale:** one stack, one mask, one KV cache, and fewer engineering choices. Studies comparing architectures at equal compute found causal decoders best for zero-shot generation after pretraining.
- **What was given up:** bidirectional context. That is why encoders still win for embeddings and reranking per unit of compute, and encoder-decoders survive where input and output are distinct modalities, as in Whisper.

### B2. Post-norm → pre-norm (must get right)

```
Post-norm:  x_(l+1) = LN( x_l + F(x_l) )
Pre-norm:   x_(l+1) = x_l + F( LN(x_l) )
```

![post-norm vs pre-norm residual block](images/15-pre-vs-post-norm.png)

The only difference is where LayerNorm sits relative to the residual add. That one move decides whether gradients get a clean highway.

**Why pre-norm trains more stably:**

- In **pre-norm**, unrolling the recursion gives x\_L = x\_0 + Σ F\_l(…). There is a **clean identity path** from the output back to the embeddings. The gradient ∂x\_L/∂x\_l contains an identity term that no LayerNorm touches, so gradient size stays well-behaved at any depth.
- In **post-norm**, the residual path passes **through a LayerNorm at every layer**, so the identity shortcut is broken N times. Xiong et al. (2020) showed that at initialization the expected gradients of parameters near the output are large. A normal learning rate early in training then causes divergence. That is why post-norm *needs* a careful warmup, and why it gets fragile beyond about 12–24 layers.
- **Practical result:** pre-norm trains deep models reliably, tolerates larger learning rates, and depends far less on warmup. The original paper used 6 layers; LLaMA-3 70B uses 80. GPT-2 (2019) was an early adopter: it moved LayerNorm to the input of each sub-block and added a final LayerNorm.

**Costs and fixes:**

- Pre-norm needs a **final norm** before the LM head, because the residual stream itself is never normalized.
- The residual stream's magnitude grows with depth, so late layers' contributions are relatively smaller. Liu et al. (2020) argue that weak dependence on the residual branch, as in pre-norm, can limit final quality. This is one reason post-norm variants keep being revisited.
- Hybrids try to get both: DeepNorm scales the residual to make post-norm stable; "sandwich" norms (CogView) add a LayerNorm at the end of each residual branch as well; **QK-norm** normalizes queries and keys to stop attention logits exploding (Gemma 3 adopted it in place of Gemma 2's logit soft-capping; OLMo 2 uses it too).

### B3. LayerNorm → RMSNorm

```
RMSNorm(x) = γ ⊙ x / √( (1/d)·Σ_j x_j² + ε )        no mean subtraction, no β
```

RMSNorm drops mean subtraction and the bias β, keeping only rescaling by the root-mean-square and the gain γ. Zhang & Sennrich (2019) argued that LayerNorm's benefit comes from re-*scaling*, not re-*centering*. RMSNorm matched LayerNorm quality with lower runtime, 7–64% faster in their tests. It is still per token and over features, so the "not over the batch" point applies equally. Parameters: d per norm.

### B4. Sinusoidal / learned → RoPE (Rotary Position Embedding)

**Mechanism:** split q and k into d/2 pairs. For a token at position m, rotate pair i by angle m·θ\_i, where θ\_i = base^(−2i/d) and the base is 10,000 (LLaMA-3 uses 500,000).

```
Rotate pair i of a vector at position m by angle m·θ_i:

  q'_2i   = q_2i · cos(mθ_i) − q_2i+1 · sin(mθ_i)
  q'_2i+1 = q_2i · sin(mθ_i) + q_2i+1 · cos(mθ_i)

Key property:  (R_m q) · (R_n k) = q · (R_(n−m) k)
               → the score depends only on the offset n − m
```

![RoPE as rotation · why it is relative](images/16-rope.png)

**Why it won:**

- **Relative by construction:** rotations compose, so the score between positions m and n depends only on the offset n − m. Absolute positions cancel. This is the "relative offset as a linear map" idea from sinusoids, now applied exactly where it matters: the q·k dot product.
- **No parameters**, nothing added to the residual stream (token content stays clean), and it is applied in **every layer**, to Q and K only, not V.
- **Distance decay:** high-frequency pairs vary quickly with distance, which gives a mild bias toward nearby tokens.
- **Extendable:** context can be stretched after training by rescaling angles, through position interpolation, NTK-aware scaling, YaRN, or simply a larger base. This is how 4k models become 32k–128k models.
- It works with the KV cache: each key is rotated once by its own position and cached.

ALiBi (a linear distance penalty on scores) was a competitor with good length extrapolation, but RoPE became the default.

### B5. ReLU → GELU → SwiGLU

```
FFN_SwiGLU(x) = ( SiLU(x·W1) ⊙ x·W3 ) · W2          SiLU(z) = z · sigmoid(z)
```

![SwiGLU feed-forward](images/17-swiglu.png)

- **GELU** (BERT, GPT-2) is a smooth ReLU. It has no hard zero region, so there are fewer dead units and the gradients are smoother.
- **Gated linear units** multiply two projections: one passes through the activation and acts as a gate on the other. Shazeer (2020) found GLU variants, especially SwiGLU and GeGLU, gave better perplexity at matched parameters. The multiplicative interaction is more expressive than an activation applied to a single projection.
- Three matrices, so d\_ff ≈ (8/3)d to keep the 8d² budget (A9). Used by PaLM, LLaMA, Mistral and Qwen.

### B6. MHA → MQA → GQA

- During generation, every past token's K and V are cached per layer. Cache size = 2 × N × T × n\_kv\_heads × d\_k × bytes. Decoding is **memory-bandwidth-bound**: each new token must read the whole cache.
- **MQA (multi-query):** all query heads share 1 K/V head. The cache shrinks by a factor of h, but quality drops and training is less stable.
- **GQA (grouped-query):** query heads are split into g groups, each sharing one K/V head. With 8 K/V heads for 64 query heads (LLaMA-2 70B; LLaMA-2 used GQA only in its 34B and 70B models), the cache is 8× smaller with quality close to MHA. It is the default in LLaMA-3 (all sizes), Mistral and Qwen.
- **MLA** (DeepSeek-V2/V3) goes further: it caches a low-rank latent and reconstructs K and V from it.
- Full detail is in Block 5. For Block 1, know *what* changes: fewer K/V projections, and less cache memory.

![MHA vs GQA vs MQA · query heads sharing K/V heads](images/18-mha-gqa-mqa.png)

### B7. Smaller changes worth one line each

- **No biases** in linear layers and norms (LLaMA, PaLM): fewer parameters, better training stability, and negligible quality loss. Some models keep a bias on QKV (Qwen2).
- **Dropout ≈ 0** for pretraining: models see each token about once, so regularization does not help. Dropout returns in some fine-tuning.
- **Untied embeddings** at large scale (A2).
- **Longer context** through FlashAttention (exact attention, never materializing the T×T matrix), RoPE scaling, and sliding-window attention (Mistral 7B: a 4,096-token window per layer; stacked layers still see further).

### B8. Mixture-of-Experts (MoE): sparse FFNs

- Replace the single FFN with E expert FFNs and a small **router** that sends each token to its top-k experts (Mixtral 8x7B: 2 of 8 experts per layer, 47B total parameters, 13B active per token). The attention layers stay dense.
- **Why:** total parameters, and so capacity and knowledge, grow with E, while compute per token grows only with k. DeepSeek-V3 has 671B total parameters but about 37B active per token.
- **Costs:** all experts must sit in memory; a load-balancing loss (or bias) is needed so the router does not collapse onto a few experts; expert parallelism adds communication.
- One-line summary: *"MoE decouples parameter count from FLOPs per token."*

![Mixture-of-Experts routing · top-2 of 8](images/19-moe-routing.png)

### B9. Where the field is moving (as of late 2026, overview level)

- **Efficient attention for long context:** hybrids that mix a few full-attention layers with linear-attention or state-space layers (for example, the Mamba family), aimed at reducing the quadratic cost and the KV-cache growth.
- **KV-cache compression:** GQA, MLA, cache quantization, and sliding windows interleaved with global layers (Gemma 3 uses 5 local layers, each with a 1,024-token window, for every global layer).
- **Stability at scale:** QK-norm, logit soft-capping, and careful initialization.

You do not need depth here for Block 1. Being able to say *which bottleneck each idea targets* (quadratic attention, cache memory, or training stability) is enough.

## Part C: Beyond the core (overviews)

These topics come up in LLM discussions often enough that you should recognise and explain them, but they are **not** Block 1 must-get-rights. Aim for two or three sentences plus the trade-off for each. This part was added after checking Block 1 against the Stanford CS336 architecture lecture and the d2l.ai attention chapter.

| Topic | How often it comes up | What to be able to say |
| --- | --- | --- |
| C1. Efficient and long-context attention | Often | Window and sparse, linear, SSM/Mamba, hybrids, with trade-offs |
| C2. MoE routing and load balancing | Often | Top-k routing, capacity, auxiliary loss, shared experts |
| C3. Transformers beyond text | Common in multimodal work | ViT patches, CLIP, how a VLM plugs vision into an LLM |
| C4. Long-context RoPE | Sometimes | Position interpolation, NTK-aware, YaRN |
| C5. Architecture rules of thumb | Sometimes | d\_ff ratio, head size, depth vs width |
| C6. Output and attention-logit stability | Rarely | z-loss, soft-capping, QK-norm |
| C7. Parallel vs serial blocks | Rarely | GPT-J/PaLM formulation, about 15% faster |
| C8. Small but sharp details | Rarely | Prefix LM and UL2, left padding, exposure bias |

### C1. Getting past O(T²): efficient and long-context attention

Full attention costs O(T²) in compute and memory (A4). Four families attack this:

![efficient attention patterns · full, window, window + global, linear/SSM](images/20-efficient-attention.png)

- **Windowed and sparse attention:** each token attends to a local window, and a few chosen tokens attend globally. Longformer combines a local windowed attention with task-specific global attention, so cost **scales linearly** with length. BigBird adds global tokens (such as CLS) to a sparse pattern and also reaches linear cost. Mistral 7B's 4,096-token sliding window (B7) and Gemma 3's local:global layers (B9) are production versions. **Trade-off:** distant tokens interact only indirectly, through stacked layers or global tokens.
- **Linear attention:** replace exp(q·k) with a feature map φ, so attention becomes φ(Q)·(φ(K)ᵀV). Computing φ(K)ᵀV first (a d × d matrix) avoids the T × T matrix, reducing cost from O(T²) to O(T). Katharopoulos et al. (2020) report up to 4,000× faster autoregressive prediction on very long sequences. **Trade-off:** the approximation to softmax usually costs quality, which is why pure linear attention never replaced softmax attention in frontier LLMs.
- **State-space models (Mamba):** a recurrent state updated token by token, whose update parameters depend on the input ("selective"), so the model chooses what to keep. Mamba claims linear scaling in sequence length, about 5× the inference throughput of Transformers, and a 3B model matching Transformers twice its size. **Trade-off:** a fixed-size state must compress the whole past, which makes exact recall of long-ago details harder than with attention's full cache.
- **Hybrids:** stacks that mix a few full-attention layers with many cheaper layers (windowed, linear or SSM). This is an active direction (B9).
- **Plus systems-level tricks** that keep exact attention but make it cheaper: FlashAttention (exact, never stores the T×T matrix) and the KV-cache methods in Block 5.

**One-line summary:** *"Quadratic attention is the long-context bottleneck. You either restrict the pattern (windows plus global tokens), approximate softmax (linear attention), replace attention with a recurrent state (SSMs like Mamba), or mix them. Each trades some exact long-range recall for linear cost."*

### C2. Mixture-of-Experts in more depth

B8 gave the idea: many FFN experts and a router, with only top-k active per token. The details worth knowing:

- **Origin:** Shazeer et al. (2017) introduced a sparsely-gated MoE layer in which a trainable gating network picks a sparse combination of experts per example, reporting over 1,000× capacity gains with minor efficiency loss.
- **Top-k choice:** Switch Transformer routes each token to **a single expert** (k = 1) for simplicity and lower routing cost. Mixtral uses top-2 of 8. DeepSeek-V3 uses 8 of 256 routed experts, plus 1 shared expert.
- **Capacity and dropped tokens:** each expert processes at most *capacity = (tokens per batch ÷ number of experts) × capacity factor* tokens. Overflow tokens are **dropped**: the expert is skipped and the token passes through on the residual connection (Switch Transformer).
- **Load balancing:** without help, the router collapses onto a few experts. Switch adds an auxiliary loss, α · N · Σᵢ fᵢ · Pᵢ, where fᵢ is the fraction of tokens sent to expert i and Pᵢ is the router's average probability for it, with α = 0.01. It is smallest when routing is uniform. Tested for 4 experts: 0.01 when uniform vs 0.04 when collapsed onto one expert.
- **DeepSeek's refinements:** DeepSeekMoE splits experts into many smaller **fine-grained** experts and isolates a few **shared** experts that every token uses (common knowledge), so routed experts can specialize. DeepSeek-V3 replaces the auxiliary loss with a per-expert **bias** added to routing scores only for expert selection, nudged down for overloaded experts and up for underloaded ones.
- **Systems cost:** all experts must be in memory, and experts spread across GPUs need all-to-all communication (expert parallelism, Block 5). DeepSeek-V3 limits each token to at most 4 nodes.

### C3. Transformers beyond text

The same block works on any input that can be turned into a sequence of vectors.

![vision-language model wiring · LLaVA](images/21-vision-language-model.png)

- **ViT (Vision Transformer):** cut the image into fixed-size patches (16×16 in the paper's title), flatten each patch, and project it linearly to d. Prepend a learnable \[class\] token (like BERT's \[CLS\]) and add learnable 1-D position embeddings, then run a standard encoder. ViT matches or beats strong CNNs **when pretrained on large datasets**. With little data, CNNs' built-in locality bias still helps.
- **CLIP:** an image encoder and a text encoder trained contrastively to predict which caption goes with which image, on 400 million image-text pairs from the internet. The result is a shared embedding space, giving zero-shot classification by comparing an image with text prompts. It is the same bi-encoder and InfoNCE idea as sentence embeddings in the practice section below.
- **Vision-language models (LLaVA as the reference design):** a pretrained **CLIP ViT-L/14** encodes the image, and a trainable **projection** maps its patch features into the LLM's word-embedding space. These "visual tokens" sit in front of the text tokens of a decoder LLM (Vicuna in LLaVA). Training has two stages: first train only the projection to align features (on 595K image-text pairs), then fine-tune the projection and the LLM on instruction data, with the vision encoder frozen.
- **Audio:** Whisper (practice section) turns audio into log-Mel frames and uses an encoder-decoder.

**Why this matters in practice:** a common question is how to bring a vision model into an LLM system. The answer is this encoder → projector → LLM pattern, plus when a plain CNN or detector is still the better tool (small data, CPU-only latency).

### C4. Extending RoPE to longer contexts

A model trained at 4k tokens has never seen rotation angles beyond position 4,096, so naive use at 16k fails. Three fixes:

- **Position Interpolation (PI):** linearly **down-scale** position indices so the longer input fits inside the trained range (position 8,000 is treated as 4,000), then fine-tune briefly. Chen et al. (2023) extended LLaMA to 32,768 tokens with under 1,000 fine-tuning steps. **Downside:** compressing every frequency equally blurs the fine-grained, high-frequency position signal.
- **NTK-aware scaling:** interpolate **low frequencies more and high frequencies less**, which in practice means raising the RoPE base. Proposed by bloc97 in 2023 (credited in the YaRN paper). The right base is found empirically; Code Llama raised the base to 1M.
- **YaRN:** a refined per-frequency scheme that, per its authors, needs 10× fewer tokens and 2.5× fewer training steps than earlier methods. It extended Llama 2 7B and 13B to 128k-token contexts.
- **Related:** LLaMA-3 simply trains with a large base (500,000) from the start (B4).

### C5. Architecture rules of thumb

| Choice | Typical value | Source or status |
| --- | --- | --- |
| d\_ff / d | 4 (ReLU/GELU FFN); about 8/3 (SwiGLU) | Vaswani et al.; Shazeer 2020; LLaMA uses 2/3 × 4d |
| heads × head size | = d | Standard design (A5); head size 64–128 is common practice |
| Depth vs width | Loss depends only **weakly** on shape at fixed parameters | Kaplan et al. (2020): aspect ratio can vary 40× with little effect; loss varies a few percent over a wide range of shapes |
| Vocabulary | 32k → 128k–256k, trending up | A1, per model |
| Dropout in pretraining | About 0 | B7 |

**One-line summary:** *"At a fixed parameter budget, shape matters much less than size. Kaplan found loss changes only a few percent across a wide range of depth-to-width ratios, so people pick shapes mainly for hardware efficiency."*

### C6. Keeping logits stable: z-loss, soft-capping, QK-norm

Softmaxes can blow up in long training runs when logits drift very large. Three guards:

- **z-loss (PaLM):** an auxiliary loss, 10⁻⁴ · (log Z)², where Z is the softmax normalizer of the output layer, encouraging log Z to stay near 0. PaLM reports it increases training stability. Example (tested): output logits (12, 10, 8) give log Z = 12.14 and a z-loss of 0.0147.
- **Logit soft-capping (Gemma 2):** logits ← cap · tanh(logits / cap), which smoothly squeezes logits into (−cap, +cap). Gemma 2 uses a cap of 50 for attention logits and 30 for final logits. Tested with cap 30: 5 → 4.95, 30 → 22.85, 100 → 29.92.
- **QK-norm:** normalize queries and keys before the dot product so attention logits cannot grow without bound (B2; Gemma 3 and OLMo 2).
- Block 2 picks these up as part of training stability.

### C7. Parallel vs serial blocks

```
Serial (standard):  x → x + Attn(LN(x)) → then  + FFN(LN(·))
Parallel (GPT-J, PaLM):  y = x + FFN(LN(x)) + Attn(LN(x))
```

In the parallel form the attention and FFN read the **same** normalized input, so their matrix multiplications can be fused. PaLM (citing Wang & Komatsuzaki's 2021 GPT-J release) reports about **15% faster training at large scale**, a small quality drop at 8B and none at 62B. Most current models stay serial.

### C8. Small but sharp details

- **Prefix LM and UL2:** a fourth mask pattern in which a decoder uses **fully visible** attention over a prefix (the input) and causal attention over the rest (the output). T5 compares it with fully-visible and causal masks. UL2 pretrains with a "mixture of denoisers" that combines several objectives, and argues that architecture and pretraining objective should be chosen separately.
- **Left padding for batched generation:** decoder-only models are not trained to continue from pad tokens, so when generating for a batch of different-length prompts, pad on the **left** so every prompt ends at the last position. Hugging Face's docs show right padding producing corrupted output. (For training, right padding with the loss masked is fine.)
- **Exposure bias:** teacher forcing (A7, A10) trains on ground-truth prefixes, but generation conditions on the model's own outputs, so errors can accumulate. Ranzato et al. (2016) described this train-test discrepancy as making generation brittle. Scheduled sampling, sequence-level training and RL fine-tuning (Block 3) are responses.

## Using each family in practice

Pick the family by what each output vector has seen and what you need out: **a vector per text** (encoder), **generated text** (decoder), or **text conditioned on a different input** (encoder-decoder).

### Encoder-only in practice

**1. Classification and tagging (fine-tuning).** Add a linear head on the `[CLS]` or mean-pooled vector for sequence labels, or on each token vector for NER. Fine-tune all weights with cross-entropy. This is cheap, fast at inference (one forward pass, no generation), and still strong for fixed-label tasks with a few thousand labelled examples.

**2. Sentence embeddings with bi-encoders (the basis of semantic search and RAG retrieval).**

- **The problem with raw BERT:** its `[CLS]` vector was never trained to make similar sentences close. The SBERT paper (Reimers & Gurevych, 2019) showed that raw BERT `[CLS]` embeddings did worse on semantic similarity than averaged GloVe vectors. Average Spearman correlation over seven STS tasks was 29.19 for the \[CLS\] vector, 54.81 for averaged BERT token vectors, and 61.32 for averaged GloVe. Raw embedding spaces are also anisotropic, with all vectors crowded into a narrow cone, so cosine similarities are all high.
- **The fix, Sentence-BERT style:**
  1. Run the same encoder (a siamese setup, with shared weights) on each text of a pair.
  2. **Pool** the token vectors (B, T, d) into one vector (B, d). Mean pooling over non-pad tokens is the common default; `[CLS]` pooling is used by some models (BGE, for example).
  3. Train with a **contrastive loss** so that matching pairs (query and relevant passage, or paraphrases) get high cosine similarity and non-matching ones get low similarity.
- **The standard loss is InfoNCE with in-batch negatives.** For a batch of (q\_i, p\_i) pairs, every other passage in the batch serves as a negative:

```
L_i = −log(  exp(cos(q_i, p_i) / τ)  /  Σ_j exp(cos(q_i, p_j) / τ)  )      j runs over the B passages in the batch
```

- Here τ is a temperature, often about 0.05. Larger batches give more negatives and usually better embeddings. **Hard negatives**, passages that look relevant but are not (often mined with BM25), add a large boost.
- **How it is used at inference:**
  1. **Offline:** encode every document chunk once and store the L2-normalized vectors in a vector index (FAISS, HNSW, or a vector database).
  2. **Online:** encode the query, then run approximate nearest-neighbour search by cosine or dot product to get the top-k chunks in milliseconds.
- **Practical details:** the model's max length (512 tokens for BGE; all-MiniLM-L6-v2 truncates at 256 word pieces by default) is why documents are **chunked**. Some models need prefixes, such as `query:` and `passage:` for E5, or instruction prefixes. Typical models: all-MiniLM-L6-v2 (384-d, 22.7M parameters, very fast), BGE, E5 and GTE (768–1,024-d).

**3. Cross-encoders (rerankers).** Feed the query and the document **together**: `[CLS] query [SEP] document [SEP]` → a scalar relevance score from the `[CLS]` vector.

- **Why they are more accurate:** every query token attends to every document token in every layer (full interaction). A bi-encoder compresses each text into one vector *before* they ever meet.
- **Why they cannot replace bi-encoders:** nothing can be precomputed. Scoring 1 million documents means 1 million forward passes per query.
- **Standard pattern:** a bi-encoder (plus BM25) retrieves the top 50–100 candidates, and a cross-encoder reranks them down to the top 5–10. This is Block 6 material, and the architecture explains it.
- **The middle ground:** ColBERT-style **late interaction** keeps one vector per token for both query and document and scores with a sum of max-similarities. Accuracy approaches cross-encoders while documents can still be precomputed, at the cost of a larger index.

![bi-encoder vs cross-encoder · retrieve then rerank](images/22-bi-vs-cross-encoder.png)

### Decoder-only in practice

- **Generation and everything as prompting:** chat, summarization, extraction into JSON, code, reasoning, tool calls. Zero-shot or few-shot, or fine-tuned with SFT (Block 3) and LoRA (Block 4).
- **Classification without generation:** read the logits of label tokens at the last position, or attach a scalar head on the **last token's** hidden state. Reward models in RLHF are exactly this: an LLM with a scalar head on the final token.
- **LLM-based embeddings:** because of the causal mask, only the **last token** (usually `<eos>`) has seen the whole text, so **last-token pooling** is standard. Mean pooling would average in early tokens that saw little context. Some methods (LLM2Vec, NV-Embed) switch the mask to bidirectional and fine-tune contrastively. Examples: E5-Mistral-7B, NV-Embed, Qwen3-Embedding. **Trade-off:** these top retrieval benchmarks, but a 7B embedder has about 300× the parameters of the 22.7M MiniLM, so roughly 300× the compute per token, and it gives 4,096-d vectors, which is expensive to index. For most RAG systems a small encoder plus a reranker is the better cost and latency point.

### Encoder-decoder in practice

- **Seq2seq tasks where input and output are clearly separate:** translation, summarization (BART, T5, Flan-T5), and speech recognition (**Whisper**: an audio encoder over 80-channel log-Mel spectrograms and a text decoder that cross-attends to it).
- **Efficiency argument:** a long input is encoded once, bidirectionally. The decoder only has to be as deep as the output needs. For long-input, short-output tasks this can beat a decoder-only model of similar size.
- **The encoder half used alone:** the T5 encoder serves as a sentence embedder (Sentence-T5, GTR) and as the text encoder conditioning image-generation models (Imagen uses a frozen T5-XXL encoder; Stable Diffusion 3 uses T5-XXL alongside two CLIP text encoders).

### Decision table

| You need | Use | Why |
| --- | --- | --- |
| Fixed-label classification at high QPS and low latency | Fine-tuned encoder (DeBERTa, MiniLM) | One pass, bidirectional context, small |
| Semantic search or RAG first-stage retrieval | Bi-encoder (encoder + pooling + contrastive) | Documents precomputed, ANN search |
| Precise relevance ranking of \~100 candidates | Cross-encoder reranker | Full query-document attention |
| Open-ended generation, reasoning, tools, chat | Decoder-only LLM | Next-token objective, in-context learning |
| Translation, summarization, speech-to-text with a strong source signal | Encoder-decoder | Bidirectional source + cross-attention |
| Highest embedding quality, cost secondary | LLM-based embedder (last-token pooling) | Larger model, more knowledge |

## Code: write these from memory once

The NumPy reference was run and checked: rows sum to 1, future weights are exactly 0, raw dot-product variance is about 64 and drops to 1.0 after scaling by √64, attention without positions is permutation-equivariant, and RoPE scores depend only on the offset. The PyTorch block follows standard LLaMA-style code. It was not run here because PyTorch is not installed in this workspace, so run it once on your laptop or in Colab.

### 1. NumPy: attention, masks, sinusoidal PE, LayerNorm, RMSNorm (tested)

```python
import numpy as np

def softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)          # numerical stability
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)

def attention(Q, K, V, mask=None):
    """Q: (..., T, d_k), K: (..., S, d_k), V: (..., S, d_v); mask: True = blocked."""
    d_k = Q.shape[-1]
    scores = Q @ K.swapaxes(-1, -2) / np.sqrt(d_k)  # (..., T, S)
    if mask is not None:
        scores = np.where(mask, -1e9, scores)        # block BEFORE softmax
    w = softmax(scores, axis=-1)                     # each row sums to 1
    return w @ V, w                                  # (..., T, d_v)

def causal_mask(T):
    return np.triu(np.ones((T, T), dtype=bool), k=1)  # True above the diagonal

def sinusoidal_pe(T, d):
    pos = np.arange(T)[:, None]                       # (T, 1)
    i = np.arange(0, d, 2)[None, :]                   # (1, d/2)
    angle = pos / (10000 ** (i / d))                  # (T, d/2)
    pe = np.zeros((T, d))
    pe[:, 0::2], pe[:, 1::2] = np.sin(angle), np.cos(angle)
    return pe

def layer_norm(x, gamma, beta, eps=1e-5):
    mu = x.mean(-1, keepdims=True)                    # over FEATURES, per token
    var = x.var(-1, keepdims=True)
    return gamma * (x - mu) / np.sqrt(var + eps) + beta

def rms_norm(x, gamma, eps=1e-6):
    return gamma * x / np.sqrt((x ** 2).mean(-1, keepdims=True) + eps)

# Multi-head usage: B=2, T=8, d=512, h=8
B, T, d, h = 2, 8, 512, 8
d_k = d // h
rng = np.random.default_rng(0)
x = rng.normal(size=(B, T, d))
Wq, Wk, Wv, Wo = (rng.normal(size=(d, d)) / np.sqrt(d) for _ in range(4))

def split(t):                                         # (B, T, d) -> (B, h, T, d_k)
    return t.reshape(B, T, h, d_k).transpose(0, 2, 1, 3)

Q, K, V = split(x @ Wq), split(x @ Wk), split(x @ Wv)
out, w = attention(Q, K, V, mask=causal_mask(T))     # w: (2, 8, 8, 8)
out = out.transpose(0, 2, 1, 3).reshape(B, T, d) @ Wo  # (2, 8, 512)
```

### 2. PyTorch: a modern pre-norm decoder (RMSNorm + RoPE + GQA + SwiGLU)

```python
import math, torch, torch.nn as nn, torch.nn.functional as F

class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.eps, self.weight = eps, nn.Parameter(torch.ones(d))   # gain only, no bias
    def forward(self, x):
        return self.weight * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

def rope_cache(T, d_k, base=10000.0, device=None):
    theta = base ** (-torch.arange(0, d_k, 2, device=device).float() / d_k)  # (d_k/2,)
    ang = torch.arange(T, device=device).float()[:, None] * theta[None, :]     # (T, d_k/2)
    return ang.cos(), ang.sin()

def apply_rope(x, cos, sin):                  # x: (B, h, T, d_k); rotate (even, odd) pairs
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
    return out.flatten(-2)                    # interleave back to (B, h, T, d_k)

class Attention(nn.Module):
    def __init__(self, d, n_heads, n_kv_heads=None):
        super().__init__()
        self.h, self.kv = n_heads, n_kv_heads or n_heads
        self.d_k = d // n_heads
        self.wq = nn.Linear(d, self.h * self.d_k, bias=False)
        self.wk = nn.Linear(d, self.kv * self.d_k, bias=False)   # fewer K/V heads = GQA
        self.wv = nn.Linear(d, self.kv * self.d_k, bias=False)
        self.wo = nn.Linear(self.h * self.d_k, d, bias=False)

    def forward(self, x, cos, sin, pad_mask=None):          # pad_mask: (B, T), True = pad
        B, T, _ = x.shape
        q = self.wq(x).view(B, T, self.h, self.d_k).transpose(1, 2)    # (B, h, T, d_k)
        k = self.wk(x).view(B, T, self.kv, self.d_k).transpose(1, 2)   # (B, kv, T, d_k)
        v = self.wv(x).view(B, T, self.kv, self.d_k).transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)       # RoPE on Q, K only
        if self.kv != self.h:                                 # share each K/V head across its group
            rep = self.h // self.kv
            k, v = k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.d_k)        # (B, h, T, T)
        causal = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=1)
        scores = scores.masked_fill(causal, float("-inf"))
        if pad_mask is not None:                              # right-padding assumed
            scores = scores.masked_fill(pad_mask[:, None, None, :], float("-inf"))
        w = scores.softmax(dim=-1)
        out = (w @ v).transpose(1, 2).reshape(B, T, self.h * self.d_k)
        return self.wo(out)
        # Production equivalent: F.scaled_dot_product_attention(q, k, v, is_causal=True)

class SwiGLU(nn.Module):
    def __init__(self, d, d_ff):
        super().__init__()
        self.w1 = nn.Linear(d, d_ff, bias=False)   # gate branch
        self.w3 = nn.Linear(d, d_ff, bias=False)   # value branch
        self.w2 = nn.Linear(d_ff, d, bias=False)   # down projection
    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))

class DecoderBlock(nn.Module):
    def __init__(self, d, n_heads, n_kv_heads, d_ff):
        super().__init__()
        self.norm1, self.norm2 = RMSNorm(d), RMSNorm(d)
        self.attn, self.ffn = Attention(d, n_heads, n_kv_heads), SwiGLU(d, d_ff)
    def forward(self, x, cos, sin, pad_mask=None):
        x = x + self.attn(self.norm1(x), cos, sin, pad_mask)   # PRE-norm: norm inside the branch
        x = x + self.ffn(self.norm2(x))
        return x

class TinyLM(nn.Module):
    def __init__(self, V=32000, d=512, n_layers=6, n_heads=8, n_kv_heads=2, d_ff=1376):
        super().__init__()                         # d_ff ~ (8/3)*512, rounded up
        self.d_k = d // n_heads
        self.emb = nn.Embedding(V, d)
        self.blocks = nn.ModuleList(DecoderBlock(d, n_heads, n_kv_heads, d_ff) for _ in range(n_layers))
        self.norm = RMSNorm(d)                     # final norm, needed with pre-norm
        self.lm_head = nn.Linear(d, V, bias=False)
        self.lm_head.weight = self.emb.weight      # weight tying (optional)

    def forward(self, ids, targets=None):
        B, T = ids.shape
        cos, sin = rope_cache(T, self.d_k, device=ids.device)
        x = self.emb(ids)                          # (B, T, d); no positions added here
        for blk in self.blocks:
            x = blk(x, cos, sin)
        logits = self.lm_head(self.norm(x))        # (B, T, V)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss

model = TinyLM()
ids = torch.randint(0, 32000, (2, 9))
logits, loss = model(ids[:, :-1], targets=ids[:, 1:])   # shifted targets: predict t+1
print(logits.shape, loss.item())   # torch.Size([2, 8, 32000]), loss near ln(32000) = 10.4
```

### 3. Mean pooling for sentence embeddings (encoder output → one vector)

```python
def mean_pool(H, attn_mask):                # H: (B, T, d), attn_mask: (B, T), 1 = real token
    m = attn_mask.unsqueeze(-1).float()
    emb = (H * m).sum(1) / m.sum(1).clamp(min=1e-9)   # ignore padding
    return F.normalize(emb, dim=-1)        # unit length, so dot product = cosine
```

**Practice drills:** (1) Change `TinyLM` to post-norm and to MHA, and count the parameters with `sum(p.numel() for p in model.parameters())`. (2) Check that the output at position 3 does not change when you edit the token at position 5, which proves the causal mask works. (3) Remove the √d\_k and print the softmax entropy of attention rows.

## Explain it aloud

These are the Block 1 questions most worth being able to answer out loud. Practise the three spoken answers aloud with a timer; each should take about 60 seconds.

### Spoken answer 1: "Walk me through a forward pass of a decoder-only LLM."

"Take the prompt 'I'm learning and I'm'. A tokenizer turns it into IDs, about six tokens, and each ID looks up a d-dimensional embedding, so I have a T × d matrix. That goes through N identical blocks. In each block, an RMSNorm feeds causal self-attention: every token makes a query, key and value, RoPE rotates the queries and keys by position, and each token takes a softmax-weighted average of the values of itself and earlier tokens. Then a residual add, another norm, a SwiGLU feed-forward applied per token, and another residual add. The shape stays T × d throughout. After the last block, a final norm and the LM head project each row to vocabulary logits, and row t is the prediction for token t + 1. For generation I only read the last row, sample a token, append it, and repeat, caching keys and values so each new step only processes one token."

### Spoken answer 2: "Why divide by √d\_k?"

"If query and key components are roughly independent with unit variance, their dot product is a sum of d\_k terms, so its variance is d\_k and its standard deviation is √d\_k. With d\_k = 64, raw scores would have a spread of about 8. Softmax over numbers that large is nearly one-hot, and its gradient, which scales with p(1 − p), goes to almost zero, so training stalls. Dividing by √d\_k brings the variance back to 1. It's the same variance-preservation idea as Xavier or He initialization."

### Spoken answer 3: "Pre-norm or post-norm, and why?"

"The original Transformer used post-norm, LayerNorm(x + F(x)), which puts a normalization on the residual path in every layer. Xiong et al. showed that this makes gradients near the output large at initialization, so post-norm needs careful learning-rate warmup and becomes fragile as depth grows. Pre-norm, x + F(LayerNorm(x)), leaves a clean identity path from output to input, so gradients stay well-behaved and deep models train stably. That's why GPT-2 onward and LLaMA-style models use pre-norm, with one extra norm before the LM head. The cost is that late layers contribute relatively less, so people keep exploring hybrids like DeepNorm, sandwich norms and QK-norm."

### Other frequent questions, with the key point to hit

| Question | Key point |
| --- | --- |
| Why do we need positional information? | Attention is permutation-equivariant; without positions it is a bag of tokens |
| What does RoPE do? | Rotates q and k by position, so the q·k score depends only on relative offset; no parameters; context can be extended |
| Why multiple heads? | Several sharp attention patterns at once in d/h subspaces, at the same cost and 4d² parameters as one head |
| Parameters per block? | About 12d²: 4d² attention + 8d² FFN. Independent of sequence length |
| Attention complexity? | O(T²·d) time and O(T²) memory for scores; FlashAttention avoids storing the matrix but is still exact and quadratic in compute |
| BERT vs GPT for a task? | Encoder for understanding (classification, embeddings, reranking); decoder for generation and prompting |
| LayerNorm vs BatchNorm? | LayerNorm normalizes each token over its features; it does not depend on the batch, so it behaves the same in training and inference |
| MHA vs GQA vs MQA? | Number of K/V heads (h, a few, 1); a smaller KV cache in exchange for a little quality |

### Common mistakes

- Saying softmax is taken over the **queries**. It is over the **keys**, one row per query.
- Saying LayerNorm normalizes across the batch.
- Saying the parameter count depends on sequence length.
- Forgetting the final norm in pre-norm models.
- Calling FlashAttention an approximation. It computes exact attention.
- Treating GQA and MQA as the same thing.
- Saying RoPE is added to the embeddings. It is applied to Q and K inside every attention layer.

## Must-get-right cheat sheet

If you can say each line below in one breath, Block 1 is done.

| Topic | Answer in one breath |
| --- | --- |
| Attention formula | softmax(QKᵀ/√d\_k + M) V; softmax over keys; rows sum to 1 |
| Why √d\_k | q·k of unit-variance vectors has variance d\_k; large logits saturate softmax and kill gradients; dividing restores variance 1 |
| Causal mask | −∞ above the diagonal before softmax; position i sees j ≤ i; enables parallel teacher-forced training that matches generation |
| Padding mask | −∞ on pad *key* columns; pads are also ignored in the loss |
| Why positions | Attention is permutation-equivariant; without positions it sees a bag of tokens |
| Sinusoidal | sin/cos at geometric frequencies; no parameters; PE(pos+k) is a linear map of PE(pos); added to embeddings |
| RoPE | Rotate q, k pairs by m·θ\_i in every layer; score depends only on m − n; no parameters; context extendable |
| Shapes | Block maps (B, T, d) → (B, T, d); heads (B, h, T, d\_k); scores (B, h, T, T); cross-attention (B, h, T, S); logits (B, T, V) |
| MHA | h heads of d\_k = d/h; split → attend → concat → W\_O; 4d² parameters regardless of h |
| FFN | Per-token MLP d → 4d → d; 8d² parameters; about 2/3 of the block; stores knowledge |
| Residual | x + F(x); identity gradient path; the residual stream |
| LayerNorm | Per token, over d features, not over the batch; learnable γ, β (2d parameters); same in training and inference |
| RMSNorm | Divide by RMS, gain γ only; no centering, no β; cheaper, same quality |
| Post vs pre-norm | Post: LN(x + F(x)), which breaks the identity path, gives large early gradients and needs warmup. Pre: x + F(LN(x)), a clean identity path, stable when deep; needs a final norm |
| Parameters per block | ≈ 12d² (4d² attention + 8d² FFN); +4d² for cross-attention; model ≈ 12Nd² + Vd |
| Compute | ≈ 2P FLOPs per token forward, 6P for training; attention adds O(T²d) |
| Encoder | Bidirectional; outputs a contextual vector per token; MLM; classification, NER, embeddings, reranking |
| Decoder | Causal; outputs next-token logits per position; only the last token has seen everything; generation |
| Encoder-decoder | Encoder once → memory; decoder masked self-attention + cross-attention (Q from decoder, K/V from encoder) + FFN; translation, ASR |
| Modern recipe | Decoder-only + pre-norm RMSNorm + RoPE + SwiGLU + GQA + no biases (+ MoE) |
| Bi- vs cross-encoder | Bi: encode separately, precompute, fast ANN, less accurate. Cross: encode together, full interaction, accurate, no precompute, so use it to rerank |
| Attention sinks | Softmax must spend all its weight, so unused attention parks on the first tokens; keep them in the KV cache (StreamingLLM) or add a learned sink logit (gpt-oss) |

## Self-check quiz (30-minute end-of-block check)

Do part 1 on blank paper first. Then answer each question aloud before reading its answer. Tick the box only if you got it fully right, and revisit the unticked ones later.

**Part 1: from memory (10 minutes)**

- [ ] Draw a pre-norm decoder block and a post-norm encoder block, labelling every shape for B = 2, T = 8, d = 512, h = 8.
- [ ] Draw the encoder-decoder and mark where cross-attention gets its Q, K and V.
- [ ] Write the attention formula, the sinusoidal PE formula, LayerNorm and RMSNorm.

**Part 2: questions (20 minutes)**

- [ ] **Q1. Why divide by √d\_k and not d\_k?**

  The dot product's *standard deviation* grows as √d\_k, since its variance is d\_k. Dividing by √d\_k restores unit variance. Dividing by d\_k would shrink the logits toward 0, making attention nearly uniform.
- [ ] **Q2. What happens if you remove positional encoding from an encoder?**

  It becomes a bag-of-words model. Outputs are permuted along with the inputs, so word order is invisible. (A decoder keeps some implicit order from the causal mask.)
- [ ] **Q3. Does LayerNorm normalize over the batch? What are its parameters?**

  No. It normalizes over the d features of each token independently. It has a learnable gain γ and bias β, each of size d, initialized to 1 and 0.
- [ ] **Q4. Why is pre-norm more stable than post-norm?**

  Pre-norm leaves an un-normalized identity path from output to input (x\_L = x\_0 + ΣF), so gradients stay well-scaled at any depth. Post-norm puts a LayerNorm on the residual path every layer, which gives large gradients near the output at initialization, so it needs warmup and diverges more often when deep.
- [ ] **Q5. Derive the parameter count of one block. How many in GPT-2 small?**

  4d² (Q, K, V, O) + 8d² (FFN, 4d hidden) ≈ 12d². GPT-2 small: 12 × 12 × 768² ≈ 85M + 38.6M tied embeddings + 0.8M positions ≈ 124M.
- [ ] **Q6. What is the shape of the cross-attention score matrix, and what is the output length?**

  (B, h, T\_target, S\_source). The output has length T\_target, one row per decoder query.
- [ ] **Q7. Where does each decoder layer get its K and V for cross-attention?**

  From the final encoder layer's output M, projected by that decoder layer's own W\_K and W\_V. The same M feeds every decoder layer.
- [ ] **Q8. Why add −∞ before softmax instead of zeroing weights after?**

  Adding −∞ before softmax renormalizes over the allowed positions, so rows still sum to 1. Zeroing after breaks the distribution. Use the dtype minimum to avoid NaN when a whole row is masked.
- [ ] **Q9. Why is a decoder trainable in parallel even though it generates sequentially?**

  Teacher forcing plus the causal mask. The full ground-truth sequence is input, and each position's prediction can see only earlier tokens. That gives T losses from one forward pass.
- [ ] **Q10. What does RoPE do that sinusoidal addition does not?**

  It rotates q and k inside every attention layer so the score depends only on relative offset (m − n). It adds nothing to the residual stream and can be rescaled to extend context.
- [ ] **Q11. Why did modern LLMs adopt SwiGLU, and how is d\_ff chosen?**

  Gated FFNs give better perplexity at equal parameters. With three matrices, d\_ff ≈ (8/3)d keeps the 8d² budget.
- [ ] **Q12. What does GQA trade off?**

  Fewer K/V heads shared by groups of query heads give a smaller KV cache and faster decoding, at a small quality cost compared with full MHA. MQA (1 K/V head) is the extreme.
- [ ] **Q13. Why is raw BERT \[CLS\] a poor sentence embedding, and what fixes it?**

  It was never trained for similarity, and the embedding space is anisotropic. The fix is to fine-tune contrastively (InfoNCE with in-batch and hard negatives) using mean pooling and cosine similarity, as Sentence-BERT does.
- [ ] **Q14. Bi-encoder vs cross-encoder: when do you use each?**

  Use a bi-encoder for first-stage retrieval: documents are embedded offline, and ANN search over millions takes milliseconds. Use a cross-encoder to rerank the top \~100: it is more accurate through full joint attention but needs one forward pass per pair.
- [ ] **Q15. How do you get a sentence embedding from a decoder-only LLM, and why that way?**

  Last-token (EOS) pooling, because under the causal mask only the last position has attended to the whole text. Alternatively, enable bidirectional attention and fine-tune (LLM2Vec).
- [ ] **Q16. Why did the field move from encoder-decoder to decoder-only?**

  Next-token prediction uses every token of unlabeled text. Prompting and in-context learning make one model general. The design is simpler (one stack, one cache) and scales predictably. The cost is losing bidirectional context, so encoders still dominate embeddings and reranking.
- [ ] **Q17. Why is BatchNorm a bad fit for Transformers?**

  Its batch statistics are noisy for small batches, break with variable-length padded sequences, and differ between training and inference. LayerNorm depends only on the token itself.
- [ ] **Q18. Where is the quadratic cost, and does it affect parameter count?**

  The T×T score matrix per head per layer gives O(T²d) compute and O(T²) memory if materialized. Parameter count does not depend on T at all.
- [ ] **Q19. What does MoE change and why?**

  It replaces the dense FFN with E experts and a top-k router. Total parameters grow with E while compute per token grows only with k (DeepSeek-V3: 671B total, \~37B active). The costs are memory for all experts, load balancing and communication.
- [ ] **Q20. In a pre-norm model, why is there a norm right before the LM head?**

  The residual stream is never normalized inside pre-norm blocks and its scale grows with depth. The final norm puts it on a consistent scale before projecting to logits.

**Part 3: the worked example (A10)**

- [ ] **Q21. In "I'm learning and I'm", the two 'm tokens start identical. Why, and what makes them differ?**

  They have the same token ID, so they get the same row of the embedding table. From the first attention layer on, RoPE rotates their queries and keys by different positions (1 and 5), and each attends over a different prefix, so their hidden states diverge.
- [ ] **Q22. Which row of the logits is used at inference, and why do the other rows still matter?**

  Only the last row (the next token after the full prompt). The other rows give training losses (one per position) and, during generation, their keys and values are cached for reuse.
- [ ] **Q23. A 7-token training sequence gives how many next-token predictions in one forward pass?**

  Six. Inputs are tokens 0–5 and targets are tokens 1–6.
- [ ] **Q24. When token 7 is appended, why can't the hidden states of positions 0–5 change?**

  Under the causal mask no earlier position ever attends to a later one. Their keys and values are therefore fixed, which is exactly what makes the KV cache valid.

* [ ] **Q25. What is an attention sink, why does it form, and why does it break a plain sliding-window KV cache?**

  It's a token (usually the first) that receives a large share of attention despite carrying little meaning. Softmax forces each head's weights to sum to 1, so unused attention has to land somewhere, and the first token is visible to every later token. Evicting it from the cache removes the place that attention was parked, and quality collapses. The fixes are to keep the first few tokens (StreamingLLM) or to add a learned sink term to the softmax (gpt-oss).

**Part 4: beyond the core (Part C)**

- [ ] **Q26. Name four ways to avoid O(T²) attention and what each gives up.**

  Windowed/sparse attention (far tokens interact only indirectly, via stacked layers or global tokens); linear attention (an approximation to softmax, usually lower quality); SSMs like Mamba (a fixed-size state must compress the past); hybrids (a mix of these). FlashAttention is not one of these: it is exact and still quadratic in compute.
- [ ] **Q27. In an MoE layer, what are capacity factor, dropped tokens and the load-balancing loss?**

  Capacity = (tokens ÷ experts) × capacity factor is the most tokens an expert will process. Overflow tokens skip the expert and pass through the residual. The auxiliary loss α·N·Σ fᵢPᵢ is smallest when routing is uniform, which stops the router collapsing onto a few experts. DeepSeek-V3 replaces it with a per-expert routing bias.
- [ ] **Q28. How does a vision-language model like LLaVA feed an image to an LLM?**

  A frozen CLIP ViT encodes image patches; a trainable projection maps those features into the LLM's word-embedding space as "visual tokens" placed before the text tokens. Stage 1 trains only the projection; stage 2 trains the projection and the LLM.
- [ ] **Q29. Position Interpolation vs NTK-aware scaling vs YaRN?**

  PI linearly compresses all position indices into the trained range, which blurs high-frequency detail. NTK-aware scaling interpolates low frequencies more and high frequencies less, effectively by raising the RoPE base. YaRN is a refined per-frequency scheme that needs far less fine-tuning data; it reached 128k context on Llama 2.
- [ ] **Q30. Why pad on the left when batch-generating with a decoder?**

  Decoders aren't trained to continue from pad tokens. Left padding makes every prompt end at the last position, where the next token is predicted.

## Sources

I opened and checked every source below against the specific claim it supports. Model numbers come from the original paper where it states them; otherwise from the model's published config or reference code, which is noted. Code in this doc was run where marked tested; the PyTorch block and the tiktoken snippet are untested.

**What the check changed in these notes:** BERT's vocabulary (about 30,000 per the paper; 30,522 in the released file); GPT-2 small (117M in the paper vs about 124M in the checkpoint); LLaMA-2 used GQA only at 34B and 70B; Gemma's √d embedding scaling comes from its reference code, not its paper; multilingual vocabularies are now cited per model (Qwen2 about 151k, Gemma 256k); the NoPE, induction-head and post-norm-quality statements were reworded to match what the papers actually claim; the unigram row no longer names T5 or ALBERT. Later audit: the massive-activation magnitude now uses the paper's measured figure (about 10,000× the median) instead of the abstract's 100,000× example.

### Architecture and the 2017 model

- Vaswani et al., "Attention Is All You Need" (2017), [arXiv:1706.03762](https://arxiv.org/abs/1706.03762). Base and big configs, \~37k shared vocabulary, √d\_model embedding scaling, weight sharing, label smoothing 0.1, learned PE "nearly identical".
- Ba, Kiros & Hinton, "Layer Normalization" (2016), [1607.06450](https://arxiv.org/abs/1607.06450). Statistics per training case; same computation at train and test time.
- Xiong et al., "On Layer Normalization in the Transformer Architecture" (2020), [2002.04745](https://arxiv.org/abs/2002.04745). Large gradients near the output under post-LN; pre-LN well-behaved at initialization.
- Liu et al., "Understanding the Difficulty of Training Transformers" (2020), [2004.08249](https://arxiv.org/abs/2004.08249). Weak residual-branch dependence can limit final quality.
- Wang et al., "DeepNet" (2022), [2203.00555](https://arxiv.org/abs/2203.00555). DeepNorm; 1,000-layer Transformers.
- Ding et al., "CogView" (2021), [2105.13290](https://arxiv.org/abs/2105.13290). Sandwich-LN.
- Geva et al., "Transformer Feed-Forward Layers Are Key-Value Memories" (2021), [2012.14913](https://arxiv.org/abs/2012.14913).
- Olsson et al., "In-context Learning and Induction Heads" (2022), [2209.11895](https://arxiv.org/abs/2209.11895).

### Tokenization

- Sennrich, Haddow & Birch, "Neural Machine Translation of Rare Words with Subword Units" (2016), [1508.07909](https://arxiv.org/abs/1508.07909). BPE.
- Kudo, "Subword Regularization" (2018), [1804.10959](https://arxiv.org/abs/1804.10959). Unigram LM segmentation.
- Kudo & Richardson, "SentencePiece" (2018), [1808.06226](https://arxiv.org/abs/1808.06226), and the [SentencePiece README](https://github.com/google/sentencepiece) (BPE and unigram).
- Radford et al., "Language Models are Unsupervised Multitask Learners" (GPT-2, 2019), [OpenAI PDF](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf). 50,257 vocabulary, 1,024 context, 117M smallest model, LayerNorm moved to sub-block inputs; plus the [GPT-2 config](https://huggingface.co/openai-community/gpt2/blob/main/config.json) and [nanoGPT](https://github.com/karpathy/nanoGPT) (124M).

### Positions

- Su et al., "RoFormer: Enhanced Transformer with Rotary Position Embedding" (2021), [2104.09864](https://arxiv.org/abs/2104.09864).
- Press et al., "Train Short, Test Long" (ALiBi, 2021), [2108.12409](https://arxiv.org/abs/2108.12409).
- Kazemnejad et al., "The Impact of Positional Encoding on Length Generalization in Transformers" (2023), [2305.19466](https://arxiv.org/abs/2305.19466). NoPE.

### Modern blocks and model facts

- Zhang & Sennrich, "Root Mean Square Layer Normalization" (2019), [1910.07467](https://arxiv.org/abs/1910.07467). 7%–64% running-time reduction.
- Shazeer, "GLU Variants Improve Transformer" (2020), [2002.05202](https://arxiv.org/abs/2002.05202). GEGLU and SwiGLU best perplexity; d\_ff reduced by 2/3.
- Shazeer, "Fast Transformer Decoding: One Write-Head is All You Need" (2019), [1911.02150](https://arxiv.org/abs/1911.02150). MQA.
- Ainslie et al., "GQA" (2023), [2305.13245](https://arxiv.org/abs/2305.13245).
- Dao et al., "FlashAttention" (2022), [2205.14135](https://arxiv.org/abs/2205.14135). Exact, IO-aware attention.
- Chowdhery et al., "PaLM" (2022), [2204.02311](https://arxiv.org/abs/2204.02311). No biases for stability; SwiGLU; RoPE; multi-query attention.
- Touvron et al., "LLaMA" (2023), [2302.13971](https://arxiv.org/abs/2302.13971). Pre-norm RMSNorm, SwiGLU, RoPE, digit splitting.
- Touvron et al., "Llama 2" (2023), [2307.09288](https://arxiv.org/abs/2307.09288). GQA only at 34B and 70B; 32k vocabulary; plus published configs for [7B](https://huggingface.co/NousResearch/Llama-2-7b-hf/blob/main/config.json) (d\_ff 11,008) and 70B (64 heads, 8 KV heads; from a [config copy of meta-llama/Llama-2-70b-hf](https://huggingface.co/garage-bAInd/Platypus2-70B/raw/cdd899e53be6c448a8625770739c0408b08714d5/config.json), since Meta's repo is gated).
- Llama Team, "The Llama 3 Herd of Models" (2024), [2407.21783](https://arxiv.org/abs/2407.21783). 128,000 vocabulary, RoPE base 500,000, GQA with 8 KV heads, 80 layers at 70B.
- Jiang et al., "Mistral 7B" (2023), [2310.06825](https://arxiv.org/abs/2310.06825). Window 4,096; 8 KV heads.
- Jiang et al., "Mixtral of Experts" (2024), [2401.04088](https://arxiv.org/abs/2401.04088). 8 experts, top-2, 47B total, 13B active.
- DeepSeek-AI, "DeepSeek-V3 Technical Report" (2024), [2412.19437](https://arxiv.org/abs/2412.19437). 671B total, 37B active, MLA.
- Qwen Team, "Qwen2 Technical Report" (2024), [2407.10671](https://arxiv.org/abs/2407.10671). GQA, QKV bias, 151,646-token vocabulary.
- Gemma Team, "Gemma" (2024), [2403.08295](https://arxiv.org/abs/2403.08295) (256k vocabulary, tied embeddings); "Gemma 2" (2024), [2408.00118](https://arxiv.org/abs/2408.00118); "Gemma 3" (2025), [2503.19786](https://arxiv.org/abs/2503.19786) (QK-norm replacing soft-capping; 5:1 local:global; 1,024-token window); [Hugging Face Gemma reference code](https://github.com/huggingface/transformers/blob/main/src/transformers/models/gemma/modeling_gemma.py) (√d embedding scale).
- OLMo Team, "2 OLMo 2 Furious" (2025), [2501.00656](https://arxiv.org/abs/2501.00656). QK-norm; reordered norm.

### Model families and their use

- Devlin et al., "BERT" (2019), [1810.04805](https://arxiv.org/abs/1810.04805), and the [bert-base-uncased config](https://huggingface.co/google-bert/bert-base-uncased/blob/main/config.json) (30,522; 512 positions).
- Liu et al., "RoBERTa" (2019), [1907.11692](https://arxiv.org/abs/1907.11692). Removing NSP matches or slightly improves results.
- Raffel et al., "T5" (2020), [1910.10683](https://arxiv.org/abs/1910.10683).
- Lan et al., "ALBERT" (2020), [1909.11942](https://arxiv.org/abs/1909.11942).
- Brown et al., "Language Models are Few-Shot Learners" (GPT-3, 2020), [2005.14165](https://arxiv.org/abs/2005.14165).
- Wang et al., "What Language Model Architecture and Pretraining Objective Work Best for Zero-Shot Generalization?" (2022), [2204.05832](https://arxiv.org/abs/2204.05832).
- Radford et al., "Whisper" (2022), [2212.04356](https://arxiv.org/abs/2212.04356). Encoder-decoder; 80-channel log-Mel input.
- Saharia et al., "Imagen" (2022), [2205.11487](https://arxiv.org/abs/2205.11487). Frozen T5-XXL encoder.
- Esser et al., "Scaling Rectified Flow Transformers" (Stable Diffusion 3, 2024), [2403.03206](https://arxiv.org/abs/2403.03206). CLIP-L/14, CLIP-G/14 and T5-XXL encoders (from the architecture figure).

### Embeddings and retrieval

- Reimers & Gurevych, "Sentence-BERT" (2019), [1908.10084](https://arxiv.org/abs/1908.10084). Table 1: \[CLS\] 29.19, averaged BERT 54.81, averaged GloVe 61.32.
- BehnamGhader et al., "LLM2Vec" (2024), [2404.05961](https://arxiv.org/abs/2404.05961).
- Model cards: [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) (384-d, mean pooling, 256 word-piece truncation, 22.7M parameters); [e5-base-v2](https://huggingface.co/intfloat/e5-base-v2) (query/passage prefixes, average pooling); [bge-base-en-v1.5](https://huggingface.co/BAAI/bge-base-en-v1.5) (CLS pooling, 512 tokens).

### Attention sinks (A4b)

- Xiao et al., "Efficient Streaming Language Models with Attention Sinks" (StreamingLLM, 2023), [2309.17453](https://arxiv.org/abs/2309.17453). Sum-to-one softmax explanation; first tokens visible to all; four sink tokens plus a rolling cache; positions within the cache; collapse when the first token is evicted; learnable sink token in pretraining; 4M tokens, 22.2× speedup.
- Gu et al., "When Attention Sink Emerges in Language Models: An Empirical View" (2024), [2410.10781](https://arxiv.org/abs/2410.10781). Sinks act like key biases; emerge after effective optimization on enough data; absent with sigmoid attention up to 1B parameters.
- Sun et al., "Massive Activations in Large Language Models" (2024), [2402.17762](https://arxiv.org/abs/2402.17762). Largest activation about 10,000× the median in LLaMA2-7B (100,000× is the abstract's illustrative example); they concentrate attention and act as bias terms.
- OpenAI, "gpt-oss-120b & gpt-oss-20b Model Card" (Aug 2025), [2508.10925](https://arxiv.org/abs/2508.10925). Learned per-head bias in the softmax denominator.

### Part C: beyond the core

- Coverage check: Stanford CS336 (Spring 2025) [schedule](http://cs336.stanford.edu/spring2025/), Lecture 3 "Architectures, hyperparameters" (stability topics: z-loss, QK-norm, soft-capping; parallel layers in GPT-J, PaLM, GPT-NeoX); [d2l.ai attention chapter](https://d2l.ai/chapter_attention-mechanisms-and-transformers/index.html) (including Windowed and Linear Attention).
- Beltagy et al., "Longformer" (2020), [2004.05150](https://arxiv.org/abs/2004.05150). Local window + global attention, linear scaling.
- Zaheer et al., "Big Bird" (2020), [2007.14062](https://arxiv.org/abs/2007.14062). Sparse attention with global tokens, linear.
- Katharopoulos et al., "Transformers are RNNs" (2020), [2006.16236](https://arxiv.org/abs/2006.16236). Kernel feature maps; O(N²) to O(N); up to 4,000× faster on long autoregressive prediction.
- Gu & Dao, "Mamba" (2023), [2312.00752](https://arxiv.org/abs/2312.00752). Selective SSM; linear scaling; about 5× throughput; 3B matching 2×-larger Transformers.
- Shazeer et al., "Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer" (2017), [1701.06538](https://arxiv.org/abs/1701.06538).
- Fedus, Zoph & Shazeer, "Switch Transformers" (2021), [2101.03961](https://arxiv.org/abs/2101.03961). Single-expert routing; capacity factor; dropped tokens; load-balancing loss with α = 10⁻².
- Dai et al., "DeepSeekMoE" (2024), [2401.06066](https://arxiv.org/abs/2401.06066). Fine-grained and shared experts.
- DeepSeek-V3 report (listed above), [2412.19437](https://arxiv.org/abs/2412.19437). 1 shared + 256 routed experts, 8 active; at most 4 nodes per token; auxiliary-loss-free bias balancing.
- Dosovitskiy et al., "An Image is Worth 16x16 Words" (ViT, 2020), [2010.11929](https://arxiv.org/abs/2010.11929). Patches, \[class\] token, learnable 1-D positions; below ResNets on mid-sized data; "large scale training trumps inductive bias".
- Radford et al., "Learning Transferable Visual Models From Natural Language Supervision" (CLIP, 2021), [2103.00020](https://arxiv.org/abs/2103.00020). Caption-image matching on 400M pairs; zero-shot transfer.
- Liu et al., "Visual Instruction Tuning" (LLaVA, 2023), [2304.08485](https://arxiv.org/abs/2304.08485). CLIP ViT-L/14 + projection + Vicuna; two-stage training with 595K alignment pairs.
- Chen et al., "Extending Context Window of Large Language Models via Positional Interpolation" (2023), [2306.15595](https://arxiv.org/abs/2306.15595). Up to 32,768 tokens within 1,000 steps.
- Peng et al., "YaRN" (2023), [2309.00071](https://arxiv.org/abs/2309.00071). 10× fewer tokens and 2.5× fewer steps; 128k on Llama 2; credits NTK-aware scaling to bloc97; Code Llama base 1M.
- Kaplan et al., "Scaling Laws for Neural Language Models" (2020), [2001.08361](https://arxiv.org/abs/2001.08361). Weak dependence on shape; aspect ratio can vary 40×.
- Chowdhery et al., "PaLM" (listed above), [2204.02311](https://arxiv.org/abs/2204.02311). Parallel layers (about 15% faster; small drop at 8B, none at 62B; cites Wang & Komatsuzaki 2021); z-loss 10⁻⁴·log²Z.
- Gemma 2 (listed above), [2408.00118](https://arxiv.org/abs/2408.00118). Soft-capping, cap 50 for attention and 30 for final logits.
- Tay et al., "UL2" (2022), [2205.05131](https://arxiv.org/abs/2205.05131). Mixture-of-Denoisers.
- Raffel et al., T5 (listed above). Prefix-LM masking and the three mask patterns (Figure 3).
- Ranzato et al., "Sequence Level Training with Recurrent Neural Networks" (2016), [1511.06732](https://arxiv.org/abs/1511.06732). Train-test mismatch makes generation brittle.
- Hugging Face Transformers, ["Generation with LLMs" guide](https://huggingface.co/docs/transformers/llm_tutorial). Left padding for batched generation.
- Code in Part C (linear-attention equivalence, soft-capping, z-loss, load-balancing loss) was run in NumPy before writing.
