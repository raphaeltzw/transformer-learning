# Build a Transformer from scratch

You will build the encoder–decoder from [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762) in PyTorch, train it to translate English into German, and compare your score with published ones.

**How it works.** You will write two files, `transformer.py` (the model) and `train.py` (the benchmark). Plumbing is given: paste it in. The parts that carry the ideas are exercises, marked `# EXERCISE n`, with `...` where your code goes. Each has hints you can open one at a time, and most have a check that passes only if you got it right. Solutions are at the [end](#solutions).

**What I assume.** You are comfortable with neural networks and backprop. You know POD, roughly how convolution works, and why LSTMs exist. I use those as reference points.

| Part | You write |
|---|---|
| [0. Setup](#0-setup) | |
| [1. Attention](#1-scaled-dot-product-attention) | Exercise 1 |
| [2. Multiple heads](#2-multi-head-attention) | Exercise 2 |
| [3. The rest of a layer](#3-feed-forward-residuals-layernorm) | |
| [4. Encoder and decoder layers](#4-encoder-and-decoder-layers) | Exercise 3 |
| [5. Positional encoding](#5-positional-encoding) | Exercise 4 |
| [6. Masks](#6-masks) | Exercise 5 |
| [7. Full model](#7-the-full-model) | |
| [8. Benchmark data](#8-the-benchmark-multi30k) | |
| [9. Loss and learning rate](#9-loss-and-learning-rate) | Exercise 6 |
| [10. Translate, train, score](#10-translate-train-score) | Exercise 7 |

**Notation.** $n$ is the sequence length, $d$ the model width (`d`), $h$ the number of heads. A sentence is a matrix $X \in \mathbb{R}^{n \times d}$ with **one row per token**. In code there is also a leading batch dimension `B`.

---

## 0. Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
```

```bash
pip install torch "tokenizers<1" sacrebleu numpy
```

The `<1` matters: `tokenizers` 1.x can no longer train a vocabulary, which we need in part 8.

Download the dataset (5 MB):

```bash
mkdir -p data && for f in train val test; do curl -L -o data/$f.jsonl https://huggingface.co/datasets/bentrevett/multi30k/resolve/main/$f.jsonl; done
```

Add `data/` and `model.pt` to `.gitignore` so you don't commit them by accident.

Start `transformer.py` with:

```python
# transformer.py
import math, torch, torch.nn as nn, torch.nn.functional as F
```

Put the checks in a separate `checks.py` that begins with `from transformer import *`.

---

## 1. Scaled dot-product attention

### The problem it solves

An RNN passes information from token $i$ to token $j$ through every step between them. The gradient along that path is a product of $|i-j|$ Jacobians, so it tends to vanish or explode. LSTMs and GRUs soften this but do not remove it, and the steps still have to run one after another.

Attention connects every token to every other token **directly**. The path length is 1, and all positions are computed at once, in a couple of matrix products.

### The math

Each token's new representation is a weighted average of information from all tokens:

$$
y_i = \sum_j \alpha_{ij} v_j, \qquad \alpha_{ij} \ge 0, \quad \sum_j \alpha_{ij} = 1
$$

The network has to work out the weights $\alpha_{ij}$ from the content. It does so with three learned linear projections of the tokens:

- **Query** $Q = XW_Q$: what token $i$ is looking for
- **Key** $K = XW_K$: what token $j$ advertises
- **Value** $V = XW_V$: what token $j$ hands over if it is chosen

The relevance of $j$ to $i$ is the inner product $q_i \cdot k_j$. All of them together, normalised row by row with a softmax:

$$
\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right) V
$$

### Reading it with POD in mind

In the method of snapshots you form the correlation matrix $C = XX^\top$, whose entries are inner products between snapshots. Expand the attention scores and you get something very close:

$$
QK^\top = X \underbrace{(W_Q W_K^\top)}_{\text{learned, rank} \le d_k} X^\top
$$

This is a correlation matrix between *tokens*, measured with a **learned, low-rank, non-symmetric** inner product instead of the standard one. Non-symmetric is useful: "it" may need to look at "dog" without "dog" needing "it".

The sum $\sum_j \alpha_{ij} v_j$ also resembles a POD reconstruction $\sum_j a_j \phi_j$: inner products give coefficients, coefficients combine vectors. The analogy ends there. The $v_j$ are not a fixed orthogonal basis but come from the current input, and nothing here is an optimal reconstruction. The projections are whatever gradient descent finds useful.

### Why divide by $\sqrt{d_k}$?

Suppose the entries of $q$ and $k$ are independent with mean 0 and variance 1. Each product $q_m k_m$ also has variance 1, so

$$
\text{Var}(q \cdot k) = \sum_{m=1}^{d_k} \text{Var}(q_m k_m) = d_k
$$

Typical scores therefore grow like $\sqrt{d_k}$. That is bad because of the softmax Jacobian. For $p = \text{softmax}(s)$,

$$
\frac{\partial p}{\partial s} = \text{diag}(p) - pp^\top
$$

With large scores, $p$ is almost one-hot, and this matrix is almost zero. It is the same saturation problem as the flat ends of $\tanh$. Dividing by $\sqrt{d_k}$ brings the variance back to 1.

### Exercise 1

`mask` is a boolean tensor, `True` where attending is **allowed**. A forbidden position must end up with weight exactly 0.

```python
# EXERCISE 1
def attention(q, k, v, mask):
    # q: (..., n, d_k)   k, v: (..., m, d_k)   mask: broadcasts to (..., n, m)
    ...
```

<details><summary>Hint 1: transposing with batch dimensions</summary>

`.T` is wrong for tensors with more than 2 dimensions. Swap only the last two with `k.transpose(-2, -1)`. The `@` operator treats everything before them as batch dimensions.
</details>

<details><summary>Hint 2: applying the mask</summary>

Zeroing weights *after* the softmax leaves rows that no longer sum to 1. Which score $s$ gives $e^s = 0$? See `tensor.masked_fill(condition, value)`, and note that it fills where the condition is `True`.
</details>

<details><summary>Hint 3: which axis for the softmax</summary>

Each query's weights over all the keys must sum to 1. Scores have shape `(queries, keys)`.
</details>

```python
# CHECK 1
q, k, v = (torch.randn(2, 5, 8) for _ in range(3))
m = torch.ones(5, 5, dtype=torch.bool).tril()
assert torch.allclose(attention(q, k, v, m), F.scaled_dot_product_attention(q, k, v, attn_mask=m), atol=1e-5)
```

---

## 2. Multi-head attention

### The math

One softmax gives one weighted average per token. But a verb may need its subject *and* its object *and* its tense, for different reasons, and a single average blurs them together. So run $h$ attentions in parallel, each with its own projections:

$$
\text{head}_i = \text{Attention}(XW_Q^i,\thickspace  XW_K^i,\thickspace  XW_V^i), \qquad
\text{MultiHead}(X) = [\text{head}_1; \dots; \text{head}_h]\thinspace  W_O
$$

If you know CNNs, heads play the role of multiple filters in one layer: same input, different features. The key difference is that a filter's weights are fixed after training and depend only on relative position, while attention weights are recomputed from the content of every sentence.

Each head works in $d_k = d/h$ dimensions, so the total cost stays about the same as one full-width head. Each head can compare tokens only within its own subspace of dimension at most $d_k$. $W_O$ then mixes the heads' results, which would otherwise sit in separate slots.

**Implementation trick.** Instead of $h$ small matrices, use one $d \times d$ matrix and cut its output into $h$ pieces. This is the same computation, because a $d \times d$ matrix is just the $h$ matrices of size $d \times d_k$ side by side.

### Exercise 2

The queries come from `x`; the keys and values come from `mem`. For self-attention you pass the same tensor for both. Part 4 uses the case where they differ.

```python
# EXERCISE 2
class MultiHeadAttention(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h = h
        self.q, self.k, self.v, self.o = (nn.Linear(d, d, bias=False) for _ in range(4))

    def forward(self, x, mem, mask):
        B, _, d = x.shape
        split = lambda t: ...  # (B, n, d) -> (B, h, n, d/h)
        ...                    # project, split, attend, merge heads, apply self.o
```

<details><summary>Hint 1: splitting</summary>

Two steps: `view` the last dimension as `(h, d/h)`, then `transpose` so that the head dimension sits next to the batch dimension. Your `attention` then handles all the heads at once with no changes.

Do not `view` straight to `(B, h, n, d/h)`. The shape is right, but it mixes numbers from different tokens. `x` and `mem` can have different lengths, so use `-1` for the length.
</details>

<details><summary>Hint 2: merging</summary>

Undo the split in reverse: `transpose`, then collapse the last two dimensions. After a transpose the memory is not contiguous, so use `reshape` rather than `view`.
</details>

```python
# CHECK 2
mha, ref = MultiHeadAttention(32, 4), nn.MultiheadAttention(32, 4, bias=False, batch_first=True)
ref.in_proj_weight.data = torch.cat([mha.q.weight, mha.k.weight, mha.v.weight])
ref.out_proj.weight.data = mha.o.weight.data
x, mem = torch.randn(2, 5, 32), torch.randn(2, 7, 32)
assert torch.allclose(mha(x, mem, torch.ones(5, 7, dtype=torch.bool)), ref(x, mem, mem)[0], atol=1e-5)
```

You have just reproduced `nn.MultiheadAttention`.

---

## 3. Feed-forward, residuals, LayerNorm

Three small pieces complete a layer. All are given.

**Feed-forward.** For fixed weights, attention is *linear* in the values: it only moves and mixes information. The per-token nonlinear processing happens in an ordinary two-layer MLP, applied to each token separately with the same weights:

$$
\text{FFN}(x) = W_2 \thinspace  \text{ReLU}(W_1 x + b_1) + b_2
$$

In CNN terms, this is a pair of 1×1 convolutions. So attention mixes *across* tokens, and the FFN mixes *across* features.

**Residual connection.** Output $x + f(x)$ instead of $f(x)$. The Jacobian becomes $I + \partial f / \partial x$, so the gradient always has the identity as a direct route through. The LSTM cell state uses the same additive trick over time; here it is used over depth.

**LayerNorm.** Standardise each token's vector over its $d$ features, then let the network rescale it:

$$
\text{LN}(x) = \gamma \odot \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta, \qquad \mu, \sigma^2 = \text{mean and variance of } x_1, \dots, x_d
$$

Unlike BatchNorm, it uses no statistics from other sentences, so padding and batch size do not affect it.

The paper wraps every sub-layer in the same way: $\text{LN}(x + \text{Dropout}(f(x)))$.

```python
# transformer.py
def feed_forward(d, d_ff):
    return nn.Sequential(nn.Linear(d, d_ff), nn.ReLU(), nn.Linear(d_ff, d))

class AddNorm(nn.Module):
    def __init__(self, d, p):
        super().__init__()
        self.norm, self.drop = nn.LayerNorm(d), nn.Dropout(p)

    def forward(self, x, fx):
        return self.norm(x + self.drop(fx))
```

> Most newer models use "pre-norm", $x + f(\text{LN}(x))$, which is easier to train when the network is deep. We follow the original paper.

---

## 4. Encoder and decoder layers

The **encoder** reads the English sentence. Each layer is self-attention, then FFN:

```python
# transformer.py
class EncoderLayer(nn.Module):
    def __init__(self, d, h, d_ff, p):
        super().__init__()
        self.attn, self.ff = MultiHeadAttention(d, h), feed_forward(d, d_ff)
        self.an1, self.an2 = AddNorm(d, p), AddNorm(d, p)

    def forward(self, x, src_mask):
        x = self.an1(x, self.attn(x, x, src_mask))
        return self.an2(x, self.ff(x))
```

The **decoder** writes the German sentence one token at a time. It models

$$
P(y_1, \dots, y_T \mid X) = \prod_{t=1}^{T} P(y_t \mid y_1, \dots, y_{t-1}, X)
$$

Each factor depends on two things, so a decoder layer has two attentions, followed by the FFN:

1. **Masked self-attention** over the German written so far ($y_1, \dots, y_{t-1}$).
2. **Cross-attention** to the English ($X$). Queries come from the decoder; keys and values come from the encoder output `mem`. The weights form a (German × English) matrix: a soft word alignment.

### Exercise 3

```python
# EXERCISE 3
class DecoderLayer(nn.Module):
    def __init__(self, d, h, d_ff, p):
        super().__init__()
        self.self_attn, self.cross_attn = MultiHeadAttention(d, h), MultiHeadAttention(d, h)
        self.ff = feed_forward(d, d_ff)
        self.an1, self.an2, self.an3 = (AddNorm(d, p) for _ in range(3))

    def forward(self, y, mem, src_mask, tgt_mask):
        ...
```

<details><summary>Hint</summary>

Three lines, in the pattern of `EncoderLayer.forward`. A mask describes the **keys**: which mask fits when the keys are German tokens, and which when they are English tokens?
</details>

The check for this one comes in part 7, on the whole model.

---

## 5. Positional encoding

### Attention cannot see order

Shuffle the tokens with a permutation matrix $P$, so $X \to PX$. The scores become $PSP^\top$ (where $S$ holds the original scores), and the softmax acts within each row, so

$$
\text{softmax}(PSP^\top)\thinspace  PV = P\thinspace \text{softmax}(S)\thinspace P^\top P V = P\thinspace \text{softmax}(S) V
$$

The output is the same, just shuffled. Without extra information, "dog bites man" and "man bites dog" give each word the same representation. An RNN gets order from its recurrence and a CNN from its kernel's layout; here we have to add it.

### The math

The paper adds a fixed vector to each token, depending on its position $t$:

$$
PE_{t,2i} = \sin(\omega_i t), \qquad PE_{t,2i+1} = \cos(\omega_i t), \qquad \omega_i = 10000^{-2i/d}
$$

Think of it as a clock with many hands, from fast (wavelength $2\pi$) to very slow (approaching $2\pi \cdot 10000$). Two properties make it a good choice.

**A shift is a rotation.** Moving by $k$ positions is the same linear map wherever you start, so "three words back" is easy to express with a linear projection:

$$
\begin{pmatrix} \sin \omega (t+k) \cr \cos \omega (t+k) \end{pmatrix} =
\begin{pmatrix} \cos \omega k & \sin \omega k \cr -\sin \omega k & \cos \omega k \end{pmatrix}
\begin{pmatrix} \sin \omega t \cr \cos \omega t \end{pmatrix}
$$

**Similarity depends only on distance.** Using $\sin a \sin b + \cos a \cos b = \cos(a-b)$:

$$
PE_s \cdot PE_t = \sum_i \cos\big(\omega_i (s-t)\big)
$$

You may recognise this from POD. When correlations depend only on separation, as in a statistically homogeneous direction, the POD modes are Fourier modes. Here we go the other way: we start from Fourier modes and get a translation-invariant correlation.

### Exercise 4

```python
# EXERCISE 4
def positional_encoding(T, d):
    ...  # return shape (T, d)
```

<details><summary>Hint 1: no loops</summary>

Make `pos` with shape `(T, 1)` and `freq` with shape `(d/2,)`. Their product broadcasts to `(T, d/2)`, holding every $\omega_i t$.
</details>

<details><summary>Hint 2: interleaving</summary>

Start from `torch.zeros(T, d)`. The even columns are `pe[:, 0::2]` and the odd ones `pe[:, 1::2]`. `torch.arange(0, d, 2)` gives you the $2i$ values.
</details>

```python
# CHECK 4
pe = positional_encoding(50, 16)
assert pe.shape == (50, 16) and torch.allclose(pe[0], torch.tensor([0., 1.] * 8))
G = pe @ pe.T
assert torch.allclose(G[0, 3], G[20, 23], atol=1e-4)  # same distance, same similarity
assert torch.allclose(pe[2, 2], torch.sin(torch.tensor(2 * 10000 ** (-2 / 16))), atol=1e-5)
```

---

## 6. Masks

There are two reasons to forbid attention.

**Padding.** Sentences in a batch have different lengths, so short ones are filled with a `PAD` token (id 0). Nobody should attend to it.

**Causality.** In training we feed the decoder the whole correct German sentence at once and predict all its tokens in parallel. Position $t$ must not see positions after $t$, or it could just copy the answer. So the allowed set is $j \le t$, a lower-triangular matrix. This is what lets us train without the sequential loop of an RNN.

### Exercise 5

Scores have shape `(B, h, queries, keys)`, and your masks must broadcast to that.

```python
# EXERCISE 5
def make_masks(src, tgt, pad=0):
    # src: (B, S) and tgt: (B, T) are token ids
    src_mask = ...  # (B, 1, 1, S): True where src is not padding
    tgt_mask = ...  # (B, 1, T, T): not padding AND not in the future
    return src_mask, tgt_mask
```

<details><summary>Hint 1: adding dimensions</summary>

Indexing with `None` inserts a dimension of size 1: `a[:, None, None, :]` turns `(B, S)` into `(B, 1, 1, S)`.
</details>

<details><summary>Hint 2: the causal part</summary>

`torch.ones(T, T, dtype=torch.bool, device=tgt.device).tril()`, combined with the padding part using `&`. The `device` matters once you train on a GPU.
</details>

```python
# CHECK 5
s, t = make_masks(torch.tensor([[5, 6, 0]]), torch.tensor([[7, 8, 0]]))
assert s.shape == (1, 1, 1, 3) and s.flatten().tolist() == [True, True, False]
assert t[0, 0].int().tolist() == [[1, 0, 0], [1, 1, 0], [1, 1, 0]]
```

---

## 7. The full model

This part is assembly, so it is given. Three details to notice:

- **Embeddings are scaled by $\sqrt{d}$.** They are initialised with standard deviation $1/\sqrt{d}$, so scaling gives entries of size about 1, comparable to the positional encoding they are added to.
- **One matrix does three jobs.** The English embedding, the German embedding and the output layer share $E \in \mathbb{R}^{|V| \times d}$. The output scores are $yE^\top$: the inner product of the decoder's output with every vocabulary vector. That is the attention score idea again.
- **The size.** The paper's base model uses `N=6, d=512, h=8, d_ff=2048`. The defaults below are much smaller, for reasons explained in part 8.

```python
# transformer.py
class Transformer(nn.Module):
    def __init__(self, vocab, N=4, d=128, h=4, d_ff=256, p=0.3, max_len=256):
        super().__init__()
        self.emb, self.drop, self.scale = nn.Embedding(vocab, d), nn.Dropout(p), math.sqrt(d)
        nn.init.normal_(self.emb.weight, std=d ** -0.5)
        self.register_buffer("pe", positional_encoding(max_len, d))
        self.enc = nn.ModuleList(EncoderLayer(d, h, d_ff, p) for _ in range(N))
        self.dec = nn.ModuleList(DecoderLayer(d, h, d_ff, p) for _ in range(N))

    def embed(self, ids):
        return self.drop(self.emb(ids) * self.scale + self.pe[:ids.size(1)])

    def encode(self, src, src_mask):
        x = self.embed(src)
        for layer in self.enc: x = layer(x, src_mask)
        return x

    def decode(self, tgt, mem, src_mask, tgt_mask):
        y = self.embed(tgt)
        for layer in self.dec: y = layer(y, mem, src_mask, tgt_mask)
        return y @ self.emb.weight.T

    def forward(self, src, tgt):
        src_mask, tgt_mask = make_masks(src, tgt)
        return self.decode(tgt, self.encode(src, src_mask), src_mask, tgt_mask)
```

This check tests exercises 3 and 5 together. It confirms that the future cannot leak into the past, that padding changes nothing, and that the decoder really uses the source sentence.

```python
# CHECK 7
model = Transformer(vocab=100).eval()  # eval() turns dropout off
src, tgt = torch.randint(3, 100, (2, 7)), torch.randint(3, 100, (2, 6))
out = model(src, tgt)
assert out.shape == (2, 6, 100)

future = tgt.clone(); future[:, 4] = (future[:, 4] - 2) % 97 + 3   # change token 4
assert torch.allclose(out[:, :4], model(src, future)[:, :4], atol=1e-4)       # 0-3 unaffected
assert not torch.allclose(out[:, 4], model(src, future)[:, 4], atol=1e-2)     # 4 affected
assert torch.allclose(out, model(F.pad(src, (0, 3)), tgt), atol=1e-4)         # padding ignored
assert not torch.allclose(out, model(src.flip(1), tgt), atol=1e-2)            # source and order matter
```

---

## 8. The benchmark: Multi30k

The paper's benchmark, WMT14 English→German, has 4.5 million sentence pairs and took 8 GPUs. We use the same language pair on [Multi30k](https://arxiv.org/abs/1605.00459): 29,000 image captions for training and 1,000 for testing (the "Test2016" set).

[Wu et al. (2021), Tables 1 and 6](https://arxiv.org/abs/2105.14462) report text-only Transformers on that test set:

| Model | Layers | $d$ | $d_{ff}$ | Heads | Parameters | BLEU |
|---|---|---|---|---|---|---|
| Base | 6 | 512 | 2048 | 8 | 49.1M | 38.33 |
| Small | 6 | 512 | 1024 | 4 | 36.5M | 39.68 |
| **Tiny** | **4** | **128** | **256** | **4** | **2.6M** | **41.02** |

The smallest model wins, because 29,000 sentences are not enough to feed 49M parameters. Tiny is what you are building.

**BLEU** measures overlap with a human translation:

$$
\text{BLEU} = 100 \cdot \underbrace{\min\left(1, e^{1 - r/c}\right)}_{\text{penalty for being too short}} \cdot \left( p_1 p_2 p_3 p_4 \right)^{1/4}
$$

Here $p_n$ is the fraction of the model's $n$-grams that also appear in the reference, $c$ is the output length and $r$ the reference length. Higher is better. Good translations rarely come near 100, because there is more than one correct answer.

**Tokens.** We split text into subwords with byte-pair encoding (BPE): start from single bytes and repeatedly merge the most frequent neighbouring pair. Common words become one token, and rare ones like "Antriebsradsystem" become several, so there are no unknown words.

Start `train.py` with this. Every sentence becomes `[BOS] tokens [EOS]`, and sentences of similar length are batched together to limit padding.

```python
# train.py
import json, random, time, torch, torch.nn.functional as F, sacrebleu
from torch.nn.utils.rnn import pad_sequence
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers
from transformer import Transformer, make_masks

PAD, BOS, EOS = 0, 1, 2
torch.manual_seed(0); random.seed(0)
device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
data = {s: [json.loads(line) for line in open(f"data/{s}.jsonl")] for s in ("train", "val", "test")}

tok = Tokenizer(models.BPE())
tok.pre_tokenizer, tok.decoder = pre_tokenizers.ByteLevel(), decoders.ByteLevel()
tok.train_from_iterator(
    (row[lang] for row in data["train"] for lang in ("en", "de")),
    trainers.BpeTrainer(vocab_size=10000, special_tokens=["<pad>", "<bos>", "<eos>"],
                        initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))

to_ids = lambda text: torch.tensor([BOS] + tok.encode(text).ids + [EOS])
pairs = {s: [(to_ids(row["en"]), to_ids(row["de"])) for row in data[s]] for s in data}

def batches(split, size=128, shuffle=False):
    p = sorted(pairs[split], key=lambda x: len(x[1]) + random.random())
    chunks = [p[i:i + size] for i in range(0, len(p), size)]
    if shuffle: random.shuffle(chunks)
    for c in chunks:
        yield [pad_sequence(s, batch_first=True, padding_value=PAD).to(device) for s in zip(*c)]
```

---

## 9. Loss and learning rate

### Shifted targets

The decoder's job at every position is to predict the **next** token. For the target `BOS Ein Hund rennt EOS`:

| Decoder input | `BOS` | `Ein` | `Hund` | `rennt` |
|---|---|---|---|---|
| Must predict | `Ein` | `Hund` | `rennt` | `EOS` |

Feeding the correct previous tokens, rather than the model's own guesses, is called **teacher forcing**.

### Label smoothing

The loss is cross-entropy, but the target puts only $1 - \varepsilon$ on the correct token and spreads $\varepsilon = 0.1$ evenly over the whole vocabulary:

$$
\mathcal{L} = -\sum_{w \in V} q(w) \log p(w), \qquad q(w) = (1-\varepsilon)\thinspace \mathbb{1}[w = y] + \frac{\varepsilon}{|V|}
$$

With a one-hot target, the loss keeps falling as the correct logit goes to infinity, which rewards overconfidence. Smoothing puts the optimum at a finite value. As a result, the **smoothed loss cannot reach 0**. Its minimum is the entropy of $q$, about 1.25 for $|V| = 10{,}000$.

### Warm-up

The paper uses Adam with a learning rate that rises linearly for `warmup` steps, then decays:

$$
\eta(s) = d^{-1/2} \cdot \min\left(s^{-1/2},\thickspace  s \cdot \text{warmup}^{-3/2}\right)
$$

The two branches meet at $s = \text{warmup}$. Early on, Adam's estimates of the gradient's variance rest on very few samples, so large steps are risky, particularly with post-norm layers.

### Exercise 6

```python
# EXERCISE 6
def loss_fn(model, src, tgt, smoothing=0.0):
    ...  # shift the target, run the model, return the cross-entropy, ignoring PAD

def lr(step, d=128, warmup=2000):
    ...  # step starts at 0
```

<details><summary>Hint 1: shifting</summary>

Input: everything except the last token, `tgt[:, :-1]`. Labels: everything except the first.
</details>

<details><summary>Hint 2: cross-entropy</summary>

`F.cross_entropy` has the arguments `ignore_index` and `label_smoothing`. It wants logits of shape `(N, vocab)` and labels of shape `(N,)`, so merge the batch and time dimensions with `.flatten(0, 1)` and `.flatten()`.
</details>

<details><summary>Hint 3: step 0</summary>

$0^{-1/2}$ raises an error in Python, so use `step + 1` in the formula.
</details>

```python
# CHECK 6 (run at the bottom of train.py, then delete)
assert max(range(9000), key=lr) == 1999 and abs(lr(1999) - 0.001976) < 1e-5
perfect = lambda src, tgt_in: 50.0 * F.one_hot(torch.tensor([[7, 8, 2, 5]]), 10)
assert loss_fn(perfect, None, torch.tensor([[1, 7, 8, 2, 0]])) < 1e-4   # the last label is PAD, so it is ignored
```

---

## 10. Translate, train, score

### Generating text

When translating there is no correct German to feed in, so the model has to consume its own output. Run the encoder once. Then start from `BOS` and repeat: run the decoder, take the most likely next token, append it, and stop at `EOS`. This is **greedy decoding**.

### Exercise 7

```python
# EXERCISE 7
@torch.no_grad()
def translate(model, src, max_len=60):
    src_mask = make_masks(src, src)[0]
    mem = model.encode(src, src_mask)
    tgt = torch.full((len(src), 1), BOS, device=device)
    done = torch.zeros(len(src), dtype=torch.bool, device=device)
    for _ in range(max_len):
        ...  # 1. decode   2. pick the next token, or PAD if done   3. append it to tgt   4. update done
        if done.all(): break
    return [text.strip() for text in tok.decode_batch(tgt.tolist())]  # drops BOS, EOS and PAD
```

<details><summary>Hint 1: which output to use</summary>

`model.decode(...)` returns `(B, T, vocab)`: a prediction for *every* position. You already have the earlier tokens, so you only need the last position. The target mask must be rebuilt at each step, because `tgt` grows.
</details>

<details><summary>Hint 2: finished sentences</summary>

`next_token.masked_fill(done, PAD)` stops finished sentences from growing. Then `done |= next_token == EOS`.
</details>

<details><summary>Hint 3: appending</summary>

`torch.cat([tgt, next_token[:, None]], dim=1)`
</details>

### Training loop

You have written this kind of loop many times, so it is given.

```python
# train.py
def bleu(model, split):
    model.eval()
    hyps, refs = [], []
    for src, tgt in batches(split):
        hyps += translate(model, src)
        refs += [text.strip() for text in tok.decode_batch(tgt.tolist())]
    return sacrebleu.corpus_bleu(hyps, [refs]).score

model = Transformer(tok.get_vocab_size()).to(device)
print(f"{sum(p.numel() for p in model.parameters()):,} parameters on {device}")
opt = torch.optim.Adam(model.parameters(), lr=1.0, betas=(0.9, 0.98), eps=1e-9)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lr)

for epoch in range(1, 41):
    model.train()
    start, losses = time.time(), []
    for src, tgt in batches("train", shuffle=True):
        loss = loss_fn(model, src, tgt, smoothing=0.1)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        losses.append(loss.detach())
    model.eval()
    with torch.no_grad():
        val = torch.stack([loss_fn(model, *b) for b in batches("val")]).mean()
    print(f"epoch {epoch:2d}  train {torch.stack(losses).mean():.3f}  val {val:.3f}  {time.time() - start:.0f}s")
    if epoch % 10 == 0: print(f"  val BLEU {bleu(model, 'val'):.1f}")

print(f"test BLEU {bleu(model, 'test'):.1f}")
torch.save(model.state_dict(), "model.pt")
print(translate(model, to_ids("A dog is running through the snow.")[None].to(device)))
```

```bash
python train.py
```

The training loss is smoothed and the validation loss is not, so **validation will be lower than training**. That is expected here.

### What to expect

Running exactly this code on an Apple M5 Max took 6–7 s per epoch with nothing else running, so about 5 minutes in total:

| Epoch | Train loss | Val loss | Val BLEU |
|---|---|---|---|
| 1 | 7.76 | 5.84 | |
| 5 | 4.16 | 2.95 | |
| 10 | 3.20 | 2.06 | 31.1 |
| 20 | 2.63 | 1.67 | 36.0 |
| 40 | 2.34 | 1.51 | 39.0 |

**Test BLEU: 38.1.** Two other runs gave 38.3 and 37.3, so anything around 37–38.5 means your model works. If you land far below, suspect the target shift, the masks in `translate`, or the learning rate.

**Compared with the published 41.02** for the same architecture, you are about 3 points short. Known differences are that Wu et al. use beam search with 5 beams, average their last 10 checkpoints, and train with a different schedule and batching. They also do not say which BLEU tool or text casing they used, and that alone can shift the score, so treat the comparison as approximate.

### Experiments

Predict the outcome before you run each one.

1. **Remove the positional encoding** (`model.pe.zero_()` after creating the model). How much does word order matter?
2. **Lower the dropout** to `p=0.1`, the paper's value. Watch the train and validation losses separately.
3. **Use the paper's base size**: `Transformer(vocab, N=6, d=512, h=8, d_ff=2048, p=0.1)`. Pass `d=512` to `lr` too. I have not run this one here; expect it to be much slower.
4. **Average the weights** of the last few epochs' checkpoints. It is a few lines and is one of the known differences above.
5. **Beam search**: keep the 5 best partial translations at each step instead of 1. This is the hardest of the five.

<details><summary>What I measured for 1 and 2</summary>

| Run (one seed each) | Final train loss | Final val loss | Test BLEU |
|---|---|---|---|
| As written | 2.34 | 1.51 | 38.1 |
| No positional encoding | 2.49 | 1.83 | 29.1 |
| Dropout 0.1 | 1.90 | 1.75 | 36.0 |

**No positional encoding** costs 9 points but does not collapse. The encoder sees an unordered bag of words, but captions are often guessable from that. The decoder still gets some order information, because the causal mask shows each position a different-sized set of tokens.

**Dropout 0.1** overfits: the training loss is much lower, while the validation loss bottoms out and climbs again. It is the same effect that makes the 49M-parameter model lose to the 2.6M one.
</details>

### Where to go next

- Delete the encoder and the cross-attention, and what remains is a GPT-style language model.
- Reread [the paper](https://arxiv.org/abs/1706.03762). Section 3 is now code you have written.

---

## Solutions

Try each exercise first. If a check fails, compare tensor shapes before you look here: most bugs in this model are shape or axis bugs.

<details><summary>Solution 1: attention</summary>

```python
# SOLUTION 1
def attention(q, k, v, mask):
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.size(-1))
    scores = scores.masked_fill(~mask, float("-inf"))
    return scores.softmax(-1) @ v
```
</details>

<details><summary>Solution 2: multi-head attention</summary>

```python
# SOLUTION 2
class MultiHeadAttention(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h = h
        self.q, self.k, self.v, self.o = (nn.Linear(d, d, bias=False) for _ in range(4))

    def forward(self, x, mem, mask):
        B, _, d = x.shape
        split = lambda t: t.view(B, -1, self.h, d // self.h).transpose(1, 2)
        out = attention(split(self.q(x)), split(self.k(mem)), split(self.v(mem)), mask)
        return self.o(out.transpose(1, 2).reshape(B, -1, d))
```
</details>

<details><summary>Solution 3: decoder layer</summary>

```python
# SOLUTION 3
class DecoderLayer(nn.Module):
    def __init__(self, d, h, d_ff, p):
        super().__init__()
        self.self_attn, self.cross_attn = MultiHeadAttention(d, h), MultiHeadAttention(d, h)
        self.ff = feed_forward(d, d_ff)
        self.an1, self.an2, self.an3 = (AddNorm(d, p) for _ in range(3))

    def forward(self, y, mem, src_mask, tgt_mask):
        y = self.an1(y, self.self_attn(y, y, tgt_mask))
        y = self.an2(y, self.cross_attn(y, mem, src_mask))
        return self.an3(y, self.ff(y))
```
</details>

<details><summary>Solution 4: positional encoding</summary>

```python
# SOLUTION 4
def positional_encoding(T, d):
    pos = torch.arange(T).unsqueeze(1)
    freq = 10000 ** (-torch.arange(0, d, 2) / d)
    pe = torch.zeros(T, d)
    pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * freq), torch.cos(pos * freq)
    return pe
```
</details>

<details><summary>Solution 5: masks</summary>

```python
# SOLUTION 5
def make_masks(src, tgt, pad=0):
    T = tgt.size(1)
    src_mask = (src != pad)[:, None, None, :]
    causal = torch.ones(T, T, dtype=torch.bool, device=tgt.device).tril()
    tgt_mask = (tgt != pad)[:, None, None, :] & causal
    return src_mask, tgt_mask
```
</details>

<details><summary>Solution 6: loss and learning rate</summary>

```python
# SOLUTION 6
def loss_fn(model, src, tgt, smoothing=0.0):
    logits = model(src, tgt[:, :-1])
    return F.cross_entropy(logits.flatten(0, 1), tgt[:, 1:].flatten(), ignore_index=PAD, label_smoothing=smoothing)

def lr(step, d=128, warmup=2000):
    step += 1
    return d ** -0.5 * min(step ** -0.5, step * warmup ** -1.5)
```
</details>

<details><summary>Solution 7: greedy decoding</summary>

```python
# SOLUTION 7
@torch.no_grad()
def translate(model, src, max_len=60):
    src_mask = make_masks(src, src)[0]
    mem = model.encode(src, src_mask)
    tgt = torch.full((len(src), 1), BOS, device=device)
    done = torch.zeros(len(src), dtype=torch.bool, device=device)
    for _ in range(max_len):
        logits = model.decode(tgt, mem, src_mask, make_masks(src, tgt)[1])
        next_token = logits[:, -1].argmax(-1).masked_fill(done, PAD)
        tgt = torch.cat([tgt, next_token[:, None]], dim=1)
        done |= next_token == EOS
        if done.all(): break
    return [text.strip() for text in tok.decode_batch(tgt.tolist())]
```
</details>
