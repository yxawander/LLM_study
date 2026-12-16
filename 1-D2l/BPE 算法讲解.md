# BPE 算法（Byte Pair Encoding）

BPE，全称 **Byte Pair Encoding（字节对编码）**，最初是一种数据压缩算法，现在广泛用于大语言模型的 Tokenizer（分词器）。

在学习 MiniMind 时，BPE 是整个大语言模型流程的起点。因为 Transformer 并不能直接处理文本，我们需要先将文本转换成 Token，再转换成数字 ID，最后通过 Embedding 得到向量。

| 阶段            | 示例结果                                                         |
| ------------- | ------------------------------------------------------------ |
| 原始文本          | `I love learning`                                            |
| BPE Tokenizer | `["I", " love", " learn", "ing"]`（前导空格属于 Token）              |
| 查词表           | `[12, 156, 328, 67]`                                         |
| Embedding     | 4 个 ID 转为形状为 `(4, hidden_size)` 的向量矩阵，再送入 Transformer Blocks |

分词结果和 Token ID 均为示意。批量输入时，Token IDs 的形状是 `(batch_size, seq_len)`，Embedding 输出的形状是 `(batch_size, seq_len, hidden_size)`。

## 1. 为什么需要 BPE？

假设我们有三个单词：

```text
low
lower
lowest
```

我们有三种分词思路。

**方案一：按照字符分词**

```text
low    → l, o, w
lower  → l, o, w, e, r
lowest → l, o, w, e, s, t
```

优点是词表很小，缺点是序列太长，增加了 Transformer 的计算量。

**方案二：按照单词分词**

```text
low    → low
lower  → lower
lowest → lowest
```

优点是序列很短，缺点是词表会非常大，而且遇到没有见过的新单词时，很难处理。

**方案三：按照子词分词（BPE）**

```text
low    → low
lower  → low, er
lowest → low, est
```

将常见的字符组合合并起来，形成子词（Subword）。这里的切分用于比较分词粒度，下面四轮训练得到的切分由具体的合并规则决定。

| 分词方式 | 词表大小 | 序列长度 | 未见单词处理能力 |
|--------|--------|--------|--------|
| 字符级 | 小 | 长 | 强 |
| 单词级 | 大 | 短 | 弱 |
| BPE 子词级 | 适中、可控 | 适中 | 强 |

BPE 实际上是在**词表大小和序列长度之间寻找平衡**。

## 2. BPE 算法的核心思想

BPE 的核心非常简单：

**不断统计语料中相邻 Token 对出现的频率，每次将出现频率最高的一对 Token 合并成一个新的 Token，并加入词表。**

不断重复这个过程，直到达到指定的词表大小或其他停止条件。

注意，BPE 不需要理解单词的含义，也不需要理解语法，它主要依靠统计规律完成分词。

## 3. BPE 的训练过程（完整示例）

假设我们的训练语料非常简单，只有三个单词：

| 单词 | 出现次数 |
|--------|--------|
| low | 5 |
| lower | 3 |
| lowest | 2 |

### 第 0 步：初始化词表

首先将所有单词拆成最基本的字符：

```text
l o w         × 5
l o w e r     × 3
l o w e s t   × 2
```

初始词表：

```python
vocab = ["l", "o", "w", "e", "r", "s", "t"]
```

词表大小为 7。

为了方便理解，这里使用字符级 BPE 举例，暂时忽略空格、单词边界和特殊 Token。

### 第 1 步：统计相邻 Token 对

注意，必须是相邻的两个 Token，而且要考虑单词出现的次数。

设第 $i$ 种单词的出现次数为 $f_i$，当前 Token 序列中相邻对 $(a,b)$ 出现的次数为 $n_i(a,b)$。该 Token 对在语料中的频次是各单词内匹配次数的加权和。

$$
\operatorname{Count}(a,b)=\sum_i f_i\,n_i(a,b)
$$

三个单词都恰好包含一次 `(l, o)`，因此 $\operatorname{Count}(l,o)=5+3+2=10$。

| Token 对 | 频次 |
| --- | ---: |
| `(l, o)` | 10 |
| `(o, w)` | 10 |
| `(w, e)` | 5 |
| `(e, r)` | 3 |
| `(e, s)` | 2 |
| `(s, t)` | 2 |

`(l, o)` 和 `(o, w)` 的频率最高。这里假设优先选择 `(l, o)`。

将 `l` 和 `o` 合并为 `lo`。

```text
l + o → lo
```

此时语料变成：

```text
lo w         × 5
lo w e r     × 3
lo w e s t   × 2
```

词表更新：

```python
vocab = ["l", "o", "w", "e", "r", "s", "t", "lo"]
```

词表大小变成 8。

注意：**原来的 l 和 o 不会从词表中删除。**

### 第 2 步：重新统计并合并

现在频率最高的 Token 对是 `(lo, w)`，出现了 10 次。

于是：

```text
lo + w → low
```

语料变成：

```text
low         × 5
low e r     × 3
low e s t   × 2
```

词表大小变成 9，新增了 `low`。

### 第 3 步：继续合并

现在相邻 Token 对的频率为：

| Token 对 | 频率 |
|--------|--------|
| `(low, e)` | 5 |
| `(e, r)` | 3 |
| `(e, s)` | 2 |
| `(s, t)` | 2 |

因此：

```text
low + e → lowe
```

语料变成：

```text
low         × 5
lowe r      × 3
lowe s t    × 2
```

词表大小变成 10。

你会发现，BPE 合并出了 `lowe` 这种并不具备独立语言含义的子词。这是因为 BPE 并不关心语义，只关心出现频率。

### 第 4 步：继续重复

接下来出现频率最高的是 `(lowe, r)`。

```text
lowe + r → lower
```

最终词表大小变成 11，语料变为 `low × 5`、`lower × 3` 和 `lowe s t × 2`。

### 四轮合并一览

![[99-附件/1-D2l/BPE 算法讲解/bpe-training-merges.svg]]

|  步骤 | 本轮合并               | 本轮频次 | `low`（×5） | `lower`（×3） | `lowest`（×2）  | 词表大小 | 语料总 Token 数 |
| --: | ------------------ | ---: | --------- | ----------- | ------------- | ---: | ----------: |
|   0 | 初始化                |    — | `l o w`   | `l o w e r` | `l o w e s t` |    7 |          42 |
|   1 | `l + o → lo`       |   10 | `lo w`    | `lo w e r`  | `lo w e s t`  |    8 |          32 |
|   2 | `lo + w → low`     |   10 | `low`     | `low e r`   | `low e s t`   |    9 |          22 |
|   3 | `low + e → lowe`   |    5 | `low`     | `lowe r`    | `lowe s t`    |   10 |          17 |
|   4 | `lowe + r → lower` |    3 | `low`     | `lower`     | `lowe s t`    |   11 |          14 |

语料总 Token 数按单词频次加权。例如，最后一轮后为 $5\times1+3\times1+2\times3=14$。

## 4. BPE 训练完成后得到了什么？

### Vocabulary（词表）

记录每个 Token 对应的数字 ID。

```python
vocab = {
    "l": 0,
    "o": 1,
    "w": 2,
    "e": 3,
    "r": 4,
    "s": 5,
    "t": 6,
    "lo": 7,
    "low": 8,
    "lowe": 9,
    "lower": 10
}
```

### Merges（合并规则）

记录训练过程中每一次合并的顺序。

```python
merges = [
    ("l", "o"),
    ("lo", "w"),
    ("low", "e"),
    ("lowe", "r")
]
```

词表决定了 Token 和 ID 的对应关系，合并规则决定了如何将原始文本拆分成 Token。

## 5. BPE 的推理过程（如何对新文本分词）

Tokenizer 已经训练完成时，对输入 `lowest` 使用已学习的合并规则。标准的编码过程会在当前序列里找出命中的相邻对，优先应用训练时排名最高的规则，直到没有规则可以应用。

| 步骤 | 应用的规则 | Token 序列 |
| --- | --- | --- |
| 初始化 | 拆成字符 | `l o w e s t` |
| 1 | `l + o → lo` | `lo w e s t` |
| 2 | `lo + w → low` | `low e s t` |
| 3 | `low + e → lowe` | `lowe s t` |
| 结束 | `lowe + r → lower` 无法匹配 | `lowe s t` |

查询词表后得到 `lowe → 9`、`s → 5`、`t → 6`，可以把这 3 个 ID 送入 Embedding 层。

```python
tokenizer.encode("lowest")

# [9, 5, 6]
```

编码由已学习的相邻对合并优先级决定。

## 6. BPE 如何处理中文？

![[99-附件/1-D2l/BPE 算法讲解/bpe-utf8-merges.svg]]

前面讲解的是基于字符的 BPE，但是现代大语言模型中经常使用的是 **Byte-level BPE（字节级 BPE）**。

字节级 BPE 先将文本转换成 UTF-8 字节，并从字节开始合并。

例如：

```python
text = "你好"

print(list(text.encode("utf-8")))

# [228, 189, 160, 229, 165, 189]
```

UTF-8 字节 `[228, 189, 160]` 对应「你」，`[229, 165, 189]` 对应「好」。如果学到了相应规则，这六个字节可以先合并为 `["你", "好"]` 两个 Token。如果训练语料中的频次支持进一步合并，且预分词允许跨过这两个字的边界，分词器也可能学到一个 `"你好"` Token。

因为一个字节有 8 位，所以总共有：

$$
2^8=256
$$

种可能的字节。

只要初始词表包含全部 256 种字节，理论上就可以表示任意 UTF-8 文本，包括中文、英文、日文、Emoji 等，而不需要为所有 Unicode 字符建立初始词表。

这也是字节级 BPE 的一个重要优势。

### 6.1 UTF-8 与 ByteLevel 字节映射

Python 的字符串按 Unicode 字符遍历，UTF-8 编码则输出字节。例如：

```python
text = "Hello你好"

print(list(text))
print(list(text.encode("utf-8")))
```

```text
['H', 'e', 'l', 'l', 'o', '你', '好']
[72, 101, 108, 108, 111, 228, 189, 160, 229, 165, 189]
```

字符级 BPE 可能遇到初始字符表里没有的字符。ByteLevel 使用覆盖全部 256 种字节的符号表，同时把每个字节可逆地映射为一个可表示的 Unicode 字符，便于在 `tokenizer.json` 中保存和查看。

| 原始内容 | 字节值 | ByteLevel 符号 |
| --- | ---: | --- |
| 空格 | 32 | `Ġ` |
| 换行符 | 10 | `Ċ` |
| 制表符 | 9 | `ĉ` |
| `H` | 72 | `H` |
| `e` | 101 | `e` |

因此，词表中的 `Ġhello` 解码后是 ` hello`，开头的空格也会保留。「你」「好」的字节分别映射为 `ä½ł`、`å¥½`。用 MiniMind 官方附带的分词器编码整段「你好」时，实际得到合并词元 `ä½łå¥½`，其 ID 为 `1968`。这是下方所链接版本的实测结果。 [MiniMind tokenizer.json](https://github.com/jingyaogong/minimind/blob/master/model/tokenizer.json)

![[99-附件/1-D2l/BPE 算法讲解/bytelevel-mapping.svg]]

#### 对比不同文本的 ByteLevel 映射

![[99-附件/1-D2l/BPE 算法讲解/bytelevel-text-examples.svg]]

图中每个 UTF-8 字节都对应一个 ByteLevel 字符。「我爱学习」的 4 个汉字编码为 12 个字节，因此映射后有 12 个字符。空格和换行分别映射为 `Ġ` 和 `Ċ`，图中的 `\n` 表示实际换行。最终的词元数量由后续的 BPE 合并决定。

### 6.2 预分词边界

预分词先把输入分成片段，BPE 再在各片段内部应用合并规则。以 `Hello world!` 为例：

| 阶段              | 结果                                              |
| --------------- | ----------------------------------------------- |
| 预分词逻辑划分         | `["Hello", " world", "!"]`                      |
| ByteLevel 映射    | `["Hello", "Ġworld", "!"]`                      |
| BPE 切分示意        | `["Hell", "o", "Ġ", "world", "!"]`              |
| MiniMind 主线实际编码 | `["Hello", "Ġworld", "!"]` → `[1602, 1707, 36]` |

即使两个片段末尾和开头的符号在原文本中相邻，BPE 合并也止于预分词边界。MiniMind 训练脚本中，同一个 ByteLevel 预分词器负责划分片段和映射字节。 [MiniMind 分词器训练脚本](https://github.com/jingyaogong/minimind/blob/master/trainer/train_tokenizer.py#L41-L43)

```python
tokenizer = Tokenizer(models.BPE())

tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(
    add_prefix_space=False
)
```

`add_prefix_space=False` 保留输入原有的开头，避免强制给第一个词前补空格。编码时，UTF-8 提供字节序列，ByteLevel 提供预分词边界和可逆符号，BPE 在边界内按已学习的规则合并。解码时，ByteLevel 解码器将符号还原为字节，再恢复文本。

## 7. 用 Python 实现一个简单的 BPE

BPE 本身不涉及深度学习，因此不需要使用 PyTorch，用普通 Python 就可以实现。

```python
from collections import Counter

# 初始化语料
corpus = [
    (list("low"), 5),
    (list("lower"), 3),
    (list("lowest"), 2)
]

# 初始化词表
vocab = set("lowerst")
merges = []
```

首先实现统计相邻 Token 对的函数：

```python
def get_stats(corpus):
    pairs = Counter()

    for tokens, freq in corpus:
        for i in range(len(tokens) - 1):
            pair = (tokens[i], tokens[i + 1])
            pairs[pair] += freq

    return pairs
```

然后实现合并函数：

```python
def merge_pair(tokens, pair):
    result = []
    i = 0

    while i < len(tokens):
        if (
            i < len(tokens) - 1
            and tokens[i] == pair[0]
            and tokens[i + 1] == pair[1]
        ):
            result.append(pair[0] + pair[1])
            i += 2
        else:
            result.append(tokens[i])
            i += 1

    return result
```

最后开始训练：

```python
vocab_size = 11

while len(vocab) < vocab_size:

    # 1. 统计相邻 Token 对
    pairs = get_stats(corpus)

    if not pairs:
        break

    # 2. 找到频率最高的 Token 对
    best_pair = max(pairs, key=pairs.get)

    # 3. 更新语料
    corpus = [
        (merge_pair(tokens, best_pair), freq)
        for tokens, freq in corpus
    ]

    # 4. 更新词表和合并规则
    vocab.add("".join(best_pair))
    merges.append(best_pair)

    print(best_pair)
```

输出：

```text
('l', 'o')
('lo', 'w')
('low', 'e')
('lowe', 'r')
```

编码函数：

```python
def encode(text):
    tokens = list(text)

    for pair in merges:
        tokens = merge_pair(tokens, pair)

    return tokens

print(encode("lowest"))

# ['lowe', 's', 't']
```

- `corpus` 保存三个单词各自的 Token 列表和出现次数。`get_stats` 输入整个语料，输出从相邻 Token 对到加权次数的 `Counter`。
- `merge_pair` 输入一个长度为 $n$ 的 Token 列表和一个目标对，从左到右合并互不重叠的匹配。若合并 $k$ 次，输出列表长度为 $n-k$。
- 训练循环更新当前语料、词表集合和有序合并列表。第一轮出现并列时，`max` 取最先遍历到的 `(l, o)`。
- 教学版 `encode` 按本例的规则顺序扫描，输入字符串并返回 Token 列表。`lowest` 从 6 个字符变成 3 个 Token。若需要 Token IDs，再用第 4 节的词表逐项映射。

教学实现省略了字节映射、预分词、特殊 Token、持久化和性能优化等工程细节。

## 8. BPE 和大语言模型训练有什么关系？

| 对比 | Tokenizer 训练 | GPT 模型训练 |
|--------|--------|--------|
| 输入 | 原始文本 | Token IDs |
| 学习内容 | 词表、合并规则 | 神经网络权重 |
| 核心算法 | 频率统计与合并 | 梯度下降、反向传播 |
| 是否需要梯度 | 否 | 是 |
| 是否需要 GPU | 通常不需要 | 通常需要 |
| 输出 | Tokenizer | 大语言模型权重 |

```text
原始语料 → 训练 Tokenizer（统计频次、合并相邻对）→ 固定 Vocabulary + Merges
模型训练语料 → 用固定的 Tokenizer 编码 → Token IDs
Token IDs → Embedding → Transformer → LM Head → Loss → 反向传播更新模型参数
```

正常情况下，GPT 开始训练之后，Tokenizer 就已经固定下来了，BPE 的合并规则不会随着反向传播而发生改变。

## 9. 词表大小为什么重要？

在 MiniMind 中，你会看到类似 `vocab_size` 这样的参数。

假设：

```python
vocab_size = 6400
hidden_size = 512
```

那么 Embedding 层的权重矩阵维度为：

$$
W_{\text{embedding}}\in\mathbb{R}^{6400\times512}
$$

LM Head 的权重矩阵通常具有相同的存储形状（PyTorch Linear 的权重布局）。

词表大小不仅影响分词结果，还直接影响模型参数量。

### 词表大小与模型参数量

![[99-附件/1-D2l/BPE 算法讲解/bpe-vocab-parameter-count.svg]]

设词表大小为 $V$，隐藏维度为 $H$。Embedding 保存 $V\times H$ 个权重，PyTorch 中无偏置的 LM Head 可用 `Linear(H, V, bias=False)`，其权重存储形状也是 `(V, H)`。LM Head 将 Transformer 输出从 `(batch_size, seq_len, H)` 映射为 `(batch_size, seq_len, V)` 的 logits。

$$
P_{\mathrm{shared}} = VH,\qquad P_{\mathrm{unshared}} = 2VH
$$

| 词表大小 $V$ | 隐藏维度 $H$ | 权重矩阵形状 | 共享权重参数量 | 独立权重参数量 |
| ---: | ---: | --- | ---: | ---: |
| 6,400 | 512 | `6,400 × 512` | 3,276,800 | 6,553,600 |
| 6,400 | 1,024 | `6,400 × 1,024` | 6,553,600 | 13,107,200 |
| 6,400 | 4,096 | `6,400 × 4,096` | 26,214,400 | 52,428,800 |
| 32,000 | 512 | `32,000 × 512` | 16,384,000 | 32,768,000 |
| 32,000 | 1,024 | `32,000 × 1,024` | 32,768,000 | 65,536,000 |
| 32,000 | 4,096 | `32,000 × 4,096` | 131,072,000 | 262,144,000 |
| 128,000 | 512 | `128,000 × 512` | 65,536,000 | 131,072,000 |
| 128,000 | 1,024 | `128,000 × 1,024` | 131,072,000 | 262,144,000 |
| 128,000 | 4,096 | `128,000 × 4,096` | 524,288,000 | 1,048,576,000 |

表中仅计算 Embedding 和无偏置 LM Head 的权重参数。

词表大小的取舍体现在序列长度、参数量和低频 Token 的训练上。

- **词表太小：** 文本被拆得过于零碎，序列长度增加，Attention 的计算开销增大。
- **词表太大：** Embedding 和 LM Head 的参数量增加，部分低频 Token 可能得不到充分训练。
- **词表适中：** 平衡模型参数量、序列长度和训练效率。

这里的参数仅用于演示，不限定 MiniMind 的具体版本配置。

### MiniMind 为什么选择 6,400？

官方 README 列出的词表大小如下。不同项目对词表大小的统计口径可能不同，表中保留 README 的数值。 [MiniMind README 的 Tokenizer 对比](https://github.com/jingyaogong/minimind#ⅰ-tokenizer)

| 分词器 | 词表大小 |
| --- | ---: |
| MiniMind | 6,400 |
| Mistral | 32,000 |
| Yi | 64,000 |
| Llama 3 | 128,000 |
| ChatGLM | 151,329 |
| Qwen2 | 151,643 |

MiniMind-3 主线的默认配置为 `vocab_size=6400`、`hidden_size=768` 和 `tie_word_embeddings=True`。其无偏置 LM Head 与 Embedding 共用一个权重矩阵。上一小节使用的隐藏宽度 512 是参数量示例。 [MiniMind 模型默认配置](https://github.com/jingyaogong/minimind/blob/master/model/model_minimind.py#L8-L28) · [权重共享实现](https://github.com/jingyaogong/minimind/blob/master/model/model_minimind.py#L221-L234)

设批量大小为 $B$，序列长度为 $T$。在对所有位置计算 logits 时，形状变化如下：

| 阶段 | 张量形状 | 运算 |
| --- | --- | --- |
| 输入 Token IDs | `[B, T]` | 每个位置保存一个整数 ID |
| Embedding | `[B, T, 768]` | 用 ID 从权重矩阵 $W_E$ 中取行 |
| Transformer Blocks | `[B, T, 768]` | 保持序列长度与隐藏宽度 |
| LM Head logits | `[B, T, 6400]` | 用 $W_E^\top$ 对词表中的每个词元打分 |

$W_E$ 的存储形状为 $(6400,768)$。做输出投影时使用其转置 $W_E^\top$，共享时只存一份参数：

$$
P_{\text{shared}}=VH=6400\times768=4{,}915{,}200
$$

![[99-附件/1-D2l/BPE 算法讲解/minimind-vocab-budget.svg]]

| 词表大小 $V$ | 固定 $H=768$ 时的共享权重参数量 |
| ---: | ---: |
| 6,400 | 4,915,200 |
| 32,000 | 24,576,000 |
| 128,000 | 98,304,000 |

如果换成 128,000 的词表，共享的输入输出权重单独就要约 98.3M 参数，超过 MiniMind-3 Dense 约 64M 的总参数量。增大 $V$ 也会增加 LM Head 对每个输出位置的打分开销。6,400 是在小模型参数预算下做出的工程取舍。 [MiniMind README 的设计说明与模型参数](https://github.com/jingyaogong/minimind#-数据介绍)

小词表的代价是同一文本可能需要更多词元。例如，「中华人民共和国成立了」可能按 `中华 / 人民 / 共和 / 国 / 成立了` 拆成 5 个，也可能按 `中华人民共和国 / 成立 / 了` 拆成 3 个。两种切分用于说明取舍，MiniMind 主线分词器对这句话的实测结果是 9 个词元。序列变长会增加注意力处理量，使固定词元窗口能容纳的原始文本减少。生成同样长度的文字时也可能需要更多步，每一步的词表打分则较省。

## 10. MiniMind 的特殊 Token

### 10.1 用固定词元表达消息结构

原始对话由普通文本组成，分词器可以用预先分配 ID 的结构标记标出消息从哪里开始和结束。MiniMind 的核心特殊 Token 如下。 [MiniMind tokenizer_config.json](https://github.com/jingyaogong/minimind/blob/master/model/tokenizer_config.json)

| Token | ID | 用途 |
| --- | ---: | --- |
| `<\|endoftext\|>` | 0 | `tokenizer_config.json` 中的 PAD，也是该配置中的 UNK 标记 |
| `<\|im_start\|>` | 1 | BOS，标识消息开始 |
| `<\|im_end\|>` | 2 | EOS，标识消息结束。生成器可用这个 ID 判断当前序列何时结束 |

#### 分词器怎样识别特殊 Token？

MiniMind 的分词器会先在输入中做**字符串匹配**，找出已注册到 `added_tokens` 的标记。匹配到的片段直接取对应 ID，其余文本再经过 ByteLevel 预分词、字节映射和 BPE 合并。最后按原文顺序拼接所有 ID。

以 `A<|im_start|>B` 为例，`<|im_start|>` 的配置中，`normalized=false` 表示在原文上匹配，`single_word=false` 允许标记紧挨其他字符。即使两边没有空格，它也会被识别为一个词元。 [MiniMind 分词器配置](https://github.com/jingyaogong/minimind/blob/master/model/tokenizer.json)

用官方 `tokenizer.json` 和 `tokenizers 0.22.2` 编码同一段文本，保留词表和合并规则，只改变是否加载 `added_tokens`，结果如下。

```text
加载 added_tokens
["A", "<|im_start|>", "B"] → [68, 1, 69]

在测试副本中清空 added_tokens
["A", "<", "|", "im", "_", "st", "art", "|", ">", "B"]
→ [68, 63, 127, 467, 98, 432, 913, 127, 65, 69]
```

**编码时能否整体匹配**和**解码时是否跳过**是两个问题。`<tool_call>` 也注册在 `added_tokens` 中，所以 `A<tool_call>B` 编码为 `[68, 21, 69]`。它的 `special=false`，因此解码时即使指定 `skip_special_tokens=True` 也会保留它。

基础字节覆盖齐全时，普通合法 UTF-8 文本可用字节符号编码。发布的 `tokenizer.json` 中 BPE 模型的 `unk_token` 为 `null`，配置里的 UNK 标记属于上层设置。 [MiniMind tokenizer.json](https://github.com/jingyaogong/minimind/blob/master/model/tokenizer.json)

### 10.2 Padding、注意力掩码与损失

把长度分别为 4、3、5 的三个序列放入同一批次，先右侧填入 PAD（ID 0），再构造注意力掩码。

![[99-附件/1-D2l/BPE 算法讲解/minimind-padding-mask.svg]]

```python
input_ids = [
    [12, 35, 68, 2, 0],
    [53, 76, 2, 0, 0],
    [89, 22, 56, 71, 2],
]
attention_mask = [
    [1, 1, 1, 1, 0],
    [1, 1, 1, 0, 0],
    [1, 1, 1, 1, 1],
]
```

两者的形状都是 `[3, 5]`。注意力掩码的 0 对应 PAD 所在的键位置，EOS 是有效词元。训练时若要让填充位置不计入损失，可把对应的 `labels` 设为 `-100`，由交叉熵的 `ignore_index=-100` 跳过。注意力掩码和损失掩码分别用于前向注意力和监督计算。 [MiniMind 交叉熵实现](https://github.com/jingyaogong/minimind/blob/master/model/model_minimind.py#L231-L238)

### 10.3 多轮对话如何进入模型

聊天模板把每条消息的角色和内容串起来，并在新回复开始处提供生成前缀。下面是简化示意，便于看清消息边界和角色：

```text
<|im_start|>system
你是一个有帮助的 AI 助手。<|im_end|>
<|im_start|>user
你叫什么名字？<|im_end|>
<|im_start|>assistant
我叫 MiniMind。<|im_end|>
<|im_start|>user
你能做什么？<|im_end|>
<|im_start|>assistant
```

最后一行打开了待生成的助手消息。Transformer 接收的是整个序列的 ID 和对应的向量，角色标记的含义来自训练数据中的用法。实际提示词由项目配置中的 `chat_template` 决定，生成前缀还可以包含思考标记。 [MiniMind 聊天模板配置](https://github.com/jingyaogong/minimind/blob/master/model/tokenizer_config.json)

### 10.4 36 个预置位置及其解码行为

训练脚本把 36 个位置用于基础控制、多模态、工具、推理和未来扩展。下表列出代表标记。 [MiniMind 训练脚本的预置词元列表](https://github.com/jingyaogong/minimind/blob/master/trainer/train_tokenizer.py#L45-L65)

| 类别 | 代表 Token | 用途 |
| --- | --- | --- |
| 对话 | `<\|im_start\|>` | 标记消息开始 |
| 视觉 | `<\|image_pad\|>` | 图像占位 |
| 音频 | `<\|audio_pad\|>` | 音频占位 |
| 工具调用 | `<tool_call>` | 标记工具调用及参数 |
| 工具返回 | `<tool_response>` | 标记工具结果 |
| 推理 | `<think>` | 标记思考内容 |
| 预留 | `<\|buffer1\|>` | 给未来功能保留词表位置 |

```text
<think>
1+1 是两个单位相加。
因此结果应该为 2。
</think>
答案是 2。
```

```text
<tool_call>
{"name": "get_weather", "arguments": {"city": "武汉"}}
</tool_call>
```

工具标记由外部程序解析并结合参数执行。标记只提供结构，得到对应能力还要有合适的训练数据、模型结构或外部程序。

训练后，脚本把工具、思考及预留标记的 `special` 标志设为 `False`。它们仍有固定 ID，`skip_special_tokens=True` 解码时会保留它们。实测 `<tool_call>` 编码为 `[21]`，跳过特殊词元时仍会输出 `<tool_call>`。作为对照，`<|im_start|>` 编码为 `[1]`，在同一设置下会被跳过。 [MiniMind 训练脚本的解码标志设置](https://github.com/jingyaogong/minimind/blob/master/trainer/train_tokenizer.py#L73-L92)

## 11. 6,400 个 Token 如何组成？

ByteLevel 提供 256 个基础字节符号，训练脚本再分配 36 个预置词元位置。语料足够且达到目标词表大小时：

$$
\begin{aligned}
V_{\text{初始}} &= 256 + 36 = 292,\\
V_{\text{合并新增}} &= 6400 - 292 = 6108.
\end{aligned}
$$

![[99-附件/1-D2l/BPE 算法讲解/minimind-vocab-build.svg]]

这里的 36 是预置位置总数。官方发布文件实际包含 6,400 个词表条目、6,108 条合并规则和 36 个 added tokens，其中 21 个最终保留 `special: true`。 [MiniMind tokenizer.json](https://github.com/jingyaogong/minimind/blob/master/model/tokenizer.json)

## 12. 分词器全流程与总结

```text
训练：原始语料 → ByteLevel 预分词与字节映射 → 从基础符号与预置词元出发学习 BPE 合并
产出：Vocabulary + Merges + 分词器配置

使用：原始文本／模板整理后的多轮对话 → 匹配 added_tokens
      命中的标记直接取 ID，其余文本经过 ByteLevel 和 BPE 编码 → 按原顺序拼接 Token IDs
模型：Token IDs → Embedding → Transformer → LM Head → 生成新的 Token IDs
解码：Token IDs → 查词表中的符号 → 还原字节与 UTF-8 文本
```

| 概念         | 作用                    |
| ---------- | --------------------- |
| BPE        | 通过频率统计，不断合并相邻 Token   |
| Vocabulary | 保存 Token 与数字 ID 的映射   |
| Merges     | 保存 Token 的合并规则及优先级    |
| Encode     | 将文本转换成 Token IDs      |
| Decode     | 将 Token IDs 还原成文本     |
| Embedding  | 将离散的 Token ID 转换成连续向量 |

**BPE 解决的是如何切分文本的问题，Embedding 解决的是如何用向量表示 Token 的问题，Transformer 解决的是如何学习 Token 之间的关系的问题。**

## 主动回忆题

1. **BPE 训练每轮怎样选相邻对？用正文的四条规则编码 `lowest` 会得到什么？**

   > [!note]- 答案
   > 统计当前语料中相邻对的出现次数，按词频加权，优先合并频次最高的一对。编码时按已学习的优先级合并。前三条把 `l o w e s t` 变成 `lo w e s t`、`low e s t` 和 `lowe s t`，最后一条 `(lowe, r)` 无法应用。查词表得到 `[9, 5, 6]`。

2. **UTF-8、ByteLevel 和 BPE 分别做什么？`Ġworld` 解码后为什么带空格？**

   > [!note]- 答案
   > UTF-8 把 Unicode 文本编码为字节。ByteLevel 划分预分词片段，并把各字节可逆映射到符号。BPE 只在片段内部按已学习的规则合并。`Ġ` 对应空格字节 32，所以 `Ġworld` 解码为 ` world`。

3. **MiniMind 的 6,400 个词元怎样组成？固定隐藏宽度 768 时，共享的输入输出权重有多少参数？**

   > [!note]- 答案
   > 初始词表有 256 个字节符号与 36 个预置词元，共 292 个，达到目标大小时新增 6,108 个合并词元。共享权重参数量为 $6400\times768=4{,}915{,}200$。扩大词表会增加这部分参数和 LM Head 每个位置的打分量，同时可能缩短同一文本的词元序列。

4. **MiniMind 的 BOS、EOS 和 PAD 的 ID 分别是什么？右侧 padding 后，该怎么处理注意力和训练损失？**

   > [!note]- 答案
   > BOS 是 1，EOS 是 2，PAD 是 0。注意力掩码在 PAD 对应的键位置置 0，EOS 仍为有效位置。若不计填充位置的训练损失，则把对应的标签置为 `-100`，交给交叉熵的 `ignore_index=-100` 处理。

5. **多轮对话如何用特殊词元标出边界？为什么 `skip_special_tokens=True` 仍会保留 `<tool_call>`？**

   > [!note]- 答案
   > 聊天模板用 `<|im_start|>` 开始一条消息，写入角色和内容，再用 `<|im_end|>` 结束。待生成的回复从助手消息前缀继续。`<tool_call>` 仍是有固定 ID 的预置词元，脚本将它的 `special` 标志设为 `False`，所以跳过特殊词元时会保留它。
