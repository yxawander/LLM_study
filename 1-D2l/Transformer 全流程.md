# Transformer 全流程

你现在需要建立的是一个 **Transformer 的全局知识框架**，把 Tokenizer、Embedding、位置编码、多头注意力、FFN、残差连接、归一化、LM Head、损失函数、自回归生成和 KV Cache 全部串起来，而不是孤立地记忆每一个模块。

下面以现代 GPT、LLaMA 一类的 **Decoder-only Transformer** 为例，统一讲解训练和推理过程，同时标注每一步的张量维度。

## 一、Transformer 全局架构

![Decoder-only Transformer 全局架构|380](../99-附件/1-D2l/Transformer%20全流程/transformer-overview.svg)

**训练和推理使用的是同一个模型架构，主要区别是数据如何输入、输出如何使用，以及是否更新参数。**

为了方便理解，假设我们有一个小型大语言模型：

| 符号 | 含义 | 假设数值 |
|--------|--------|--------|
| B | Batch Size | 2 |
| T | 序列长度 | 4 |
| d | 隐藏维度 | 512 |
| H | 注意力头数 | 8 |
| dₕ | 单个注意力头维度 | 64 |
| d\_ff | FFN 中间维度 | 2048 |
| L | Transformer 层数 | 6 |
| V | 词表大小 | 32000 |

后续所有步骤都使用这套参数。

## 二、Transformer 的训练全流程

假设训练语料中有一句话：

`我 喜欢 学习 人工智能 。`

为了方便说明，假设每个词恰好对应一个 Token。

### 1. Tokenizer：文本转 Token ID

将文本通过分词器转换为整数编号。

![分词示例：我 101、喜欢 205、学习 318、人工智能 426、。12|560](../99-附件/1-D2l/Transformer%20全流程/tokenizer.svg)

然后构造训练输入和标签，标签相对于输入向左移动一个位置。

| 位置 | 输入 X | 标签 Y |
|--------|--------|--------|
| 1 | 我 | 喜欢 |
| 2 | 喜欢 | 学习 |
| 3 | 学习 | 人工智能 |
| 4 | 人工智能 | 。 |

输入和标签的维度都是：

$$
X,Y\in\mathbb{R}^{B\times T}
$$

实际上存储的是整数类型的 Token ID。

```python
x.shape  # (2, 4)
y.shape  # (2, 4)
```

这一步就确定了 GPT 的训练目标：**根据前面的 Token，预测下一个 Token。**

### 2. Embedding：Token ID 转向量

模型内部有一个可训练的词嵌入矩阵：

$$
E\in\mathbb{R}^{V\times d}
$$

即：

$$
E:(32000,512)
$$

根据 Token ID 查表，获得对应的 512 维向量。

维度变化：

$$
(B,T)\rightarrow(B,T,d)
$$

```python
x = embedding(x)

x.shape  # (2, 4, 512)
```

至此，离散的整数编号已经转换为可以参与神经网络计算的连续向量。

### 3. 进入 Transformer Block

模型中有 6 个 Transformer Block，每层的结构相同，但参数通常不同。

每个 Block 包含两个核心模块：

- Attention：负责不同 Token 之间的信息交互。
- FFN：负责每个 Token 内部的特征变换。

下面详细拆解其中一层。

#### 3.1 RMSNorm

首先进行归一化，使特征的数值尺度更加稳定。

```python
h = rms_norm(x)

h.shape  # (2, 4, 512)
```

归一化不会改变张量的维度。

#### 3.2 计算 Q、K、V

通过三个可学习的权重矩阵进行线性变换：

$$
Q=hW_Q
$$

$$
K=hW_K
$$

$$
V=hW_V
$$

假设采用标准多头注意力 MHA：

$$
W_Q,W_K,W_V\in\mathbb{R}^{512\times512}
$$

可以直观地理解为：

| 向量 | 作用 |
|--------|--------|
| Q（Query） | 我需要什么信息 |
| K（Key） | 我可以被怎样匹配 |
| V（Value） | 我实际提供什么信息 |

**KV Cache 中缓存的 K 和 V，就是从这一步产生的。**

#### 3.3 拆分多头

将 512 维拆成 8 个注意力头，每个头 64 维。

$$
d_h=\frac{512}{8}=64
$$

```python
q = q.view(B, T, H, d_h).transpose(1, 2)
k = k.view(B, T, H, d_h).transpose(1, 2)
v = v.view(B, T, H, d_h).transpose(1, 2)
```

维度变化：

$$
(B,T,d)\rightarrow(B,H,T,d_h)
$$

```python
q.shape  # (2, 8, 4, 64)
k.shape  # (2, 8, 4, 64)
v.shape  # (2, 8, 4, 64)
```

不同的注意力头可以学习不同类型的关联。

#### 3.4 RoPE 旋转位置编码

对 Q 和 K 施加旋转位置编码：

$$
Q'=\operatorname{RoPE}(Q)
$$

$$
K'=\operatorname{RoPE}(K)
$$

```python
q = apply_rope(q)
k = apply_rope(k)
```

维度不变，仍然是：

```python
# (2, 8, 4, 64)
```

作用是让后续 Q 和 K 的点积能够体现相对位置信息。

注意：现代 RoPE 架构中，通常不需要在 Embedding 上直接加绝对位置向量，而是在 Attention 中对 Q、K 进行旋转。

#### 3.5 计算注意力分数

$$
S=\frac{QK^\top}{\sqrt{d_h}}
$$

维度变化：

$$
(B,H,T,d_h)\times(B,H,d_h,T)
$$

$$
\longrightarrow(B,H,T,T)
$$

```python
scores = q @ k.transpose(-2, -1)
scores = scores / math.sqrt(d_h)

scores.shape  # (2, 8, 4, 4)
```

每一个注意力头内部，都产生一个 $4\times4$ 的注意力分数矩阵。

#### 3.6 Causal Mask（因果掩码）

GPT 不能看到未来的 Token，否则训练时就相当于提前知道了答案。

![因果掩码：下三角含对角线允许关注，右上角禁止关注|520](../99-附件/1-D2l/Transformer%20全流程/causal-mask.svg)

图中的 ✓ 表示允许关注。在加性掩码中，这些位置给原分数加 $0$。禁止关注的位置加 $-\infty$，经过 Softmax 后权重为 $0$。

这样就保证了：

第一个 Token 只能看到自己，第二个 Token 只能看到前两个，第四个 Token 可以看到前四个。

这也是为什么 **训练可以一次性并行处理整个序列，同时保证自回归性质**。

#### 3.7 Softmax × V

先将注意力分数转换为权重：

$$
A=\operatorname{Softmax}(S+M)
$$

然后根据权重对 V 加权求和：

$$
O=AV
$$

维度变化：

$$
(B,H,T,T)\times(B,H,T,d_h)
$$

$$
\longrightarrow(B,H,T,d_h)
$$

例如某个头中，“学习”的注意力权重为：

![“学习”的注意力权重：我 10%、喜欢 60%、学习 30%、人工智能 0%|560](../99-附件/1-D2l/Transformer%20全流程/attention-weights.svg)

$$
o_3=0.1v_1+0.6v_2+0.3v_3
$$

这样，“学习”就融合了前面 Token 的信息，不再只是一个孤立的词向量。

#### 3.8 多头拼接和输出投影

将 8 个注意力头重新拼接，并乘以输出权重矩阵 $W_O$。

$$
O_{\text{attn}}=\operatorname{Concat}(O_1,\ldots,O_8)W_O
$$

维度变化：

$$
(2,8,4,64)\rightarrow(2,4,512)
$$

然后执行残差连接：

$$
x=x+O_{\text{attn}}
$$

至此，Attention 模块结束。

#### 3.9 FFN 前馈神经网络

再次进行 RMSNorm，然后进入 FFN。

以 SwiGLU 为例：

$$
h=\operatorname{RMSNorm}(x)
$$

$$
G=\operatorname{SiLU}(hW_g)
$$

$$
U=hW_u
$$

$$
F=(G\odot U)W_d
$$

![SwiGLU 的 Gate、Up 和 Down 投影及张量维度|460](../99-附件/1-D2l/Transformer%20全流程/swiglu.svg)

FFN 的维度整体变化为：

$$
512\rightarrow2048\rightarrow512
$$

最后再进行一次残差连接：

$$
x=x+F
$$

**Attention 在 Token 之间交换信息，FFN 在单个 Token 内部加工信息。**

### 4. 重复 L 层 Transformer Block

上面整个 Block 的流程可以用下面的伪代码概括：

```python
def transformer_block(x):
    x = x + attention(norm1(x))
    x = x + ffn(norm2(x))
    return x
```

整个 Transformer 则是：

```python
x = embedding(input_ids)

for block in blocks:
    x = block(x)

x = final_norm(x)
```

每一层的输入和输出维度都是：

$$
(B,T,d)
$$

虽然维度没有变化，但每个 Token 向量中包含的上下文信息和特征表示不断被更新。

### 5. LM Head：将隐藏向量转换成 Logits

经过 6 层 Transformer 后得到：

$$
H_{\text{final}}\in\mathbb{R}^{B\times T\times d}
$$

但 512 维隐藏向量还不能直接表示下一个 Token 是什么。

因此需要一个线性投影：

$$
Z=H_{\text{final}}W_{\text{lm}}
$$

其中：

$$
W_{\text{lm}}\in\mathbb{R}^{d\times V}
$$

维度变化：

$$
(2,4,512)\rightarrow(2,4,32000)
$$

有些模型会让 LM Head 和 Embedding 共享权重，此时：

$$
Z=H_{\text{final}}E^\top
$$

![LM Head 将每个位置的 512 维隐藏向量投影为 32000 个词表 logits|600](../99-附件/1-D2l/Transformer%20全流程/lm-head-projection.svg)

每一个位置都会输出 32000 个分数，对应词表中的所有 Token。

### 6. 计算交叉熵损失

通过 Softmax，可以得到每个 Token 的预测概率：

$$
P=\operatorname{Softmax}(Z)
$$

假设模型对正确标签的预测概率如下：

| 已看到的内容 | 正确标签 | 正确标签概率 |
|--------|--------|--------|
| 我 | 喜欢 | 0.8 |
| 我喜欢 | 学习 | 0.6 |
| 我喜欢学习 | 人工智能 | 0.5 |
| 我喜欢学习人工智能 | 。 | 0.9 |

交叉熵损失就是正确 Token 概率的负对数：

$$
\mathcal{L}=-\frac{1}{T}\sum_{t=1}^{T}\log P_t(y_t)
$$

**正确 Token 的预测概率与损失**

![正确 Token 的预测概率为 60% 时，单个 Token 的损失是 0.5108|560](../99-附件/1-D2l/Transformer%20全流程/cross-entropy.svg)

表中列出几个代表值。例如，正确 Token 的预测概率从 0.50 升至 0.60 时，单个 Token 的损失从 0.6931 降至 0.5108。

| 正确 Token 的预测概率 | 单个 Token 的损失 $-\ln(p)$ |
| --- | --- |
| 1% | 4.6052 |
| 10% | 2.3026 |
| 50% | 0.6931 |
| 60% | 0.5108 |
| 90% | 0.1054 |
| 100% | 0.0000 |

正确答案的预测概率越高，损失就越小。

PyTorch 中一般直接把 Logits 交给交叉熵函数，无须提前手动执行 Softmax。

```python
loss = F.cross_entropy(
    logits.reshape(-1, vocab_size),
    targets.reshape(-1)
)
```

### 7. 反向传播和参数更新

```python
optimizer.zero_grad()
loss.backward()
optimizer.step()
```

通过反向传播计算各个可训练参数的梯度，然后由优化器更新参数。

被训练的参数包括 Embedding、QKV 投影矩阵、Attention 输出投影矩阵、FFN 权重、归一化参数和 LM Head 等。

经过大量这样的训练，模型就逐渐学会了预测下一个 Token。

至此，一次完整的训练迭代结束。

---

## 三、Transformer 的推理全流程

推理阶段又分为两个重要阶段：

- **Prefill（预填充阶段）**：一次性处理用户输入的所有 Token。
- **Decode（解码阶段）**：自回归地逐个生成新的 Token。

假设用户输入：

`我 喜欢 学习`

为了方便理解，推理时令 Batch Size = 1。

### 1. Prefill 阶段

将三个 Token 一次性输入模型。

```mermaid
flowchart TD
    P["我 · 喜欢 · 学习"] --> E["Embedding (1, 3, 512)"]
    E --> B["6 层 Transformer Block"]
    B -.-> C["将每一层的 K、V 存入 KV Cache"]
    B --> H1["h₁ · 512 维 · 本轮采样不使用"]
    B --> H2["h₂ · 512 维 · 本轮采样不使用"]
    B --> H3["h₃ · 512 维 · 保留"]
    H3 --> LM["LM Head + Softmax + 采样<br/>512 维 → 32000 个分数 → 1 个 Token"]
    LM --> O["生成：人工智能"]
```

和训练阶段不同，推理只需要最后一个位置的隐藏状态。

```python
h = transformer(input_ids)

h.shape  # (1, 3, 512)

last_h = h[:, -1, :]

last_h.shape  # (1, 512)

logits = lm_head(last_h)

logits.shape  # (1, 32000)
```

为什么？

因为训练时每个位置都是用来预测下一个 Token 的。

| 隐藏状态 | 已经看到的内容 | 预测目标 |
|--------|--------|--------|
| h₁ | 我 | 第二个 Token |
| h₂ | 我喜欢 | 第三个 Token |
| h₃ | 我喜欢学习 | 第四个 Token |

现在前三个 Token 已经存在，我们只需要第四个，因此只需要使用 $h_3$。

### 2. 采样生成下一个 Token

假设 LM Head 输出的概率分布为：

![人工智能 60%、知识 20%、数学 10%、英语 7%、其他 3%|560](../99-附件/1-D2l/Transformer%20全流程/sampling-probabilities.svg)

实际生成时，可以通过 Temperature、Top-K、Top-P 等方式调整采样策略，也可以直接选择概率最大的 Token。

假设最终选中了“人工智能”。

那么当前序列就变成了：

`我 喜欢 学习 人工智能`

接下来需要预测第五个 Token，这就进入了 Decode 阶段。

### 3. Decode 阶段（不使用 KV Cache）

如果没有 KV Cache，每次都需要将完整序列重新输入模型。

| 前向传播 | 本轮需要重新计算的 Token |
| --- | --- |
| 第 1 次 · 3 个 Token | 🟦 我　🟦 喜欢　🟦 学习 |
| 第 2 次 · 4 个 Token | 🟦 我　🟦 喜欢　🟦 学习　🟦 人工智能 |
| 第 3 次 · 5 个 Token | 🟦 我　🟦 喜欢　🟦 学习　🟦 人工智能　🟦 。 |

蓝色表示本轮需要重新计算的 Token。

第一次计算 3 个 Token，第二次计算 4 个 Token，第三次计算 5 个 Token。

之前的 Token 被不断重复计算，包括：

- Q、K、V 线性投影。
- Attention 注意力计算。
- FFN 特征变换。
- 归一化和残差连接。

这是大量的重复计算，因此引入 KV Cache。

### 4. Decode 阶段（使用 KV Cache）

由于因果掩码的存在，后面新增的 Token 不会改变前面 Token 的隐藏状态。

因此，之前计算出来的 K、V 可以直接复用。

| 阶段 | 复用 KV Cache | 新计算 |
| --- | --- | --- |
| Prefill · 计算 3 个 Token | — | 我　喜欢　学习 |
| Decode 第 1 步 · 只计算 1 个新 Token | 我　喜欢　学习 | 人工智能 |
| Decode 第 2 步 · 只计算 1 个新 Token | 我　喜欢　学习　人工智能 | 。 |

现在详细看一下生成“人工智能”之后，下一次前向传播是如何进行的。

#### 4.1 只输入最新的 Token

```python
input_ids = [426]  # 人工智能

x = embedding(input_ids)

x.shape  # (1, 1, 512)
```

注意，此时序列输入长度是 1，而不是 4。

#### 4.2 计算新 Token 的 Q、K、V

在当前 Transformer Block 中：

$$
q_4=x_4W_Q
$$

$$
k_4=x_4W_K
$$

$$
v_4=x_4W_V
$$

经过多头拆分，并对 Q、K 使用正确位置的 RoPE 后：

```python
q_new.shape  # (1, 8, 1, 64)
k_new.shape  # (1, 8, 1, 64)
v_new.shape  # (1, 8, 1, 64)
```

#### 4.3 取出之前缓存的 K、V

之前的 Prefill 阶段已经保存了前三个 Token 的 K、V。

```python
k_cache.shape  # (1, 8, 3, 64)
v_cache.shape  # (1, 8, 3, 64)
```

将新计算的 K、V 拼接进去：

```python
k_cache = torch.cat([k_cache, k_new], dim=2)
v_cache = torch.cat([v_cache, v_new], dim=2)
```

现在：

```python
k_cache.shape  # (1, 8, 4, 64)
v_cache.shape  # (1, 8, 4, 64)
```

#### 4.4 只计算最新一行 Attention

$$
A_4=\operatorname{Softmax}
\left(\frac{q_4K_{\text{cache}}^\top}{\sqrt{d_h}}\right)
$$

$$
o_4=A_4V_{\text{cache}}
$$

这就是 KV Cache 最核心的地方。

**序列长度与每个注意力头的打分量**

![4 个 Token 时，无 KV Cache 的稠密矩阵有 16 个元素，有 KV Cache 的本轮查询有 4 个元素|600](../99-附件/1-D2l/Transformer%20全流程/kv-cache-attention.svg)

当前总序列长度由 2 增到 9 时，无缓存的完整前向会为每个注意力头形成 $T\times T$ 的稠密打分矩阵。单步缓存解码只对最新 Query 打分，每头得到 $1\times T$ 个元素。

| Tokens | 无 KV Cache，稠密矩阵 $T^2$ | 有 KV Cache，本轮最新一行 $T$ |
| --- | --- | --- |
| 2 | 4 | 2 |
| 3 | 9 | 3 |
| 4 | 16 | 4 |
| 5 | 25 | 5 |
| 6 | 36 | 6 |
| 7 | 49 | 7 |
| 8 | 64 | 8 |
| 9 | 81 | 9 |

蓝色表示本轮参与计算的有效注意力位置。灰色历史行无需重新计算，缓存的是 K、V，而不是这些注意力分数。

维度变化：

$$
\underbrace{(1,8,1,64)}_{Q}
\times
\underbrace{(1,8,64,4)}_{K^\top}
$$

$$
=\underbrace{(1,8,1,4)}_{\text{Attention Scores}}
$$

再乘以 V：

$$
(1,8,1,4)\times(1,8,4,64)
$$

$$
=(1,8,1,64)
$$

拼接多头、输出投影之后：

```python
output.shape  # (1, 1, 512)
```

#### 4.5 经过 FFN 和剩余 Transformer Block

最新 Token 继续经过残差连接、FFN，然后进入下一层 Transformer Block。

每一层都有自己独立的 KV Cache。

**Transformer Block 各层独立的缓存**

| Transformer Block | K Cache | V Cache |
| --- | --- | --- |
| 第 1 层 | $K^{(1)}$，$1\times 8\times 4\times 64$ | $V^{(1)}$，$1\times 8\times 4\times 64$ |
| 第 2 层 | $K^{(2)}$，$1\times 8\times 4\times 64$ | $V^{(2)}$，$1\times 8\times 4\times 64$ |
| 第 3 层 | $K^{(3)}$，$1\times 8\times 4\times 64$ | $V^{(3)}$，$1\times 8\times 4\times 64$ |
| 第 4 层 | $K^{(4)}$，$1\times 8\times 4\times 64$ | $V^{(4)}$，$1\times 8\times 4\times 64$ |
| 第 5 层 | $K^{(5)}$，$1\times 8\times 4\times 64$ | $V^{(5)}$，$1\times 8\times 4\times 64$ |
| 第 6 层 | $K^{(6)}$，$1\times 8\times 4\times 64$ | $V^{(6)}$，$1\times 8\times 4\times 64$ |

整个过程只对最新 Token 进行完整的 Transformer 计算。

最后得到：

```python
h.shape       # (1, 1, 512)
logits.shape  # (1, 1, 32000)
```

然后采样得到下一个 Token，例如“。”。

#### 4.6 重复生成

把新生成的“。”作为下一次的输入，同时保留已经更新的 KV Cache。

不断重复这个过程，直到生成 EOS（结束符）、达到最大生成长度或其他停止条件。

## 四、训练与推理的代码对比

### 训练阶段

```python
for input_ids, targets in dataloader:

    # 输入整个序列
    # (B, T)

    logits = model(input_ids)

    # (B, T, V)

    loss = F.cross_entropy(
        logits.reshape(-1, vocab_size),
        targets.reshape(-1)
    )

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```

### 推理阶段

```python
with torch.no_grad():

    # 1. Prefill：输入完整提示词
    logits, kv_cache = model(
        input_ids,
        use_cache=True
    )

    # 2. 自回归生成
    while True:

        # 取最后一个位置并采样
        next_token = sample(logits[:, -1, :])

        if next_token.item() == eos_token_id:
            break

        # 保存生成结果
        generated.append(next_token)

        # 只输入最新 Token
        logits, kv_cache = model(
            next_token.reshape(1, 1),
            past_key_values=kv_cache,
            use_cache=True
        )
```

这里是用于理解原理的伪代码，并非某个具体框架的完整接口实现；同时假设单样本推理。

## 五、训练和推理的核心区别

| 对比项 | 训练 | 推理 |
|--------|--------|--------|
| 输入 | 完整训练序列 | Prompt + 已生成 Token |
| 正确答案 | 已知 | 未知 |
| 参数 | 更新 | 固定 |
| Transformer 架构 | 相同 | 相同 |
| Causal Mask | 使用 | 保证因果约束 |
| Token 处理 | 并行 | Prefill 并行、Decode 串行 |
| LM Head | 所有训练位置 | 最后一个位置即可 |
| 输出用途 | 计算 Loss | 采样生成 Token |
| 反向传播 | 有 | 无 |
| KV Cache | 常规训练不使用 | 通常使用 |
| 主要资源开销 | 激活值、梯度、优化器状态 | 模型权重、KV Cache 等 |

## 六、完整的维度变化汇总

这是你后面学习 MiniMind、阅读大模型源码时，可以反复查看的一张表。

| 操作 | 输出维度 |
|--------|--------|
| Tokenizer | `(B, T)` |
| Embedding | `(B, T, d)` |
| RMSNorm | `(B, T, d)` |
| QKV 投影 | `(B, T, d)` |
| 多头拆分 | `(B, H, T, dₕ)` |
| RoPE | `(B, H, T, dₕ)` |
| QKᵀ | `(B, H, T, T)` |
| Causal Mask | `(B, H, T, T)` |
| Softmax | `(B, H, T, T)` |
| Attention × V | `(B, H, T, dₕ)` |
| 多头拼接 | `(B, T, d)` |
| 输出投影 | `(B, T, d)` |
| 残差连接 | `(B, T, d)` |
| RMSNorm | `(B, T, d)` |
| FFN 升维 | `(B, T, d_ff)` |
| SwiGLU 门控 | `(B, T, d_ff)` |
| FFN 降维 | `(B, T, d)` |
| 残差连接 | `(B, T, d)` |
| 重复 L 层 | `(B, T, d)` |
| Final Norm | `(B, T, d)` |
| LM Head | `(B, T, V)` |
| 训练：Cross Entropy | 标量 |
| 推理：采样 | 新 Token ID |

这里采用的是标准 MHA、Pre-Norm、RoPE 和 SwiGLU 架构，没有引入 GQA、MLA、MoE 等变体，以免影响你建立基本的全局框架。

## 七、最后记住这张知识地图

```mermaid
flowchart TD
    TOK["Tokenizer<br/>文本变成整数"] --> EMB["Embedding<br/>整数变成向量"]
    EMB --> ATTN["Attention<br/>Token 之间交换信息"]
    ATTN --> FFN["FFN<br/>Token 内部加工信息"]
    FFN --> LAYERS["重复 L 层<br/>不断提炼上下文特征"]
    LAYERS --> HEAD["LM Head<br/>隐藏向量变成词表预测分数"]
    HEAD --> TRAIN["训练 · 预测下一个词"]
    HEAD --> INFER["推理 · 预测下一个词"]
    TRAIN --> COMPARE["与正确答案比较"] --> UPDATE["反向传播更新参数"]
    INFER --> SAMPLE["采样得到新 Token"] --> CACHE["复用 KV Cache 继续生成"]
```

其实整个大语言模型最核心的思想就两句话：

**训练：不断练习预测下一个 Token，通过损失函数学习如何预测得更准确。**

**推理：利用已经学好的参数，不断预测下一个 Token，并将预测结果作为下一次的输入。**

而 Embedding、RoPE、Attention、FFN、SwiGLU、KV Cache 等技术，都是为了让这个预测过程更准确、更稳定或者更高效。

建议你把这一份作为总笔记。以后学习任何一个新模块，先想清楚它位于整个 Transformer 的哪个位置、输入输出维度是什么、解决了什么问题。这样就不会学到后面又忘了前面。

## 主动回忆题

1. 给定 `我 喜欢 学习 人工智能 。`，训练输入和标签分别是什么？哪个位置的输出负责预测“人工智能”？

   > [!note]- 答案
   > 输入是 `我 喜欢 学习 人工智能`，标签是 `喜欢 学习 人工智能 。`。标签对应输入的下一个 Token，所以第 3 个位置“学习”的输出负责预测“人工智能”。

2. 从形状为 `(2, 4, 512)` 的隐藏状态出发，Q、K、V 拆成多头后各是什么形状？RoPE 应用于哪些张量，注意力分数矩阵的形状是什么？

   > [!note]- 答案
   > Q、K、V 拆头后都是 `(2, 8, 4, 64)`，依次对应批大小、头数、序列长度和每头维度。RoPE 旋转 Q 和 K，V 保持原样。每个头的 4 个 Query 各与 4 个 Key 打分，分数矩阵的总形状是 `(2, 8, 4, 4)`。

3. 因果掩码怎样阻止“学习”关注“人工智能”？为什么有了因果掩码，训练仍能并行处理四个位置？

   > [!note]- 答案
   > “学习”位于第 3 个位置，“人工智能”位于第 4 个位置。Softmax 前对这一对的位置加上 $-\infty$，所以对应的注意力权重为 0。整个训练输入已知，四行分数可以一次算出，掩码再为每一行限制可见的 Key。

4. LM Head 怎样把隐藏向量映射为词表分数？训练时这些分数如何用于交叉熵，Prefill 时又为什么只需取最后一个位置的分数？

   > [!note]- 答案
   > LM Head 用形状为 `(512, 32000)` 的权重把每个 512 维隐藏向量投影成 32000 个词表 logits。训练时将所有位置的 logits 与各位置的下一 Token 标签对齐，计算正确目标的负对数概率并取平均。Prefill 中前三个 Token 已知，第 3 个位置的 logits 对应待生成的第 4 个 Token，因此只取这一个位置来采样。

5. 已缓存三个 Token 的 K、V 时，输入第四个 Token 后，每层的 K、V 缓存形状怎样变化？有缓存和无缓存时，每个注意力头的 $QK^\top$ 分别有多少个元素？

   > [!note]- 答案
   > 每层分别把新 Token 的 K、V 沿序列维追加到旧缓存，两个缓存都从 `(1, 8, 3, 64)` 变为 `(1, 8, 4, 64)`。有缓存时，每个头用 1 个新 Query 对 4 个 Key 打分，本轮得到 4 个元素。无缓存时，4 个 Query 与 4 个 Key 形成含 16 个元素的稠密矩阵，因果掩码保留其中 10 个有效位置。
