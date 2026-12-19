# FromNowOn

时空数据补全方向的学习记录：**手写模型 + 学习笔记 + 实验曲线**。

所有模型都是**从零手写**的——只用 `nn.Linear` / `nn.Sequential` 这类基础模块，不调现成的模型库。

---

## 目录结构

```
FromNowOn/
├── code/
│   ├── 01_mf_completion.py            低秩矩阵补全（矩阵分解 + 核范数松弛）
│   └── 手搓代码集/
│       ├── pytorch_practise.py        二分类 MLP（从零搭训练循环）
│       ├── multiclass.py              多分类 MLP
│       ├── vectorization.py           向量化 vs for 循环的速度对比
│       ├── AE.py                      自编码器（瓶颈维 = 数据秩）
│       ├── DAE.py                     降噪自编码器（滑窗 + 掩码，做补全）
│       ├── deepmatrixdegeneration.py  深度矩阵分解 DMF
│       ├── CNN/
│       │   ├── CNN.py                 基础 CNN（卷积 + 池化 + FC），MNIST 手写数字
│       │   ├── ResNet.py              标准 ResNet-18/34（BasicBlock + bottleneck）
│       │   ├── InceptionNet.py        多尺度并行 + 1×1 降维 + 通道拼接
│       │   └── MobileNet.py           depthwise 可分离卷积（groups 实现）
│       ├── RNN/
│       │   ├── RNN_full.py            教学版：12 句话的玩具语料，逐行讲解
│       │   ├── RNN_classes.py         MySimpleRNN / MyGRU / MyLSTM / MyStackGRUs / MyStackLSTMs
│       │   ├── RNN_testbench.py       语料 + 训练 + 采样 + 双向完形填空（MLM）+ record
│       │   ├── sentiment_classification.py  基于 StackedLSTMEncoder 的 5 类情感分类
│       │   ├── translation_model/      LSTM Encoder-Decoder 中英翻译（attention / beam search）
│       │   └── record/                每次训练的 config / summary / train_log / samples
│       ├── Transformer/
│       │   └── translation_model/      手写 Transformer 翻译（attention_classes / translation_model / plugins，进行中）
│       └── Data_Completion_and_Prediction_System/
│           ├── MCS.py                 模拟群智感知数据 + 稀疏采样
│           ├── DMF.py                 解方程补全（训练阶段）
│           ├── NAR.py                 逐区域非线性自回归预测
│           ├── SDAE.py                堆叠降噪自编码器（空间校准）
│           └── MainSystem.py          三阶段流水线串联
├── notes/                             学习笔记（原理 + 踩坑）
├── progress/                          进度记录
└── figures/                           自己跑出来的实验曲线
```

---

## 各模型的关键结果

| 文件 | 做了什么 | 结果 |
|---|---|---|
| `AE.py` | 60 维 → **2 维瓶颈** → 60 维 | 瓶颈 `z` 与两个真实因子的相关系数 **0.994 / 0.999**，测试重构误差 1.57e-4 |
| `DAE.py` | 10 区域 × 8 时刻，输入 160 维（值 + 掩码），瓶颈 16 | 缺失处 RMSE **0.260** vs 均值填充 **2.847**（约 11 倍） |
| `deepmatrixdegeneration.py` | `Z` 作为可训练参数，和网络权重一起优化 | 线性 `f` 缺失处 RMSE **0.0141**；非线性 `f` 0.4203；填 0 基线 1.4570 |
| `01_mf_completion.py` | 经典低秩补全，对比核范数松弛 | 见脚本输出 |
| `CNN/CNN.py` | 1 层卷积 + 池化 + FC，MNIST 手写数字（10 类） | **98.78%**，参数量 20 万 |
| `CNN/ResNet.py` | 标准 ResNet-18（4 个 stage，BasicBlock×8） | **99.07%**（第 3 轮），参数量 **1117 万** |
| `CNN/InceptionNet.py` | 4 分支并行 + 1×1 降维 + 两次池化 | **99.30%**，参数量 **100 万** |
| `CNN/MobileNet.py` | depthwise 可分离卷积，Fashion-MNIST | **90.22%**，参数量 **22.7 万** |
| `RNN/RNN_testbench.py` | char-level 中文语言模型（Tatoeba + 维基百科） | LSTM val_loss **5.2043**；StackGRU **4.7856**（词表 6957） |
| `RNN/RNN_testbench.py` | 双向 LSTM 完形填空（15% mask） | val_loss **4.3656**，被遮字符准确率 **28.16%** |
| `RNN/sentiment_classification.py` | 基于 StackedLSTMEncoder 的 5 类情感分类 | 手工标注小演示（每类 8 条） |

### CNN 部分值得记录的三件事

**① 池化方式决定了"要不要写死输入尺寸"**

| 方案 | 展平维度 | 要不要知道输入尺寸 | 代价 |
|---|---|---|---|
| `Conv → MaxPool → flatten` | `C × H/2 × W/2` | **要** | 换尺寸就得改 FC 层 |
| `Conv → AdaptiveAvgPool2d(1)` | `C` | **不用** | **丢掉位置信息** |

实测：在"亮块在哪"的玩具任务上，用 GAP 只有 **0.30**，用 MaxPool+flatten 能到 **1.00**。
**GAP 用"位置信息"换了"尺寸无关"** —— 所以 ResNet 敢用它（分类"图里有什么"），检测/分割不敢用。

**② 参数量大不等于效果好**

```
ResNet-18（1117 万参数） 在 MNIST 上：99.07%
基础 CNN（20 万参数）    在 MNIST 上：98.78%
```

**两者几乎一样。** MNIST 太简单，1100 万参数只会过拟合（第 5 轮掉到 97.81%）。
**这也是为什么后来的论文都用 CIFAR-10 / ImageNet 作基准。**

**③ ResNet 的坑几乎全是"形状能不能相加"**

残差相加要求**通道数相同 且 高宽相同**。于是：
- 池化必须放在**残差块外面**（否则 `x` 和 `F(x)` 尺寸不同）
- 通道变了要给 shortcut 加 **1×1 卷积投影**
- 降采样靠 **`stride=2`**，不是靠池化

### RNN 部分：从字符级语言模型，到双向掩码填空

`RNN_testbench.py` 是一个 char-level 中文语言模型（Embedding → RNN → Linear），
语料来自 Tatoeba + 中文维基百科（约 20.6 万句 / 378 万字符，词表 6957）。

| 模型 | 任务 | best val_loss | 备注 |
|---|---|---|---|
| `MyLSTM`（单向） | 语言模型（预测下一个字） | **5.2043** | 25 轮，best_epoch 20 |
| `MyStackGRUs`（3 层 GRU） | 语言模型 | **4.7856** | 25 轮，best_epoch 21 |
| `MyLSTM`（双向） | 完形填空（15% mask） | **4.3656** | 25 轮，best_epoch 24；被遮字符准确率 **28.16%** |

**关键观察：**

**① 单向才能采样，双向只能做完形填空**

双向模型的反向隐状态在时刻 t 已经看到了 t+1… 的输入（实测：改动未来 token，正向输出不变、反向输出变）。
训练时"偷看未来"——所以 val_loss 虚低；采样时没有未来可看，输出就全是重复字。
`main()` 用 `BIDIRECTIONAL` 开关分成两条路：单向 → 采样；双向 → 掩码填空（MLM）+ 填空示例。
MLM 的 28.16% 对照：均匀猜 0.014%，永远猜最常见字 3.46%。

**② 优化：长度分桶 + `.item()` 移出循环（约 2.2x）**

- 随机组 batch 时 T 由最长那句决定；按长度分桶后 T 中位 41 → 18
- 训练循环里每批两次 `.item()`（`loss.item()`、token_count）会强制 GPU 同步；改成在 GPU 上累加、每轮取一次，单批从 29 ms 降到约 14.5 ms

**③ 每次训练的结果都在 `record/<时间戳>_<模型>/`**

`config.json` / `summary.json` / `train_log.txt`（每轮 train/val loss）/ `samples.txt`（采样或填空示例）。

**④ 更早的 Tatoeba-only 实验（`val_loss 3.76`、词表 4441）也仍然说明：数据量是上限**——
4,500 句时 train/val 差 1.47（背题），扩到 7.8 万句差 0.13（学规律）。

### 机器翻译（`RNN/translation_model/`）：Encoder–Decoder + attention + beam search

`translation_model/main.py` 是一个中译英的 LSTM Encoder–Decoder：Encoder（双向堆叠 LSTM）的终态
（正反两向拼接成 2H）交给 Decoder 当初始 `(h,c)`；训练用 teacher forcing
（输入 `[BOS] + tgt[:-1]`、目标 `tgt[1:]`），`CrossEntropyLoss(ignore_index=PAD_ID)`。
另有 `TranslatorWithAdditionalAttention`（Bahdanau 加性注意力）、`TranslatorWithSelfAttention`
（在它之前对 encoder 输出先做一层中文自注意力）和 `TranslatorWithMultiHeadAttention`（多头版）；
beam search 的 `--beam-size` 默认是 3。

语料：Tatoeba `cmn` + TED2020 + News Commentary，过滤后 48,179 训练 / 6,026 验证；
中文（字）词表 4,066，英文（词）词表 10,085。

| 模型 | 配置 | best val_loss |
|---|---|---|
| baseline（无 attention） | emb 64 / hidden 96 / 2 层 Enc + 1 层 Dec | 3.4272（epoch 5） |
| 调参 baseline（无 attention） | emb 96 / hidden 144 / dropout 0.25 / AdamW lr 1.5e-3, wd 0.01 | **3.0030**（epoch 16） |
| 加性 attention | 同 tuned + `score_size` 128 | **2.8682**（epoch 16） |
| self-attention | 同 attention + encoder 上的中文自注意力（qk_size 64） | **2.9971**（epoch 16） |
| 多头自注意力 | `TranslatorWithMultiHeadAttention`（`num_heads`） | 还没训练 |

训练日志：`translation_model/data/train_log_{combined,tuned,attention,self_attention}.txt`（权重 `.pt` 与语料不入库）。

### Transformer 翻译（`Transformer/translation_model/`，进行中）

从零手写 Transformer 的翻译架构（`src/attention_classes.py`、`translation_model.py`、`plugins.py`）：

- `Self_Attention_Layer`（带 mask 的缩放点积注意力）→ `Multi_Head_Attention_Layer`（多头 + 输出投影）
- `Encoder`：自注意力 + FFN + 残差 / LayerNorm
- `Decoder`：**因果（下三角）mask** 的自注意力 → 交叉注意力（带 source 的 padding mask）→ FFN
- 还没接完：`Translator`、位置编码、训练脚本（`main.py` 目前只有说明）

状态：注意力、Encoder、Decoder 的前向已写出（因果性用随机张量验证过：改未来 token，前面位置的输出不变）；
`token.py` 还没有常量、`Translator` 未接好，暂时不能整条跑通。

### 一个值得记录的对比

`deepmatrixdegeneration.py` 里，**线性 `f` 明显优于非线性 `f`**（0.0141 vs 0.4203）。

原因：数据本身是低秩的（`Y = 空间基 × 时间因子`），而**线性模型恰好匹配这个结构**；非线性网络反而在观测不足时过拟合。

> 这说明"更强的模型"不等于"更好的结果"——**模型复杂度要和数据的真实结构匹配**。

---

## 三阶段流水线（`Data_Completion_and_Prediction_System/`）

```
稀疏观测 Y' ──[DMF]──▶ 完整历史 ──[NAR]──▶ 未来预测 ──[SDAE]──▶ 空间校准后的预测
                解方程            逐区域建模            投影回协调的空间模式
```

| 阶段 | 范式 | 实测 RMSE |
|---|---|---|
| 数据 | 30 区域 × 100 时刻，秩 2，观测率 30% | 数据 std = 0.892 |
| **DMF 补全** | 解方程（不需要预训练） | **0.0081** |
| **NAR 一步预测** | 学习映射（30 个网络，`d=5`） | **0.0798** |
| **NAR 滚动 20 步** | 自回归 | **0.4690** |
| （persistence 基线） | 保持上一个值 | 0.8597 |
| **SDAE 校准** | 降噪自编码器 | **0.3394**（比 NAR 再降 **27.6%**） |

**关键观察：**

- **DMF 几乎无误差**（0.0081 vs 数据 std 0.892）——因为它是"解方程"，不是"学映射"
- **NAR 比 persistence 好 45%**，但滚动预测误差会累积（0.08 → 0.47）
- **SDAE 的校准有效**（再降 27.6%），但前提是**噪声强度要对齐 NAR 的实际误差**——论文里直接用一个固定高斯噪声，是 train/test 不匹配

---

## 一张自己跑出来的实验曲线

![补全误差 vs 感知率](figures/补全误差_感知率.png)

**观测到的规律：**

| | 感知率 10% → 20% → 30% → 50% | 斜率 |
|---|---|---|
| **DLinear**（逐通道线性） | 0.924 → 0.817 → 0.717 → 0.518 | **恒定 ≈ −0.10** |
| **TimesNet**（2D 卷积） | 0.314 → 0.237 → 0.202 → 0.154 | **递减 −0.077 → −0.035 → −0.024** |

**两条曲线的形状不同，说明的是两种不同的行为：**

- **斜率恒定** = 误差几乎只由"看到多少格子"决定 → **在利用观测，没有利用结构**
- **斜率递减** = 边际收益快速下降 → **已经把结构信息榨得差不多了**

**还有一个对比：**

```
DLinear  @ 50% 观测 = 0.518
TimesNet @ 10% 观测 = 0.314
```

**给前者五倍的数据，也追不上后者用五分之一的数据——结构比数据量重要。**

---

## 环境

```
Python 3.13.5
torch 2.6.0+cu124
numpy / pandas / matplotlib
```

---

## 学习笔记

`notes/` 下：

- `阶段0_笔记.md` —— 问题直觉（矩阵语言、掩码、观测率）
- `第3层_深度学习.md` —— 深度学习基础对照表
- `PyTorch实践手册.md` —— 7 个练习 + 18 个踩坑记录 + 调试清单

`progress/学习进度.md` —— 按日期的进度记录，含每个阶段的结论和踩过的坑。
