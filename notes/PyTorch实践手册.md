# PyTorch 实践手册（第 3 层配套）

> 目标：从"会抄代码"变成"会写代码"。
> 用法：**先读第 1–3 节（30 分钟），然后直接做题。** 做题时允许反复回来查模板。
> 环境：torch 2.6 已装好，CUDA 可用。

---

## 1. 一个网络由五样东西构成

```
  ┌─────────┐   ┌─────────┐   ┌─────────┐   ┌──────────┐   ┌──────────┐
  │  数据   │ → │  模型   │ → │  损失   │ → │  反向传播 │ → │ 优化器   │
  │ Tensor  │   │nn.Module│   │ loss_fn │   │ .backward│   │ .step()  │
  └─────────┘   └─────────┘   └─────────┘   └──────────┘   └──────────┘
       ↑                                                          │
       └──────────────── 循环（每个 batch 一遍）←─────────────────┘
```

| 要素 | 你写的部分 | 框架替你做的 |
|---|---|---|
| 数据 | 造 / 加载 | 分批、搬到 GPU |
| 模型 | `forward` 的计算 | **所有梯度** |
| 损失 | 选一个 | 求导 |
| 反向 | 一行 `.backward()` | 链式法则 |
| 优化 | 选一个 + `.step()` | 参数更新 |

**你永远只写 forward。** backward 由 autograd 从计算图自动生成——这就是你昨天手推那一堆公式的替代品。

---

## 2. `nn.Module` 的解剖

### 2.1 最小模板

```python
class MLP(nn.Module):
    def __init__(self, n_in, n_hid, n_out):
        super().__init__()                 # ① 必须第一行
        self.fc1 = nn.Linear(n_in, n_hid)  # ② 声明"有哪些参数"
        self.act = nn.ReLU()
        self.fc2 = nn.Linear(n_hid, n_out)

    def forward(self, x):                  # ③ 定义"怎么算"
        return self.fc2(self.act(self.fc1(x)))
```

**只有三个必须部件：** `super().__init__()`、`__init__` 里声明层、`forward` 里写计算。

### 2.2 每一行在干什么

| 代码 | 作用 | 不写会怎样 |
|---|---|---|
| `super().__init__()` | 初始化父类，建立参数登记表 | 报错 / 参数不被优化器识别 |
| `self.fc1 = nn.Linear(...)` | **把层注册成子模块**，它的参数自动进 `model.parameters()` | 参数不会被训练 |
| `def forward(self, x)` | 规定数据怎么流 | 报错 |

### 2.3 三个必会的自检

```python
m = MLP(10, 32, 3)

print(m)                                   # 看结构
print(sum(p.numel() for p in m.parameters()))   # 数参数
print(m(torch.randn(4, 10)).shape)         # 试跑一次, 看输出形状
```

实测输出：

```
MLP(
  (fc1): Linear(in_features=10, out_features=32, bias=True)
  (act): ReLU()
  (fc2): Linear(in_features=32, out_features=3, bias=True)
)
参数总量: 451
```

**451 = (10×32 + 32) + (32×3 + 3)** —— 每个 `nn.Linear(in, out)` 有 `in×out` 个权重 + `out` 个偏置。

### 2.4 `nn.Sequential` 是简写

层与层是"串行直连"时，可以不用写 class：

```python
net = nn.Sequential(
    nn.Linear(10, 32), nn.ReLU(),
    nn.Linear(32, 3),
)
```

**什么时候必须写 class？** 需要跳连、多输入、条件分支、返回多个值时。**练手先用 Sequential，理解后再写 class。**

---

## 3. `DataLoader` 的写法

### 3.1 为什么需要它

手写批次要自己切片、打乱、搬设备。DataLoader 一次解决：

```python
for xb, yb in dl:        # 自动分批、自动打乱
    ...
```

### 3.2 标准写法（自己定义 Dataset）

```python
from torch.utils.data import Dataset, DataLoader

class MyDataset(Dataset):
    def __init__(self, X, y):
        self.X = X            # torch.Tensor
        self.y = y

    def __len__(self):        # ① 数据集有多大
        return len(self.X)

    def __getitem__(self, i): # ② 第 i 个样本长什么样
        return self.X[i], self.y[i]

ds = MyDataset(X, y)
dl = DataLoader(ds, batch_size=32, shuffle=True)
```

**三个方法，`__len__` 和 `__getitem__` 必须实现，`__init__` 存数据。**

### 3.3 捷径：数据已经是 Tensor

```python
from torch.utils.data import TensorDataset, DataLoader
dl = DataLoader(TensorDataset(X, y), batch_size=32, shuffle=True)
```

**练习阶段一律用这个捷径**，省掉写 class。

### 3.4 参数怎么选

| 参数 | 建议 |
|---|---|
| `batch_size` | 32 / 64 / 128 起手，显存不够就减半 |
| `shuffle=True` | **只对训练集用**；验证/测试集用 False |
| `num_workers` | Windows 上写 0（否则容易卡死） |
| `drop_last` | 数据量不能被 batch_size 整除时，最后一批小一点，一般无所谓 |

---

## 4. 训练循环模板（背下来）

```python
device = "cuda" if torch.cuda.is_available() else "cpu"

model     = MLP(n_in, n_hid, n_out).to(device)
loss_fn   = nn.BCEWithLogitsLoss()          # 或 CrossEntropyLoss / MSELoss
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

for epoch in range(num_epochs):
    # ---- 训练 ----
    model.train()
    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()               # ① 清空上轮梯度
        out  = model(xb)                    # ② 前向
        loss = loss_fn(out, yb)             # ③ 算损失
        loss.backward()                     # ④ 反向（自动求梯度）
        optimizer.step()                    # ⑤ 更新参数

    # ---- 验证 ----
    model.eval()
    with torch.no_grad():                   # 不建计算图, 省显存
        val_loss = ...
    print(f"epoch {epoch}: train {loss.item():.4f}  val {val_loss:.4f}")
```

**五件套顺序不能乱：`zero_grad → forward → loss → backward → step`。**

---

## 5. 七道习题

> 每题都给"验收标准"，达不到就说明还有问题。
> **做完一道再下一道，不要跳。**

### 练习 1 · 线性回归（20 分钟，热身）

```
目标：造 y = 3*x1 − 2*x2 + 1 + 噪声（200 个样本）
      用 nn.Linear(2, 1) + nn.MSELoss 拟合
要求：看清一个"网络"退化成一个线性变换时是什么样
验收：学到的权重 ≈ [3, −2]，bias ≈ 1（误差 < 0.1）
```

### 练习 2 · 二分类 MLP（40 分钟）

```
目标：造两类点（两团高斯，中心分别 (0,0) 和 (3,3)）
      自定义 class，两层 [2→16→1]
要求：BCEWithLogitsLoss（内部自带 sigmoid，模型最后一层不要加 sigmoid）
验收：准确率 > 95%
自问：把模型换成"只有一层 Linear(2,1)"，准确率会怎样？为什么？
```

### 练习 3 · 加上 DataLoader（30 分钟）

```
目标：把练习 2 改成用 TensorDataset + DataLoader(batch_size=32, shuffle=True)
要求：结构对齐第 4 节模板
验收：结果和练习 2 几乎一样（说明分批不影响正确性）
自问：shuffle=False 会怎样？试试。
```

### 练习 4 · 多分类（40 分钟）

```
目标：造 3 类（三个高斯团）
      模型最后输出 3 维
要求：用 nn.CrossEntropyLoss，**模型里不要加 softmax**
验收：准确率 > 90%
自问：为什么不能加 softmax？（提示：CrossEntropyLoss 内部做了什么）
```

### 练习 5 · 观察过拟合（40 分钟）

```
目标：只用 50 个样本，模型隐层放大到 512，跑 500 epoch
要求：每个 epoch 记录 train_loss 和 val_loss
验收：画出来能看到 train ↓、val ↑ 的经典分叉
追加：加 weight_decay=1e-2 或 nn.Dropout(0.5)，看 val 是否改善
```

### 练习 6 · 时序预测（1 小时）

```
目标：造一条正弦序列 s(t) = sin(2πt/24)，长度 500
      用滑窗：[s(t-7) ... s(t)] → 预测 s(t+1)
      模型用 nn.LSTM(input_size=1, hidden_size=32)
要求：不要用 fc 直接连 8 个点，要真的用 LSTM
验收：MSE 明显小于"直接用 s(t) 当预测值"这个基线
自问：LSTM 的 hidden state 在时间上传递的是什么？
```

### 练习 7 · 矩阵补全（1–2 小时，直连你的方向）

```
目标：造低秩矩阵 Y = P(16×2) @ Z(2×24)，每列随机挖掉 60%
      输入 (16×24 个值 + 16×24 个掩码) 展平成 768 维
      模型 MLP [768 → 256 → 384]，输出 384 维再 reshape 成 (16,24)
要求：损失只在缺失处算（用掩码乘掉观测处的残差）
验收：缺失处 RMSE < 均值填充的 1/3
自问：这和你在第 2 层用 numpy 写的矩阵分解，本质区别在哪？
```

**练习 7 是你从"学 PyTorch"回到"做课题"的桥。** 做完它，你就有了第一个能跑的神经网络补全模型。

---

## 6. 你想象不到的问题（必踩清单）

### 6.1 训练不动的四大原因（按排查顺序）

| 症状 | 先查什么 |
|---|---|
| loss 完全不动 | ① 标签形状对不对 ② 学习率是不是太小 ③ 数据有没有信号（打印几个样本看看） |
| loss 变 NaN | ① 学习率太大 ② 数据里有 inf/nan ③ `log(0)` |
| loss 震荡剧烈 | ① 学习率太大 ② 忘了 `zero_grad()` |
| 准确率不涨但 loss 在降 | 标签和输出错位了（比如 one-hot 当成了类别索引） |

### 6.2 十个必踩的坑

1. **忘了 `optimizer.zero_grad()`** → 梯度累积，等效学习率越来越大
   *症状：loss 先降后炸*

2. **`nn.Linear(in, out)` 顺序搞反** → 形状报错，或参数总量对不上
   *记法：`in` 是"要吃几个数"，`out` 是"吐几个数"*

3. **BCE 的标签必须是 float，CE 的标签必须是 long**
   *症状：`RuntimeError: expected scalar type Long but found Float`*

4. **BCEWithLogitsLoss / CrossEntropyLoss 内部已含 sigmoid/softmax**
   *模型里再加一次 → 输出被压两次，永远学不好*

5. **验证时忘了 `model.eval()`**
   *Dropout 还在随机丢弃 → 验证结果飘忽*

6. **忘了 `torch.no_grad()`**
   *验证时建计算图 → 显存爆掉*

7. **数据和模型不在同一 device**
   *`RuntimeError: Expected all tensors to be on the same device`*

8. **`loss` 是 tensor 不是数**
   *要 `.item()`；累积时不要写成 `total += loss`（会一直挂着计算图，显存泄漏）*

9. **改了模型忘了重建 optimizer**
   *optimizer 拿着旧参数表的引用，新层永远不会被训练*

10. **保存模型存了 `model` 而不是 `model.state_dict()`**
    *后者才是标准做法，前者依赖类定义*

### 6.3 三个"为什么"

**Q：为什么要 `shuffle=True`？**
A：否则每批的样本顺序固定，梯度方向有系统性偏差（比如前 32 个都是第 1 类）。实测：不打乱时收敛明显慢。

**Q：为什么要分 train / val？**
A：train loss 只能告诉你"拟合得怎么样"，val loss 才告诉你"能不能泛化"。**两者分叉就是过拟合开始的地方。**

**Q：batch_size 怎么影响结果？**
A：小 batch → 梯度噪声大 → 有正则效果但震荡；大 batch → 梯度准 → 但显存吃紧、泛化有时变差。**从 32/64 起手。**

---

## 7. 调试清单（卡住时按这个走）

```
① print 形状
   for name, p in model.named_parameters(): print(name, p.shape)
   print(xb.shape, yb.shape, out.shape)

② print 数据
   print(xb[0], yb[0])          # 数值是否合理？
   print(yb.unique())            # 标签是不是只有几种？

③ 打印 loss 的组成
   print(loss.item())            # 是不是 NaN / inf / 负数（MSE 不可能为负）

④ 单 batch 过拟合测试（最有效的调试手段）
   只拿 1 个 batch，训练 100 步，loss 应该降到接近 0。
   降不下去 → 问题在模型或损失，不在数据流
   能降下去 → 问题在数据/学习率/正则

⑤ 关掉一切花活
   去掉 dropout、去掉正则、学习率调到 1e-3、batch 全量
   先让它能跑通，再逐个加回去
```

**④ 是最有用的**：一个健康的模型能完美记住一个 batch。做不到，说明结构或损失有问题。

---

## 进度

- [ ] 练习 1 线性回归
- [ ] 练习 2 二分类 MLP
- [ ] 练习 3 DataLoader
- [ ] 练习 4 多分类
- [ ] 练习 5 过拟合观察
- [ ] 练习 6 时序预测
- [ ] 练习 7 矩阵补全
