"""
深度矩阵分解 (DMF) —— 对应论文 3.4.1 / 算法 3.1

核心思想（和普通神经网络最大的区别）：
    普通网络： 输入是【已知数据】，只学权重
    DMF：      输入 Z 是【未知参数】，Z 和权重一起学

所以：
    Y    = 观测矩阵（只在 C=1 处有值）  —— 常数，只出现在损失里
    Z    = 待学习的潜在因子 (r x n)     —— 变量，nn.Parameter
    f    = 神经网络 (r -> m)            —— 权重待学习
    f(Z) = 补全结果 (m x n)

三个"不用手写"：
    1) Z 的梯度   -> autograd 自动算（只要它是 nn.Parameter）
    2) Z 的训练   -> 把 Z 加进 optimizer 的参数列表即可
    3) Y 进损失   -> Y 是普通张量，直接写进表达式

★★ 可行性前提（实测得出）：
    观测数 >> 参数量。参数量 = Z 的元素数 + 网络权重数。
    参数一旦比观测多，f 就会穿过所有观测值而不理会"低秩"，补全彻底失败。
    15x15 的矩阵（30% 观测只有 75 个方程）做不了；60x60（20% 有 717 个）可以。
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


# ============================================================
# 1. 造数据：低秩矩阵 + 稀疏观测
# ============================================================

def fabricate_data(m=60, n=60, r=2, obs_ratio=0.2, seed=0):
    """返回 完整矩阵 Y、观测掩码 C、观测矩阵 Y_obs"""
    rng = np.random.default_rng(seed)
    U = rng.normal(size=(m, r))
    V = rng.normal(size=(r, n))
    Y = (U @ V).astype(np.float32)                           # 秩 r 的真值矩阵

    C = (rng.random((m, n)) < obs_ratio).astype(np.float32)   # 1 = 观测到
    Y_obs = Y * C                                             # 未观测处填 0（会被 ∘C 消掉）

    return torch.as_tensor(Y), torch.as_tensor(C), torch.as_tensor(Y_obs)


# ============================================================
# 2. 模型：f: R^r -> R^m
# ============================================================

class DMF(nn.Module):
    """网络只负责 r 维 -> m 维；整个矩阵逐列处理：
       Z 的每一列 -> Y 的每一列"""

    def __init__(self, r, m, hid=4):
        super().__init__()
        if hid is None:                        # 线性 f  = 经典矩阵分解
            self.f = nn.Sequential(nn.Linear(r, m))
        else:                                  # 非线性 f = DMF
            self.f = nn.Sequential(
                nn.Linear(r, hid), nn.ReLU(),
                nn.Linear(hid, m),             # 输出层不加激活
            )

    def forward(self, Z):
        """Z: (r, n)  ->  f(Z): (m, n)"""
        return self.f(Z.T).T                   # (n,r) -> (n,m) -> (m,n)
    # y = f(z),Y = f(Z)，所以可以一列一列的拼


# ============================================================
# 3. 主流程
# ============================================================

def main():
    m, n, r = 60, 60, 2
    obs_ratio = 0.2
    mu, lam = 1e-4, 1e-3     # μ: 惩罚网络权重 π(f)；λ: 惩罚潜在因子 ‖Z‖²
    lr, epochs = 1e-2, 8000

    print("#" * 66)
    print("# 对照实验：线性 f（= 经典矩阵分解） vs 非线性 f（= DMF）")
    print("#" * 66)
    for hid in (None, 4):
        run_one(m, n, r, obs_ratio, hid, mu, lam, lr, epochs)
        print()


def run_one(m, n, r, obs_ratio, hid, mu, lam, lr, epochs):

    Y, C, Y_obs = fabricate_data(m, n, r, obs_ratio)
    n_obs = int(C.sum())
    print(f"\n>>> 配置: hid={hid}  (None=线性, 4=非线性)\n    矩阵 {m}x{n}, 真实秩 {r}, 观测 {n_obs}/{m*n} ({obs_ratio:.0%})")
    print(f"真值矩阵标准差 = {Y.std():.3f}（补全 RMSE 要明显小于它才算学到了）\n")

    torch.manual_seed(1)
    model = DMF(r, m, hid=hid)

    # ★ 关键一：把 Z 声明成【可训练参数】，随机初始化（尺度要小，大了会发散）
    Z = nn.Parameter(torch.randn(r, n) * 0.1)

    n_net = sum(p.numel() for p in model.parameters())
    n_par = n_net + Z.numel()
    print(f"待求参数: Z({Z.numel()}) + 网络({n_net}) = {n_par}")
    print(f"观测方程: {n_obs}")
    print(f"→ {'参数少于观测，可行 ✓' if n_par < n_obs else '参数多于观测，会失败 ✗'}\n")

    # ★ 关键二：把 Z 和网络权重【一起】交给优化器
    optimizer = optim.Adam([Z] + list(model.parameters()), lr=lr)

    for epoch in range(epochs + 1):
        optimizer.zero_grad()

        pred = model(Z)                                        # f(Z)，完整矩阵

        # ① 重建误差：只在观测处算（∘C）
        recon = (((pred - Y_obs) ** 2) * C).sum() / C.sum()
        # ② 惩罚网络权重（π(f)）
        reg_w = sum((p ** 2).sum() for p in model.parameters())
        # ③ 惩罚潜在因子（‖Z‖²）
        reg_z = (Z ** 2).sum()

        loss = recon + mu * reg_w + lam / (2 * n) * reg_z
        loss.backward()               # ← Z 的梯度在这一行被自动算出来
        optimizer.step()              # ← Z 在这一行被更新

        if epoch % 4000 == 0:
            with torch.no_grad():
                p = model(Z)
                obs_err = (((p - Y_obs) ** 2) * C).sum().sqrt().item() / C.sum().sqrt()
                mis_err = ((p - Y)[C == 0] ** 2).mean().sqrt().item()
            print(f"epoch {epoch:>5}  loss={loss.item():.6f}  "
                  f"观测处误差={obs_err:.5f}  缺失处RMSE={mis_err:.5f}")

    # ---------- 结果 ----------
    with torch.no_grad():
        pred = model(Z).numpy()
    Yn, Cn = Y.numpy(), C.numpy()

    print(f"\n真实 Y 左上 4x6:")
    print(np.array2string(Yn[:4, :6], precision=2, suppress_small=True))
    print(f"\n补全 f(Z) 左上 4x6:")
    print(np.array2string(pred[:4, :6], precision=2, suppress_small=True))
    print(f"\n观测掩码（0 = 缺失）:")
    print(np.array2string(Cn[:4, :6].astype(int)))

    mis = ((pred - Yn)[Cn == 0] ** 2).mean() ** 0.5
    base = ((Y_obs.numpy() - Yn)[Cn == 0] ** 2).mean() ** 0.5      # 填 0 基线
    print(f"\n缺失处 RMSE:   DMF = {mis:.4f}     填0基线 = {base:.4f}")
    print(f"Z 的形状 = {tuple(Z.shape)},  requires_grad = {Z.requires_grad}")


if __name__ == "__main__":
    main()
