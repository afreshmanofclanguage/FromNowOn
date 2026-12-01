# DMF 求解器 —— 论文 3.4.1 / 算法 3.1
#
# 范式：解方程（不是学习）
#   Y    = 观测矩阵（常数，只在损失里出现）
#   Z    = 待学习参数 (r × n)，随机初始化
#   f    = 网络 r -> m
#   f(Z) = 补全结果 (m × n)
#
# 和普通网络的区别：Z 也是【被优化】的，所以没有"训练集"，每次面对一个矩阵现解一次。

import torch
import torch.nn as nn
import torch.optim as optim


class DMF(nn.Module):
    """f: R^r -> R^m，逐列处理（Z 的每一列 -> Y 的每一列）"""

    def __init__(self, r, m, hid=4):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(r, hid), nn.ReLU(),
            nn.Linear(hid, m),          # 输出层不加激活
        )

    def forward(self, z):
        # z: (r, n)  ->  (m, n)
        return self.layers(z.T).T


def solve_dmf(Y_obs, C, r, hid=4, mu=1e-4, lam=1e-3, lr=1e-2,
              epochs=6000, verbose=True, log_every=2000):
    """给定观测矩阵和掩码，解出完整矩阵

    返回: Y_hat (m, n) 的 torch 张量
    """
    m, n = Y_obs.shape

    # ---- 未知数 vs 方程的账（决定这件事能不能成）----
    n_Z = r * n
    n_net = r * hid + hid + hid * m + m
    n_obs = int(C.sum())
    if verbose:
        print(f"[DMF] 未知数: Z({n_Z}) + 网络({n_net}) = {n_Z + n_net},  "
              f"观测方程: {n_obs}  ->  "
              f"{'可行 ✓' if n_Z + n_net < n_obs else '参数多于观测 ✗'}")

    model = DMF(r, m, hid)
    # ★ 关键：Z 是【可训练参数】，用很小的值初始化（大了会因尺度歧义发散）
    Z = nn.Parameter(torch.randn(r, n) * 0.1)
    optimizer = optim.Adam([Z] + list(model.parameters()), lr=lr)

    for epoch in range(epochs + 1):
        optimizer.zero_grad()
        pred = model(Z)

        recon = (((pred - Y_obs) ** 2) * C).sum() / C.sum()   # ① 只在观测处
        reg_w = sum((p ** 2).sum() for p in model.parameters())  # ② π(f)
        reg_z = (Z ** 2).sum()                                   # ③ ‖Z‖²
        loss = recon + mu * reg_w + lam / (2 * n) * reg_z

        loss.backward()      # Z 的梯度在这一行被自动算出
        optimizer.step()

        if verbose and epoch % log_every == 0:
            with torch.no_grad():
                obs_err = (((model(Z) - Y_obs) ** 2) * C).sum().sqrt().item() / C.sum().sqrt()
            print(f"[DMF] epoch {epoch:>5}  loss={loss.item():.6f}  观测处误差={obs_err:.5f}")

    with torch.no_grad():
        return model(Z).clone()
