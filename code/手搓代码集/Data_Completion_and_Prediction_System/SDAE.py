# SDAE 堆叠降噪自编码器 —— 论文 3.4.3
#
# 它修的是什么：NAR 的 m 个网络各自独立预测，合起来可能"空间上不协调"。
# SDAE 在【历史的空间快照】上训练过，知道"正常的 m 维向量长什么样"，
# 于是能把 NAR 的预测投影回"协调"的空间模式上。
#
# 训练数据：DMF 补全后的历史矩阵的每一【列】 = 某一时刻所有区域的值 (m 维)
# 训练方式：加噪声 -> 编码到瓶颈 -> 解码，目标是【干净】的那一列
#   （d 表示 denoising：用损坏数据学习恢复）

import torch
import torch.nn as nn
import torch.optim as optim


class AE(nn.Module):
    """单层降噪自编码器"""

    def __init__(self, n_in, hid, bottleneck):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(n_in, hid), nn.ReLU(),
            nn.Linear(hid, bottleneck),      # 瓶颈：不加激活（z 必须能取负）
        )
        self.decoder = nn.Sequential(
            nn.Linear(bottleneck, hid), nn.ReLU(),
            nn.Linear(hid, n_in),            # 输出层：不加激活
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))

    def encode(self, x):
        return self.encoder(x)


class SDAE(nn.Module):
    """堆叠 N 个 AE：前一个的输出是后一个的输入"""

    def __init__(self, m, n_layers=1, hid=None, bottleneck=None):
        super().__init__()
        hid = hid or max(m // 2, 4)
        bottleneck = bottleneck or 3

        # ★ 必须用 nn.ModuleList，普通 list 里的模块不会被 PyTorch 注册！
        self.nets = nn.ModuleList()
        dims = [m] * (n_layers + 1)
        for i in range(n_layers):
            out_dim = bottleneck if i == n_layers - 1 else dims[i + 1]
            self.nets.append(AE(dims[i], hid, out_dim))
        # 最后一层 AE 的输出维度要还原到 m
        self.nets[-1].decoder[-1] = nn.Linear(self.nets[-1].decoder[-1].in_features, m)

    def forward(self, x):
        for net in self.nets:
            x = net(x)
        return x

    def fit(self, Y_cols, epochs=2000, noise_std=0.5, lr=1e-2,
            verbose=True, log_every=500):
        """Y_cols: (n_hist, m) 历史完整矩阵的每一列
           每轮重新采样噪声（重要：否则会记住某一份特定的噪声）"""
        opt = optim.Adam(self.parameters(), lr=lr)
        lf = nn.MSELoss()
        for ep in range(epochs + 1):
            noisy = Y_cols + noise_std * torch.randn_like(Y_cols)
            opt.zero_grad()
            loss = lf(self(noisy), Y_cols)
            loss.backward()
            opt.step()
            if verbose and ep % log_every == 0:
                print(f"[SDAE] epoch {ep:>4}  重建 MSE = {loss.item():.6f}")
        return self

    def correct(self, y_pred):
        """把 NAR 的预测 (m,) 或 (m, steps) 校准为空间协调的值"""
        with torch.no_grad():
            return self(y_pred.T).T if y_pred.dim() == 2 else self(y_pred)
