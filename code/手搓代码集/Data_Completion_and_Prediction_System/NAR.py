# NAR 非线性自回归网络 —— 论文 3.4.2
#
# 范式：学习映射（需要提前训练）
#   输入: 某个区域过去 d 个时刻的值  [y(t-d+1), ..., y(t)]
#   输出: 下一个时刻的值 ŷ(t+1)
#
# 论文的做法：m 个区域各配一个独立的 NAR，共 m 个网络并行。
#   （这里照做。另一条路是所有区域共用一个网络 —— 样本更多、更省，
#     但那就不是论文的"独立建模"了，可以作为一个对照实验。）

import torch
import torch.nn as nn
import torch.optim as optim


class NAR(nn.Module):
    """d 个输入 -> 1 个输出"""

    def __init__(self, d, hid=16):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(d, hid), nn.ReLU(),
            nn.Linear(hid, 1),
        )

    def forward(self, x):
        return self.layers(x)


def make_windows(series, d):
    """把一条时间序列切成 (样本, 标签)
       series: (T,)  ->  X: (T-d, d), y: (T-d,)"""
    T = series.shape[0]
    X = torch.stack([series[i:i + d] for i in range(T - d)])
    y = torch.stack([series[i + d] for i in range(T - d)])
    return X, y


class NARManager:
    """管理 m 个并行的 NAR 网络"""

    def __init__(self, m, d=5, hid=16, lr=1e-2):
        self.m, self.d, self.hid, self.lr = m, d, hid, lr
        self.nets = [NAR(d, hid) for _ in range(m)]   # m 个独立网络

    def fit(self, Y_hat, n_train, epochs=400, verbose=False):
        """用补全后的矩阵训练
           Y_hat:   (m, n)  —— DMF 的输出
           n_train: 用前 n_train 个时刻训练，后面留作预测检验
        """
        for i in range(self.m):
            X, y = make_windows(Y_hat[i, :n_train], self.d)
            opt = optim.Adam(self.nets[i].parameters(), lr=self.lr)
            lf = nn.MSELoss()
            for _ in range(epochs):
                opt.zero_grad()
                lf(self.nets[i](X).squeeze(-1), y).backward()
                opt.step()
        if verbose:
            print(f"[NAR] 训练完成: {self.m} 个网络, 每个延迟 d={self.d}")

    def predict_next(self, y_hist):
        """y_hist: (m, d) 每个区域最近 d 个值  ->  (m,) 下一时刻预测"""
        outs = [self.nets[i](y_hist[i:i + 1]) for i in range(self.m)]
        return torch.cat(outs).squeeze(-1)

    def forecast(self, Y_hat, start, steps):
        """自回归滚动预测：从第 start 列开始，往后推 steps 步
           返回 (m, steps)"""
        m = self.m
        window = Y_hat[:, start - self.d:start].clone()      # (m, d)
        outs = []
        for _ in range(steps):
            nxt = self.predict_next(window)                  # (m,)
            outs.append(nxt)
            window = torch.cat([window[:, 1:], nxt.unsqueeze(1)], dim=1)
        return torch.stack(outs, dim=1)
