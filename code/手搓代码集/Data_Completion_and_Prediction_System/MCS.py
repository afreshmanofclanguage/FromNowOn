# 模拟 MCS（移动群智感知）平台：产生一块时空数据 + 稀疏采样
#
# 这块数据长什么样：
#   Y (m 个区域 × n 个时刻)   ——  真实完整矩阵（现实中拿不到，只用来最后验收）
#   C (m × n)                 —— 观测掩码，1 = 采到了
#   Y_obs = Y * C             —— 观测矩阵（没采到的位置填 0，会被 ∘C 消掉）
#
# 关键假设：数据是「低秩 + 时间可预测」的
#   Y = A @ F
#     A (m×r) = 空间基，所有时刻共享 —— 这就是"空间关联"
#     F (r×n) = 时间因子，用【周期函数 + 小噪声】—— 这样下一步才是可预测的
#
# 注意：不能用「累积和/随机游走」造时间因子！
#   随机游走的下一步不可预测（最优预测就是"保持上一个值"），
#   NAR 学不到东西，滚动预测还会发散。

import numpy as np
import torch


class MCS:
    def __init__(self, m=30, n=100, r=2, obs_ratio=0.3, seed=0):
        self.m, self.n, self.r = m, n, r
        self.obs_ratio = obs_ratio
        self.seed = seed
        self.data = None

    def fabricate_data(self):
        rng = np.random.default_rng(self.seed)

        # 空间基：所有时刻共享
        A = rng.normal(size=(self.m, self.r))

        # 时间因子：周期函数（不同周期 + 随机相位） + 小噪声
        t = np.arange(self.n)
        F = np.zeros((self.r, self.n))
        for i in range(self.r):
            period = 30 + 12 * i                       # 周期 30, 42
            phase = rng.uniform(0, 2 * np.pi)
            F[i] = np.sin(2 * np.pi * t / period + phase)
        F += 0.05 * rng.normal(size=F.shape)           # 少量噪声，保持可预测

        Y = A @ F                                      # (m, n)
        C = (rng.random((self.m, self.n)) < self.obs_ratio).astype(np.float32)
        Y_obs = Y * C

        self.data = (torch.as_tensor(Y, dtype=torch.float32),
                     torch.as_tensor(C, dtype=torch.float32),
                     torch.as_tensor(Y_obs, dtype=torch.float32))
        return self.data

    def get_data(self):
        if self.data is None:
            return self.fabricate_data()
        return self.data

    def stats(self):
        Y, C, _ = self.get_data()
        print(f"[MCS] 矩阵 {self.m} 区域 x {self.n} 时刻, 真实秩 {self.r}")
        print(f"      观测 {int(C.sum())}/{self.m*self.n} ({C.mean():.0%}),  "
              f"数据 std = {Y.std():.3f}")
