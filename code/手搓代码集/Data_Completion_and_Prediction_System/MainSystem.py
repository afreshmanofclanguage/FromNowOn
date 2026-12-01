# 整体系统 —— 论文 3.4.4
#
# 流水线：
#   MCS 平台产出稀疏数据  →  DMF 补全历史  →  NAR 逐区域预测未来  →  SDAE 空间校准  →  最终预测
#
#   阶段一（DMF）  ：解方程，不需要提前训练
#   阶段二（NAR）  ：学映射，需要提前训练
#   阶段三（SDAE） ：学映射，需要提前训练

import torch

from MCS import MCS
from DMF import solve_dmf
from NAR import NARManager, make_windows
from SDAE import SDAE


def rmse(a, b):
    return ((a - b) ** 2).mean().sqrt().item()


def main():
    # ---------------- 超参数 ----------------
    m, n, r = 30, 100, 2          # 30 个区域, 100 个时刻, 真实秩 2
    obs_ratio = 0.3               # 稀疏采样比例
    n_train = 80                  # 前 80 个时刻训练, 后 20 个检验"预测未来"
    steps = n - n_train
    d = 5                         # NAR 时间延迟
    torch.manual_seed(0)

    # ---------------- ① MCS 产出稀疏数据 ----------------
    print("=" * 62)
    mcs = MCS(m=m, n=n, r=r, obs_ratio=obs_ratio)
    Y, C, Y_obs = mcs.fabricate_data()
    mcs.stats()

    # ---------------- ② DMF 补全历史 ----------------
    print("=" * 62)
    Y_hat = solve_dmf(Y_obs, C, r=r, hid=4, epochs=6000, log_every=3000)
    comp_rmse = rmse(Y_hat[C == 0], Y[C == 0])
    print(f"[DMF] 缺失处补全 RMSE = {comp_rmse:.4f}  (数据 std = {Y.std():.3f})")

    # ---------------- ③ NAR 逐区域预测未来 ----------------
    print("=" * 62)
    nar = NARManager(m=m, d=d, hid=16)
    nar.fit(Y_hat, n_train=n_train, epochs=600)

    # 诊断 1：训练范围内的一步预测误差（判断 NAR 到底有没有学会）
    one_step = []
    for i in range(m):
        X, yt = make_windows(Y_hat[i, :n_train], d)
        with torch.no_grad():
            one_step.append(rmse(nar.nets[i](X).squeeze(-1), yt))
    print(f"[NAR] {m} 个网络已训练 (d={d})")
    print(f"[NAR] 训练范围内的一步预测 RMSE = {sum(one_step)/m:.4f}")

    # 诊断 2：滚动预测
    y_pred = nar.forecast(Y_hat, start=n_train, steps=steps)   # (m, steps)
    y_true = Y[:, n_train:]
    nar_rmse = rmse(y_pred, y_true)
    print(f"[NAR] 未来 {steps} 步滚动预测 RMSE = {nar_rmse:.4f}")
    print(f"      （参照: 保持最后观测值的 RMSE = "
          f"{rmse(Y_hat[:, n_train-1:n_train].expand(-1, steps), y_true):.4f}）")

    # ---------------- ④ SDAE 空间校准 ----------------
    print("=" * 62)
    Y_cols = Y_hat[:, :n_train].T                      # (n_train, m) 历史空间快照
    # 噪声强度对齐 NAR 的实际误差（比固定高斯噪声更贴合推理时的情形）
    noise_std = max(sum(one_step) / m, 1e-3)
    sdae = SDAE(m=m, n_layers=1, hid=16, bottleneck=3)
    sdae.fit(Y_cols, epochs=3000, noise_std=noise_std, log_every=1000)

    y_corr = sdae.correct(y_pred)                      # (m, steps)
    sdae_rmse = rmse(y_corr, y_true)
    print(f"[SDAE] 校准后预测 RMSE = {sdae_rmse:.4f}  (噪声强度 {noise_std:.4f})")

    # ---------------- 汇总 ----------------
    print("=" * 62)
    print(f"{'阶段':<30}{'RMSE':>12}")
    print("-" * 44)
    print(f"{'① DMF 补全（缺失处）':<30}{comp_rmse:>12.4f}")
    print(f"{'② NAR 预测（未校准）':<30}{nar_rmse:>12.4f}")
    print(f"{'③ SDAE 校准后':<30}{sdae_rmse:>12.4f}")
    if nar_rmse > 0:
        print(f"\nSDAE 的改善: {(nar_rmse - sdae_rmse) / nar_rmse:+.1%}")


if __name__ == "__main__":
    main()
