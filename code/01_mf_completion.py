# -*- coding: utf-8 -*-
"""
第 2 层验收：低秩补全（矩阵分解 + 核范数松弛）
=====================================================
对应博士论文 2.2 节「矩阵满秩分解算法」。正确名字是**低秩矩阵分解**。

两个核心式子：
    Y' = Y ∘ C                                  观测 = 真值按掩码筛一遍
    Ŷ  = argmin_{M, rank(M)≤r} 0.5·||(Y' − M) ∘ C||²_F

本脚本给出四个东西：
    ① 均值填充基线            —— 最蠢的下限
    ② 梯度下降 (GD)           —— 手写梯度，第 1 层欠的「梯度更新」
    ③ 交替最小二乘 (ALS)      —— 论文那个方法的正统实现
    ④ softImpute (核范数)     —— 凸松弛，不会发散，是 ALS 的「稳妥版」

跑法：python 01_mf_completion.py
"""
import sys
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")


# ============ 1. 数据与掩码 ============
def make_data(m, n, r, seed=0):
    """低秩真值 Y = P·Z，真秩 = r"""
    rng = np.random.default_rng(seed)
    return rng.normal(size=(m, r)) @ rng.normal(size=(r, n))


def make_mask(m, n, k, seed=0):
    """
    每个时刻（列）固定采 k 个分区 —— 论文里的「感知率」
    注意：这是纯随机掩码。某些行可能只剩 2~3 个观测，会让 ALS 数值不稳
    （论文代码里的 generate_balanced_mask 就是为解决这个问题）
    """
    rng = np.random.default_rng(seed)
    C = np.zeros((m, n), dtype=bool)
    for j in range(n):
        C[rng.choice(m, size=min(k, m), replace=False), j] = True
    return C


# ============ 2. 评估 ============
def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def masked_rmse(Yhat, Y, C):
    """只在缺失处算误差 —— 观测处是原样保留的，没有预测意义"""
    return rmse(Yhat[~C], Y[~C])


def mean_fill(Yp, C):
    out = Yp.astype(float).copy()
    out[~C] = Yp[C].mean()
    return out


# ============ 3. 求解器 A：梯度下降 ============
def solve_gd(Yp, C, r, lr=0.02, iters=3000):
    """
    min_{P,Z} 0.5 * ||(Y' - P·Z) ∘ C||²_F
        gP = -[(Y' - PZ) ∘ C] · Zᵀ
        gZ = -Pᵀ · [(Y' - PZ) ∘ C]
    """
    mu = Yp[C].mean()
    Yc = Yp - mu
    U, S, Vt = np.linalg.svd(np.where(C, Yc, 0.0), full_matrices=False)
    P = U[:, :r] * np.sqrt(S[:r])
    Z = np.sqrt(S[:r])[:, None] * Vt[:r, :]

    for _ in range(iters):
        R = (Yc - P @ Z) * C        # ← 乘 C：只在观测处有残差
        P -= lr * (-R @ Z.T)
        Z -= lr * (-P.T @ R)
    return mu + P @ Z


# ============ 4. 求解器 B：交替最小二乘 ============
def solve_als(Yp, C, r, ridge_rel=0.1, iters=300):
    """
    固定 Z 解 P（逐行闭式最小二乘），固定 P 解 Z（逐列）。
    ridge_rel: 岭系数 = ridge_rel × 观测方差。
    不用 ridge 或 ridge 很小时，观测稀少的方向会数值爆炸。
    """
    mu = Yp[C].mean()
    Yc = Yp - mu
    U, S, Vt = np.linalg.svd(np.where(C, Yc, 0.0), full_matrices=False)
    P = U[:, :r] * np.sqrt(S[:r])
    Z = np.sqrt(S[:r])[:, None] * Vt[:r, :]
    lam = ridge_rel * max(Yc[C].var(), 1e-12)

    for _ in range(iters):
        for i in range(Yp.shape[0]):
            o = C[i]
            if o.sum() >= r:
                Zo = Z[:, o]
                P[i] = np.linalg.solve(Zo @ Zo.T + lam * np.eye(r), Zo @ Yc[i, o])
        for j in range(Yp.shape[1]):
            o = C[:, j]
            if o.sum() >= r:
                Po = P[o]
                Z[:, j] = np.linalg.solve(Po.T @ Po + lam * np.eye(r), Po.T @ Yc[o, j])
    return mu + P @ Z


# ============ 5. 求解器 C：核范数凸松弛（softImpute） ============
def solve_softimpute(Yp, C, lam_rel=0.02, iters=300):
    """
    min_M 0.5·||(Y' − M) ∘ C||²_F + λ·||M||_*
    λ 越大 -> 解的有效秩越低。用 SVD + 软阈值迭代，全局收敛、不会发散。
    """
    mu = Yp[C].mean()
    Yc = Yp - mu
    A0 = np.where(C, Yc, 0.0)
    lam = lam_rel * np.linalg.svd(A0, compute_uv=False)[0]

    Z = np.zeros_like(Yc)
    for _ in range(iters):
        U, S, Vt = np.linalg.svd(np.where(C, Yc, Z), full_matrices=False)
        S2 = np.maximum(S - lam, 0.0)
        if S2.max() <= 0:
            break
        Z = (U * S2) @ Vt
    return mu + Z, lam


# ============ 6. 数值梯度检查 ============
def grad_check(Yp, C, r=2):
    """解析梯度 vs 有限差分 —— 以后写任何模型都该先做这一步"""
    mu = Yp[C].mean()
    Yc = Yp - mu
    U, S, Vt = np.linalg.svd(np.where(C, Yc, 0.0), full_matrices=False)
    P = U[:, :r] * np.sqrt(S[:r])
    Z = np.sqrt(S[:r])[:, None] * Vt[:r, :]

    def loss(P_, Z_):
        R = (Yc - P_ @ Z_) * C
        return 0.5 * float(np.sum(R ** 2))

    gP = -((Yc - P @ Z) * C) @ Z.T
    eps, i, j = 1e-6, 0, 0
    P2 = P.copy()
    P2[i, j] += eps
    num = (loss(P2, Z) - loss(P, Z)) / eps
    return num, gP[i, j]


# ============ 7. 主流程 ============
def main():
    m, n, r_true = 16, 24, 2
    n_seed = 5

    print("=" * 66)
    print("第 2 层验收：低秩补全")
    print("=" * 66)

    # ---- 梯度检查 ----
    Y0 = make_data(m, n, r_true, seed=42)
    C0 = make_mask(m, n, 6, seed=1)
    num, ana = grad_check(Y0 * C0, C0, r_true)
    print(f"\n[梯度检查] 数值 {num:.6f} | 解析 {ana:.6f} | 差 {abs(num - ana):.2e}")
    assert abs(num - ana) < 1e-4, "梯度公式有误"
    print("  -> 通过，梯度推导正确")

    # ---- 单配置四方对比 ----
    print(f"\n[单配置对比] 16×24, 真秩 {r_true}, 每列采 6 个（37.5%）")
    Y = make_data(m, n, r_true, seed=42)
    C = make_mask(m, n, 6, seed=1)
    Yp = Y * C
    Yh_sp, lam = solve_softimpute(Yp, C)
    rows = [
        ("均值填充", masked_rmse(mean_fill(Yp, C), Y, C)),
        ("梯度下降 (r=2)", masked_rmse(solve_gd(Yp, C, r_true), Y, C)),
        ("ALS (r=2)", masked_rmse(solve_als(Yp, C, r_true), Y, C)),
        ("softImpute (核范数)", masked_rmse(Yh_sp, Y, C)),
    ]
    for name, e in rows:
        print(f"  {name:<22} 缺失处 RMSE = {e:.4f}")

    # ---- 采样率扫描 ----
    print("\n" + "=" * 66)
    print("采样率 vs 补全误差（每个配置跑 5 个随机种子取平均）")
    print("=" * 66)
    print(f"{'每列采样':>8} {'采样率':>7} {'观测数':>7} {'均值填充':>10} {'ALS':>9} {'softImpute':>11}")
    print("-" * 66)

    ks = [2, 3, 4, 5, 6, 7, 8, 10, 12, 14]
    curve = []
    for k in ks:
        em, ea, es = [], [], []
        for s in range(n_seed):
            Ys = make_data(m, n, r_true, seed=1000 + s)
            Cs = make_mask(m, n, k, seed=s)
            Yps = Ys * Cs
            em.append(masked_rmse(mean_fill(Yps, Cs), Ys, Cs))
            ea.append(masked_rmse(solve_als(Yps, Cs, r_true), Ys, Cs))
            es.append(masked_rmse(solve_softimpute(Yps, Cs)[0], Ys, Cs))
        curve.append((k, np.mean(em), np.mean(ea), np.mean(es)))
        print(f"{k:>8} {k/m:>6.0%} {k*n:>7} {np.mean(em):>10.4f} {np.mean(ea):>9.4f} {np.mean(es):>11.4f}")

    # ---- lambda 扫描 ----
    print("\n" + "=" * 66)
    print("核范数强度 vs 误差（每列采 8 个 = 50%），λ 越大 → 有效秩越低")
    print("=" * 66)
    print(f"{'λ/σ1':>8} {'有效秩':>8} {'RMSE':>10}")
    print("-" * 30)
    lam_curve = []
    for a in (0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4):
        es, rk = [], []
        for s in range(n_seed):
            Ys = make_data(m, n, r_true, seed=1000 + s)
            Cs = make_mask(m, n, 8, seed=s)
            Yh, lam = solve_softimpute(Ys * Cs, Cs, lam_rel=a)
            mu = (Ys * Cs)[Cs].mean()
            es.append(masked_rmse(Yh, Ys, Cs))
            rk.append(np.linalg.matrix_rank(Yh - mu, tol=1e-6))
        lam_curve.append((a, np.mean(rk), np.mean(es)))
        print(f"{a:>8.3f} {np.mean(rk):>8.1f} {np.mean(es):>10.4f}")

    # ---- 结论 ----
    best_lam = min(lam_curve, key=lambda t: t[2])
    print("\n" + "=" * 66)
    print("三个可以直接写进笔记的结论")
    print("=" * 66)
    print(f"1. 采样率从 {ks[0]/m:.0%} 升到 {ks[-1]/m:.0%}，softImpute 误差 "
          f"{curve[0][3]:.3f} -> {curve[-1][3]:.3f}；均值填充始终约 {np.mean([c[1] for c in curve]):.2f}")
    print(f"2. 低采样率时（<25%）低秩方法打不过均值填充 —— 参数数 r(m+n)={r_true*(m+n)} "
          f"超过观测数，欠定")
    print(f"3. 最优 λ 出现在有效秩 ≈ {best_lam[1]:.1f}（真秩只有 {r_true}）—— "
          f"因为软阈值会收缩奇异值，需要多留几维补偿")

    # ---- 画图 ----
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
        plt.rcParams["axes.unicode_minus"] = False

        fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.4))

        x = [c[0] / m * 100 for c in curve]
        ax[0].plot(x, [c[1] for c in curve], "o--", label="均值填充")
        ax[0].plot(x, [c[2] for c in curve], "s-", label="ALS（矩阵分解）")
        ax[0].plot(x, [c[3] for c in curve], "^-", label="softImpute（核范数）")
        ax[0].set_xlabel("感知率 (%)")
        ax[0].set_ylabel("RMSE（缺失处）")
        ax[0].set_title(f"感知率 vs 补全误差（{m}×{n}，真秩 {r_true}）")
        ax[0].legend()
        ax[0].grid(alpha=0.3)

        ax[1].plot([c[1] for c in lam_curve], [c[2] for c in lam_curve], "o-")
        ax[1].axvline(r_true, color="green", ls=":", label=f"真秩 = {r_true}")
        ax[1].set_xlabel("解的有效秩")
        ax[1].set_ylabel("RMSE（缺失处）")
        ax[1].set_title("核范数强度 vs 误差（感知率 50%）")
        ax[1].legend()
        ax[1].grid(alpha=0.3)

        fig.tight_layout()
        fig.savefig("曲线_低秩补全.png", dpi=140, bbox_inches="tight")
        print("\n曲线已保存：曲线_低秩补全.png")
    except Exception as e:
        print(f"\n（跳过画图：{e}）")


if __name__ == "__main__":
    main()
