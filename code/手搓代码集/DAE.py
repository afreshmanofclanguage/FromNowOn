import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

device = "cuda" if torch.cuda.is_available() else "cpu"

# ============================================================
# 数据
#
# 设计要点：一个样本 = 一个窗口内的 10 区域 x 8 时刻 的小矩阵
#   · 包含 10 个区域 -> 保留了空间结构
#   · 滑窗 -> 样本数够（1433 个）
#   · 展平成 80 维 -> 可以用 Linear
# ============================================================

N_REGION = 10          # 区域数
N_TIME   = 1440        # 一天 1440 分钟
WIN      = 8           # 窗口长度（时刻数）
OBS      = 0.6         # 观测率：保留 60%，挖掉 40%
RANK     = 2           # 真实的低秩（共享空间基的秩）


def make_field(n_region=N_REGION, n_time=N_TIME, rank=RANK, seed=0):
    """造一块时空场：Y[t] = A @ F[:, t]
       A: (区域 x rank)  固定的空间基 —— 所有时刻共享
       F: (rank x 时间)  随时间平滑变化的时间因子
       返回 Y: (时间, 区域) 的完整数据，以及空间基 A"""
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(n_region, rank))                  # 固定的空间基
    # 时间因子用累积和，保证相邻时刻平滑相关
    F = np.cumsum(rng.normal(scale=0.1, size=(rank, n_time)), axis=1)
    Y = (A @ F).T                                          # (n_time, n_region)
    return Y, A


def make_windows(Y, win=WIN):
    """把 (时间, 区域) 切成重叠的窗口，每个窗口展平成一个样本
       返回 (n_samples, win*n_region)"""
    n_time, n_region = Y.shape
    n_win = n_time - win + 1
    out = np.empty((n_win, win * n_region), dtype=np.float32)
    for i in range(n_win):
        out[i] = Y[i:i + win].reshape(-1)
    return out


def mask_cells(W, obs=OBS, seed=1):
    rng = np.random.default_rng(seed)
    return (rng.random(W.shape) < obs).astype(np.float32)


def build_input(W_obs, M):
    """输入 = [残缺值, 掩码] 拼接。告诉模型哪些 0 是真的缺失"""
    return np.concatenate([W_obs, M], axis=1).astype(np.float32)


class MyDataset(Dataset):
    def __init__(self, x, real):
        self.x = torch.as_tensor(x, dtype=torch.float32)      # 输入 (值 + 掩码)
        self.real = torch.as_tensor(real, dtype=torch.float32)  # 完整目标

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return self.x[i], self.real[i]


def fabricate_data(seed=0):
    Y, A = make_field(seed=seed)
    W = make_windows(Y)                     # (n_samples, 80)
    M = mask_cells(W, seed=seed + 1)        # 每个样本的掩码
    X = build_input(W * M, M)               # (n_samples, 160)

    n = len(W)
    idx = np.random.default_rng(seed).permutation(n)
    k = int(0.8 * n)

    train_loader = DataLoader(MyDataset(X[idx[:k]], W[idx[:k]]), batch_size=64, shuffle=True)
    test_loader = DataLoader(MyDataset(X[idx[k:]], W[idx[k:]]), batch_size=64, shuffle=False)

    # 留给评估用：测试集的真值、掩码、观测值
    test_pack = dict(X=X[idx[k:]], W=W[idx[k:]], M=M[idx[k:]], A=A, win=WIN, n_region=N_REGION)
    return train_loader, test_loader, test_pack


# ============================================================
# 模型
# ============================================================

class DAE(nn.Module):
    def __init__(self, n_in, hid, bottleneck, n_out):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(n_in, hid), nn.ReLU(),
            nn.Linear(hid, bottleneck),          # 瓶颈：不加激活（z 必须能取负）
        )
        self.decoder = nn.Sequential(
            nn.Linear(bottleneck, hid), nn.ReLU(),
            nn.Linear(hid, n_out),               # 输出：不加激活
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))

    def encode(self, x):
        with torch.no_grad():
            return self.encoder(x)


# ============================================================
# 训练 / 评估
# ============================================================

def full_mse(model, criterion, loader, device):
    """整个样本的 MSE（观测处也要求重建准）"""
    model.eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            total += criterion(model(xb), yb).item() * len(xb)
            count += len(xb)
    return total / count


def hole_rmse(model, pack, device):
    """只在【缺失处】算 RMSE —— 这才是补全任务真正的指标"""
    model.eval()
    X = torch.as_tensor(pack["X"], dtype=torch.float32).to(device)
    W = torch.as_tensor(pack["W"], dtype=torch.float32).to(device)
    M = torch.as_tensor(pack["M"], dtype=torch.float32).to(device)
    with torch.no_grad():
        pred = model(X)
    hole = M == 0
    return ((pred[hole] - W[hole]) ** 2).mean().sqrt().item()


def mean_fill_rmse(pack):
    """基线：用训练集里每个位置的均值去填"""
    M = pack["M"]
    W = pack["W"]
    mean_of_obs = (W * M).sum(0) / np.maximum(M.sum(0), 1)
    hole = M == 0
    return float(np.sqrt(((mean_of_obs[None, :] - W)[hole] ** 2).mean()))


def fit(model, device, criterion, optimizer, train_loader, test_loader, pack, num_epochs):
    model.to(device)
    for epoch in range(num_epochs):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

        if (epoch + 1) % 100 == 0:
            tr = full_mse(model, criterion, train_loader, device)
            te = full_mse(model, criterion, test_loader, device)
            h = hole_rmse(model, pack, device)
            print(f"epoch {epoch+1:>4}  train {tr:.5f}  test {te:.5f}  缺失处RMSE {h:.5f}")


# ============================================================
# 展示
# ============================================================

def showresult(model, pack, device, n_show=2):
    """打印几个样本：残缺输入 / 模型补全 / 真值"""
    model.eval()
    X = torch.as_tensor(pack["X"], dtype=torch.float32).to(device)
    W = torch.as_tensor(pack["W"], dtype=torch.float32).to(device)
    M = torch.as_tensor(pack["M"], dtype=torch.float32).to(device)
    with torch.no_grad():
        pred = model(X)

    r, c = pack["n_region"], pack["win"]
    for i in range(n_show):
        print(f"\n--- 样本 #{i}  ({r} 区域 x {c} 时刻) ---")
        obs = (W[i] * M[i]).reshape(r, c).cpu().numpy()
        prd = pred[i].reshape(r, c).cpu().numpy()
        tru = W[i].reshape(r, c).cpu().numpy()
        print("  残缺输入（0 表示缺失）:")
        print(np.array2string(obs, precision=2, suppress_small=True, max_line_width=200))
        print("  模型补全:")
        print(np.array2string(prd, precision=2, suppress_small=True, max_line_width=200))
        print("  真值:")
        print(np.array2string(tru, precision=2, suppress_small=True, max_line_width=200))


# ============================================================

if __name__ == "__main__":
    num_epochs = 600
    alpha = 1e-2

    train_loader, test_loader, pack = fabricate_data()

    n_cell = WIN * N_REGION
    model = DAE(n_in=2 * n_cell, hid=128, bottleneck=16, n_out=n_cell)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=alpha,weight_decay = 1e-2)

    print(f"样本数: 训练 {len(train_loader.dataset)}, 测试 {len(test_loader.dataset)}")
    print(f"每个样本: {N_REGION} 区域 x {WIN} 时刻 = {n_cell} 维, 输入 {2*n_cell} 维(值+掩码)")
    print(f"真实低秩: rank={RANK}, 瓶颈设为 16\n")

    fit(model, device, criterion, optimizer, train_loader, test_loader, pack, num_epochs)

    print(f"\n=== 最终结果 ===")
    print(f"  缺失处 RMSE（模型）  = {hole_rmse(model, pack, device):.5f}")
    print(f"  缺失处 RMSE（均值填）= {mean_fill_rmse(pack):.5f}")

    showresult(model, pack, device)
