import numpy as np
import torch
import torch.optim as optim
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

device = "cuda" if torch.cuda.is_available() else "cpu"

# ============================================================
# 数据
# ============================================================

class Mydataset(Dataset):
    def __init__(self, x):
        self.x = torch.as_tensor(x, dtype=torch.float32)   # 统一 float32

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return self.x[i]


def make_matrix(m=100, n=60, r=2, seed=0):
    """造一个秩为 r 的 m x n 矩阵：Y = P @ Z_true
    返回 Y 和真实因子 P（P 的每一行是该样本的"真实坐标"，用来和 z 对照）"""
    rng = np.random.default_rng(seed)
    P = rng.normal(size=(m, r))
    Z_true = rng.normal(size=(r, n))
    return P @ Z_true, P


def fabricate_data(m=100, n=60, r=2, seed=0):
    Y, _ = make_matrix(m, n, r, seed)
    idx = np.random.default_rng(seed).permutation(m)
    k = int(0.8 * m)
    train_loader = DataLoader(Mydataset(Y[idx[:k]]), batch_size=100, shuffle=True)
    test_loader = DataLoader(Mydataset(Y[idx[k:]]), batch_size=100, shuffle=False)
    return train_loader, test_loader


# ============================================================
# 模型
# ============================================================

class AutoEncoder(nn.Module):
    def __init__(self, features, hid, k):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(features, hid), nn.ReLU(),    # 隐藏层：提供非线性
            nn.Linear(hid, k),                       # 瓶颈层：不加激活（z 必须能取负）
        )
        self.decoder = nn.Sequential(
            nn.Linear(k, hid), nn.ReLU(),
            nn.Linear(hid, features),                # 输出层：不加激活
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))

    def encode(self, x):
        with torch.no_grad():
            return self.encoder(x)


# ============================================================
# 训练 / 评估
# ============================================================

def evaluate_loss(model, criterion, device, loader):
    model.eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for xb in loader:
            xb = xb.to(device)
            total += criterion(model(xb), xb).item() * len(xb)
            count += len(xb)
    return total / count


def fit(model, device, criterion, optimizer, train_loader, test_loader, num_epochs):
    model.to(device)
    for epoch in range(num_epochs):
        model.train()
        for xb in train_loader:
            xb = xb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), xb)
            loss.backward()
            optimizer.step()

        if (epoch + 1) % 400 == 0:
            tr = evaluate_loss(model, criterion, device, train_loader)
            te = evaluate_loss(model, criterion, device, test_loader)
            print(f"epoch {epoch+1:>4}  train {tr:.6f}  test {te:.6f}")


# ============================================================
# 展示：一个样本被编码成了什么
# ============================================================

def fmt(v, k=8):
    """把张量前 k 个值格式化成一行"""
    v = v.flatten().detach().cpu()[:k].tolist()
    return "[" + ", ".join(f"{x:>7.3f}" for x in v) + "]"


def show_examples(model, Y, P, device):
    X = torch.as_tensor(Y, dtype=torch.float32).to(device)
    model.eval()
    with torch.no_grad():
        z = model.encoder(X)          # (m, k)
        rec = model.decoder(z)        # (m, n)

    print("\n" + "=" * 74)
    print("一个样本被编码成什么")
    print("=" * 74)
    print(f"原始数据: {Y.shape[0]} 个样本 x {Y.shape[1]} 个特征")
    print(f"瓶颈维度: {z.shape[1]}")

    i = 0
    print(f"\n--- 只取样本 #{i} 来看 ---")
    print(f"  原始 x        (60维, 前8个) = {fmt(X[i])}")
    print(f"  -> 编码 z     ( {z.shape[1]}维, 全部) = {fmt(z[i], z.shape[1])}")
    print(f"  -> 解码 x_hat (60维, 前8个) = {fmt(rec[i])}")
    rmse_i = torch.sqrt(((rec[i] - X[i]) ** 2).mean()).item()
    print(f"  这一行的重建 RMSE = {rmse_i:.6f}   (60个数用{z.shape[1]}个数还原)")

    print(f"\n--- 连续 6 个样本的 z 和重建误差 ---")
    print(f"{'样本':>4}  {'z[0]':>9}  {'z[1]':>9}   {'重建RMSE':>10}   {'真实因子':>18}")
    for j in range(6):
        r = torch.sqrt(((rec[j] - X[j]) ** 2).mean()).item()
        print(f"{j:>4}  {z[j,0]:>9.3f}  {z[j,1]:>9.3f}   {r:>10.6f}   "
              f"[{P[j,0]:>6.3f}, {P[j,1]:>6.3f}]")

    # z 和真实因子的相关性：证明网络自己找到了数据的两个内在方向
    zn = z.cpu().numpy()
    zn = zn - zn.mean(0)
    pc = P - P.mean(0)
    print(f"\n--- z 和「真实因子」的相关系数 ---")
    for a in range(z.shape[1]):
        row = []
        for b in range(P.shape[1]):
            r = (zn[:, a] * pc[:, b]).sum() / (np.linalg.norm(zn[:, a]) * np.linalg.norm(pc[:, b]) + 1e-12)
            row.append(f"{r:>6.3f}")
        print(f"    z[{a}] 与 因子1,因子2:  {row}")
    print("  -> z 不一定是因子的原样复制(可能是旋转/混合后的)；")
    print("     关键是 2 维信息完整保留了 —— 这个 2x2 相关系数矩阵是满秩的")

    print(f"\n--- 在 z 空间里走一半，会得到什么 ---")
    i, j = 0, 1
    z_mid = (z[i] + z[j]) / 2
    with torch.no_grad():
        mid = model.decoder(z_mid.unsqueeze(0))[0]
    avg = (X[i] + X[j]) / 2
    print(f"  z[{i}]   = {fmt(z[i], 2)}")
    print(f"  z[{j}]   = {fmt(z[j], 2)}")
    print(f"  中点 z  = {fmt(z_mid, 2)}")
    print(f"  解码中点 (前8个) = {fmt(mid)}")
    print(f"  (x[{i}]+x[{j}])/2   = {fmt(avg)}")
    print(f"  两者 RMSE = {torch.sqrt(((mid-avg)**2).mean()).item():.4f}")
    print("  -> z 是线性坐标系, 在 z 上走一半 ≈ 在数据上取平均")
    print("  -> 这个中点样本在原始数据里【不存在】, 但它是合理的 —— 它落在数据的 2 维结构里")


# ============================================================

if __name__ == "__main__":
    num_epochs = 2000
    alpha = 1e-2

    Y, P = make_matrix(100, 60, 2)
    train_loader, test_loader = fabricate_data()

    model = AutoEncoder(60, 32, 2)          # 60 维 -> 32 隐藏 -> 2 维瓶颈
    criterion = nn.MSELoss()                # 重建误差就是 MSE
    optimizer = optim.Adam(model.parameters(), lr=alpha)

    fit(model, device, criterion, optimizer, train_loader, test_loader, num_epochs)

    show_examples(model, Y, P, device)
