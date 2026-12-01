import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

device = "cuda" if torch.cuda.is_available() else "cpu"


class MyDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.as_tensor(X, dtype=torch.float32)   # 关键：统一转 float32
        self.y = torch.as_tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        return self.X[i], self.y[i]


class LogisticRegressionNet(nn.Module):
    def __init__(self, input, hidden, output):
        super().__init__()
        # 逻辑回归模块：一个隐藏层 + 一个输出
        self.layers = nn.Sequential(
            nn.Linear(input, hidden),
            nn.ReLU(),
            nn.Linear(hidden, output),
            # 【改动1】去掉了 nn.Sigmoid()
            #   BCEWithLogitsLoss 内部自带 sigmoid，模型只输出原始得分(logit)
            #   好处：数值稳定，不会出现 log(0)
        )

    def forward(self, x):
        return self.layers(x)              # 输出 logits，不是概率

    def predict(self, x):
        # 【改动2】用张量运算代替 python 循环，快几百倍
        with torch.no_grad():
            logits = self.forward(x)                  # (N, 1)
            return (logits > 0).long().flatten()      # logit>0 等价于 sigmoid>0.5


def fabricate_data(N=2000, sigma=1.0, seed=0):
    rng = np.random.default_rng(seed)

    # ① x = 自然数数列（日期序号）
    x = np.arange(N, dtype=np.float32)

    # ② 标准化：0~1999 直接喂网络梯度会爆
    x = (x - x.mean()) / x.std()

    # ③ 真实规律：p(下雨 | 日期) = sigmoid(2x / sigma)
    logit = 2.0 * x / sigma
    p = 1.0 / (1.0 + np.exp(-logit))

    # ④ 按概率采样标签 → 0 或 1
    y = (rng.random(N) < p).astype(np.float32)

    # ⑤ 随机切分 80% / 20%
    idx = rng.permutation(N)
    k = int(0.8 * N)
    tr, te = idx[:k], idx[k:]

    train_dl = DataLoader(
        MyDataset(x[tr].reshape(-1, 1), y[tr].reshape(-1, 1)),
        shuffle=True, batch_size=32)
    test_dl = DataLoader(
        MyDataset(x[te].reshape(-1, 1), y[te].reshape(-1, 1)),
        shuffle=False, batch_size=32)

    return train_dl, test_dl


def evaluate_loss(model, criterion, loader, device):
    """遍历一个 loader 算平均损失（按样本数加权，最后一批小也能算对）"""
    model.eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            l = criterion(model(xb), yb)
            total += l.item() * len(xb)
            count += len(xb)
    return total / count


def evaluate_acc(model, loader, device):
    """【改动3】准确率用张量一次算完，不要逐个比较"""
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            pred = model.predict(xb)                          # (N,) long
            correct += (pred.float() == yb.flatten()).sum().item()
            total += len(yb)
    return correct / total


def train(model, device, criterion, optimizer, num_epochs, train_loader, test_loader):
    model.to(device)
    for epoch in range(num_epochs):
        # ---------- 训练 ----------
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()          # 清空之前计算的梯度
            out = model(xb)                # forward
            loss = criterion(out, yb)      # 计算 loss
            loss.backward()                # 反向传播
            optimizer.step()               # 更新参数

        # ---------- 验证（不用每轮都打印）----------
        if (epoch + 1) % 10 == 0:
            train_loss = evaluate_loss(model, criterion, train_loader, device)
            test_loss = evaluate_loss(model, criterion, test_loader, device)
            acc = evaluate_acc(model, test_loader, device)
            print(f"epoch:{epoch + 1:3d}  train loss:{train_loss:.4f}  "
                  f"test loss:{test_loss:.4f}  accuracy:{acc:.4f}")


if __name__ == "__main__":
    num_epochs = 100
    alpha = 1e-2                            # lr 从 1e-3 调到 1e-2，收敛更快
    train_loader, test_loader = fabricate_data()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = LogisticRegressionNet(1, 64, 1)
    # 【改动4】二分类要用 BCEWithLogitsLoss，不是 CrossEntropyLoss
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=alpha)

    train(model, device, criterion, optimizer, num_epochs, train_loader, test_loader)
