import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset,DataLoader

device = "cuda" if torch.cuda.is_available() else "cpu"

# 数据种类
class MulticlassDataset(Dataset):
    def __init__(self,x,y):
        self.X = torch.as_tensor(x,dtype=torch.float32)
        self.Y = torch.as_tensor(y,dtype=torch.long)
        # Y是整数，所以这里采用长整型
    def __len__(self):
        return len(self.X)
    def __getitem__(self,i):
        return self.X[i],self.Y[i]

def fabricate_data(N=5000, C=10, n_feat=20, sep=1.0, sigma=1.0, seed=0):
    """
    情境：某气象站的「天气类型自动识别」
        · 20 个特征 = 20 项传感器指标（温度、湿度、气压、风速、PM2.5……）
        · 10 个标签 = 10 种天气类型（晴/多云/阴/小雨/中雨/大雨/雷阵雨/雾/霾/雪）
        · 假设每种天气在 20 项指标上有一套固定的「偏高/偏低」画像
        · sep   : 各类画像之间的差异强度，越小越难分（0.7 时准确率约 86%）
        · sigma : 单次观测的噪声，越大越难分

    返回的两个 loader 里：
        xb : (64, 20) float32   一批 64 条、每条 20 项指标
        yb : (64,)    int64     每条的天气类别编号 0~9
    """
    rng = np.random.default_rng(seed)

    # ① 10 种天气的「画像」：20 维的 ±1 组合，表示各项指标偏高还是偏低
    centers = rng.choice([-1.0, 1.0], size=(C, n_feat)) * sep

    # ② 随机抽标签
    y = rng.integers(0, C, size=N)

    # ③ 特征 = 该类画像 + 观测噪声
    x = centers[y] + sigma * rng.normal(0.0, 1.0, size=(N, n_feat))
    x = x.astype(np.float32)

    # ④ 切分 80% / 20%
    idx = rng.permutation(N)
    k = int(0.8 * N)
    tr, te = idx[:k], idx[k:]

    train_loader = DataLoader(MulticlassDataset(x[tr], y[tr]), shuffle=True,  batch_size=64)
    test_loader = DataLoader(MulticlassDataset(x[te], y[te]), shuffle=False, batch_size=64)

    return train_loader, test_loader

# Module
class Multi_Classifier(nn.Module):
    def __init__(self,input,hidden1,hidden2,output):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input,hidden1),
            nn.ReLU(),
            nn.Linear(hidden1,hidden2),
            nn.ReLU(),
            nn.Linear(hidden2,output)
            # 此处省略nn.softmax，后面用CrossEntropyLoss
        )
    def forward(self,x):
        return self.layers(x)
    def predict(self,x):
        out = self.forward(x) # (N,C)
        return out.argmax(dim = 1) # (N,)
    # nn.Linear输出的是torch.tensor，参数用dim

def evaluate_loss(model,criterion,loader,device):
    l = 0
    total = 0
    for xb,yb in loader:
        xb,yb = xb.to(device),yb.to(device)
        out = model(xb)
        loss = criterion(out,yb)
        l += loss.item() * len(xb)
        total += len(xb)
    return l / total

def evaluate_accuracy(model,device,loader):
    total = 0
    count = 0
    for xb,yb in loader:
        xb,yb = xb.to(device),yb.to(device)
        out = model.predict(xb)
        total += len(out)
        count += (out == yb).sum().item()
    return count / total

def fit(model,device,num_epochs,criterion,optimizer,train_loader,test_loader):
    for epoch in range(num_epochs):
        model.train()
        for xb,yb in train_loader:
            xb,yb = xb.to(device),yb.to(device)
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out,yb)
            loss.backward()
            optimizer.step()
        # 整个样本集过了10遍，进行一次阶段性评估
        if (epoch + 1) % 10 == 0:
            model.eval()
            with torch.no_grad():
                train_loss = evaluate_loss(model,criterion,train_loader,device)
                test_loss = evaluate_loss(model,criterion,test_loader,device)
                accuracy = evaluate_accuracy(model,device,test_loader)
                print(f"epoch {epoch + 1},train loss:{train_loss:.4f},test loss:{test_loss:.4f},test accuracy:{accuracy:.4f}")

if __name__ == "__main__":
    num_epochs = 1000
    alpha = 1e-3
    train_loader,test_loader = fabricate_data()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = Multi_Classifier(20,256,512,10)
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=alpha, weight_decay=1e-2)

    fit(model,device,num_epochs,criterion,optimizer,train_loader,test_loader)


