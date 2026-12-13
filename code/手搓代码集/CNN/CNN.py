import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms

# 默认这是一个多分类任务
# <图片，标签>，其中图片是 rgb 图像，l*w*channels 的一个矩阵；标签使用长整型
#
# ★ 注意 PyTorch 的顺序是 (channels, H, W)，不是 (H, W, channels)。
#   所以 x 的形状是 (N, C, H, W)，单张图 x[i] 是 (C, H, W)。

# 每个数据集的基本信息：通道数、尺寸、归一化常数、类别数
DATASETS = {
    'MNIST': dict(cls=datasets.MNIST, channels=1, size=28, n_class=10,
                  mean=(0.1307,), std=(0.3081,)),
    'CIFAR10': dict(cls=datasets.CIFAR10, channels=3, size=32, n_class=10,
                    mean=(0.4914, 0.4822, 0.4465), std=(0.2023, 0.1994, 0.2010)),
    # Fashion-MNIST：和 MNIST 同尺寸（28×28 灰度），但内容是服饰，明显更难
    # （简单 CNN 约 91%，MNIST 是 99%）。数据集只有约 30 MB，下载快。
    'FashionMNIST': dict(cls=datasets.FashionMNIST, channels=1, size=28, n_class=10,
                         mean=(0.5,), std=(0.5,)),
}


class Mydataset(Dataset):
    """把一个 (N, C, H, W) 的 numpy 数组包成 Dataset。

    这个类现在用不上了（torchvision 已经给了 Dataset），
    但保留着——以后要喂自己的数据还得靠它。
    """
    def __init__(self, x, y):
        self.x = torch.as_tensor(x, dtype=torch.float32)   # (N, C, H, W)
        self.y = torch.as_tensor(y, dtype=torch.long)      # (N,)
    def __len__(self):
        # 整个数据集的长度
        return len(self.y)
    def __getitem__(self, i):
        # 取出数据集的单元
        return self.x[i], self.y[i]


def fabricate_data(name='MNIST', batch_size=64, root=None, num_workers=0):
    """真正的手写数字识别：MNIST（28×28 灰度，10 类，6 万训练 / 1 万测试）。

    换成 'CIFAR10' 就是彩色图像分类（32×32，含飞机/汽车/鸟/猫/狗等 10 类）。

    ★ 归一化常数不要随便填。MNIST 的 (0.1307, 0.3081) 是全训练集的均值和标准差；
      CIFAR-10 的三个数是对应 R/G/B 三个通道的。用错会让训练变慢甚至不收敛。
    """
    if root is None:
        root = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')

    info = DATASETS[name]
    tf = transforms.Compose([
        transforms.ToTensor(),                              # PIL → (C,H,W)，并缩放到 [0,1]
        transforms.Normalize(info['mean'], info['std']),    # 减均值除标准差
    ])

    # ★ download=True：第一次会自动下载到 ./data（MNIST 约 11 MB）
    ds_train = info['cls'](root, train=True,  download=True, transform=tf)
    ds_test = info['cls'](root, train=False, download=True, transform=tf)

    train_loader = DataLoader(ds_train, batch_size=batch_size,
                              shuffle=True, num_workers=num_workers)
    test_loader = DataLoader(ds_test, batch_size=512,
                             shuffle=False, num_workers=num_workers)
    return train_loader, test_loader


class CNN(nn.Module):
    # 这是最基础的 CNN，包含卷积层，池化层和 FC
    #
    # ★ 关于"inputsize 必须提前设定好，是不是不利于泛化？"
    #
    #   取决于池化方式，有两条路：
    #
    #   路线 A（本类采用）：Conv → MaxPool → flatten
    #       展平维度 = out_channels × (H/2) × (W/2)，跟输入尺寸【强相关】。
    #       → 必须知道输入多大，换尺寸就得改 FC 层。不利于泛化。
    #
    #   路线 B：Conv → AdaptiveAvgPool2d(1) → flatten
    #       展平维度 = out_channels，与输入尺寸无关。
    #       → 代价：丢掉位置信息（只保留"有什么"，不保留"在哪里"）。
    #
    #   实测过：在"亮块在哪"的任务上，B 只有 0.30，A 能到 1.00。
    #   但图像分类恰恰是"图里有什么"，所以 ResNet 敢用 GAP。
    def __init__(self, in_channels, out_channels, f, s, p, in_h, in_w, hid, out):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=f, stride=s, padding=p),
            nn.BatchNorm2d(out_channels),      # 参数是上一层的输出通道数
            nn.ReLU(),                          # ReLU 放在归一化后面
            nn.MaxPool2d(2),
        )

        # 不要手填 magic number，按卷积公式算出来：
        #   卷积输出边长 = (输入边长 + 2×padding − kernel) / stride + 1
        h1 = (in_h + 2 * p - f) // s + 1
        w1 = (in_w + 2 * p - f) // s + 1
        h2, w2 = h1 // 2, w1 // 2              # MaxPool2d(2) 再减半
        n_flat = out_channels * h2 * w2

        self.fc = nn.Sequential(
            nn.Linear(n_flat, hid),
            nn.BatchNorm1d(hid),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hid, out),
        )

    def forward(self, x):
        out = self.conv(x)
        # torch.flatten(out) 会把【整个 batch】压成一维，
        # 必须指定从第 1 维开始展平，保留 batch 维。
        out = torch.flatten(out, 1)
        return self.fc(out)

    def predict(self, x):  # 返回种类
        with torch.no_grad():
            result = self.forward(x)
            # 要沿 dim=1（类别维）取 argmax，否则整批只返回一个数。
            return torch.argmax(result, dim=1)

class ResidualBlock(nn.Module):
    """基本残差块：conv → BN → ReLU，然后和输入相加。

    ★ 你原来的版本有 4 处问题，改法写在下面：

    ① padding_mode='same' 必须配 padding='same' 才生效，
       只写 padding_mode 的话 padding 还是 0，尺寸会变小。
       这里改成 padding=f//2（k=3 时就是 1，效果等同 same），更通用。

    ② 致命：原来的 self.f 里带了 MaxPool2d(2)，于是 f(x) 只有 x 的一半大，
       x + f(x) 直接 shape mismatch。**池化必须挪到残差相加【之后】。**

    ③ 通道数变了（in=3 → out=16）时，x 和 f(x) 通道数不同，也加不了。
       标准做法：旁路加一个 1×1 卷积，把 x 映射到同样的通道数。

    ④ 原来的签名要求 in_h/in_w，但函数体里根本没用，调用时还得传——
       已删掉，少两个参数。

    注：真正的 ResNet 基本块是【两层】卷积，这里用一层也能跑，
        但那样"残差"的意义会弱一些。想更接近原版可以再加一层 conv+BN。
    """
    def __init__(self, in_channels, out_channels, f=3):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=f, padding=f // 2),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
        )
        # 通道数相同 -> 直接相加；不同 -> 用 1×1 卷积把旁路投影过去
        self.shortcut = (nn.Identity() if in_channels == out_channels
                         else nn.Conv2d(in_channels, out_channels, kernel_size=1))

    def forward(self, x):
        return self.conv(x) + self.shortcut(x)

class Resnet(nn.Module):

    def __init__(self,in_channels,out_channels,in_h,in_w,hid,out):
        super().__init__()
        self.conv = nn.Sequential(
            ResidualBlock(in_channels, 16, 3),
            # ★ 池化放在残差块【外面】：块内相加时尺寸必须一致
            nn.MaxPool2d(2),
            ResidualBlock(16, out_channels, 3),
            nn.MaxPool2d(2),
        )
        # 到达这里以后，通道变为 out_channels，边长为原图 //4

        h,w = in_h // 4,in_w // 4
        n_flat = h * w * out_channels

        self.fc = nn.Sequential(
            nn.Linear(n_flat, hid),
            nn.BatchNorm1d(hid),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hid, out),
        )

    def forward(self, x):
        out = self.conv(x)
        # torch.flatten(out) 会把【整个 batch】压成一维，
        # 必须指定从第 1 维开始展平，保留 batch 维。
        out = torch.flatten(out, 1)
        return self.fc(out)

    def predict(self, x):  # 返回种类
        with torch.no_grad():
            result = self.forward(x)
            # 要沿 dim=1（类别维）取 argmax，否则整批只返回一个数。
            return torch.argmax(result, dim=1)



def evaluate_loss(model, device, loader, criterion):
    l, total = 0.0, 0
    model.eval()
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            out = model(xb)
            loss = criterion(out, yb)
            l += loss.item() * len(yb)
            total += len(yb)
    return l / total


def evaluate_accuracy(model, device, loader):
    success, total = 0, 0
    model.eval()
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            out = model.predict(xb)
            success += (out == yb).sum().item()
            total += len(yb)
    return success / total


def fit(model, device, criterion, optimizer, train_loader, test_loader, num_epochs):
    for epoch in range(num_epochs):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()

        test_loss = evaluate_loss(model, device, test_loader, criterion)
        train_loss = evaluate_loss(model, device, train_loader, criterion)
        test_acc = evaluate_accuracy(model, device, test_loader)
        print(f"epoch {epoch + 1:3d} | train_loss {train_loss:.4f} "
              f"| test_loss {test_loss:.4f} | acc {test_acc:.4f}")


def main():
    name = 'MNIST'          # 换成 'CIFAR10' 就是彩色图像分类
    info = DATASETS[name]

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"device: {device} | dataset: {name} "
          f"({info['channels']}ch, {info['size']}x{info['size']}, {info['n_class']} classes)")

    train_loader, test_loader = fabricate_data(name)
    print(f"train batches = {len(train_loader)}, test batches = {len(test_loader)}")

    alpha = 1e-3             # 真数据比玩具数据难，学习率调小一点
    num_epochs = 10
    _lambda = 1e-4           # Adam 的 weight_decay 是耦合 L2，别给太大

    # 想对比就把 USE 换成 'CNN' 或 'Resnet'
    USE = 'Resnet'
    if USE == 'Resnet':
        model = Resnet(in_channels=info['channels'], out_channels=32,
                       in_h=info['size'], in_w=info['size'],
                       hid=128, out=info['n_class'])
    else:
        model = CNN(in_channels=info['channels'], out_channels=32, f=3, s=1, p=1,
                    in_h=info['size'], in_w=info['size'], hid=128, out=info['n_class'])
    n_param = sum(p.numel() for p in model.parameters())
    print(f"model = {USE} | 参数量 = {n_param:,}")
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=alpha, weight_decay=_lambda)

    fit(model, device, criterion, optimizer, train_loader, test_loader, num_epochs)

    final_acc = evaluate_accuracy(model, device, test_loader)
    print(f"\n最终测试准确率: {final_acc:.4f}")


if __name__ == "__main__":
    main()
