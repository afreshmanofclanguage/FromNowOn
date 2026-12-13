import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms

# 复用 CNN.py 里已经写好的数据加载和训练/评估函数（不重复造轮子）
from CNN import fabricate_data, DATASETS, evaluate_loss, evaluate_accuracy, fit


def same_conv(in_channels, out_channels, f):
    """f×f 卷积 + BN + ReLU，保持空间尺寸不变（stride=1）。

    ★ 修复：padding 必须是【整数】。(f-1)/2 在 Python 3 里是浮点数
      （比如 f=3 得到 1.0），Conv2d 会直接报
      "padding should be int or tuple of ints"。要用整除 //。
    """
    layer = nn.Sequential(
        nn.Conv2d(in_channels, out_channels, padding=(f - 1) // 2, stride=1, kernel_size=f),
        nn.BatchNorm2d(out_channels),
        nn.ReLU()
    )
    return layer


def conv(in_channels, out_channels, f):
    layer = nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=f),
        nn.BatchNorm2d(out_channels),
        nn.ReLU()
    )
    return layer  # s = 1, p = 0


class InceptionBlock(nn.Module):
    def __init__(self, in_channels, out1, out2, out3, out4, bottle2, bottle3):
        # 每一个块内都是四个路径：1x1 3x3 5x5 maxpool
        super().__init__()
        self.f1 = same_conv(in_channels, out1, 1)
        self.f2 = nn.Sequential(
            same_conv(in_channels, bottle2, 1),
            same_conv(bottle2, out2, 3)
        )
        self.f3 = nn.Sequential(
            same_conv(in_channels, bottle3, 1),
            same_conv(bottle3, out3, 5)
        )
        self.f4 = nn.Sequential(
            nn.MaxPool2d(kernel_size=3, padding=1, stride=1),
            # f=3, p=1, s=1 的 same pooling，不改变通道数（所以后面还要接 1×1 改通道）
            same_conv(in_channels, out4, 1)
        )
        # 每个分支产生一个三维张量，形状 [batch_size, channels, height, width]
        self.out_channels = out1 + out2 + out3 + out4

    def forward(self, x):
        o1 = self.f1(x)
        o2 = self.f2(x)
        o3 = self.f3(x)
        o4 = self.f4(x)
        return torch.cat([o1, o2, o3, o4], dim=1)
    # dim=1，按照 channels 维度拼接起来


class InceptionNet(nn.Module):
    def __init__(self, in_channels, out_channels, in_h, in_w):
        super().__init__()
        # 先进行 2 个大卷积 + 池化 → 再接入若干个 InceptionBlock → 最后接入 FC 做分类

        # 两个块的输出通道，从参数里算出来，避免后面写死 256 这种魔法数字
        b1 = (16, 32, 48, 96, 16, 16)     # out1, out2, out3, out4, bottle2, bottle3
        b2 = (16, 48, 64, 128, 16, 16)
        c1 = sum(b1[:4])                  # 192
        c2 = sum(b2[:4])                  # 256

        self.f1 = nn.Sequential(
            conv(in_channels, 32, 3),
            # s=1 p=0 → h、w 各 -2
            conv(32, 64, 5),
            # s=1 p=0 → h、w 各 -4（累计 -6）

            nn.MaxPool2d(2), #  尺寸减半
            
            InceptionBlock(64, *b1),      # 64 → 192
            InceptionBlock(c1, *b2),      # 192 → 256

            nn.MaxPool2d(2),              # ★ 第二次降采样：11×11 → 5×5
        )

        # 一步一步算空间尺寸，顺手避开 "// 和 * 同优先级" 那个坑
        h, w = in_h - 6, in_w - 6    # 前面两个无 padding 的卷积：各缩 2 和 4
        h, w = h // 2, w // 2        # 第一个 MaxPool2d(2)
        h, w = h // 2, w // 2        # 第二个 MaxPool2d(2)
        n_flatten = h * w * c2

        self.f2 = nn.Sequential(
            nn.Linear(n_flatten, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, c2),
            nn.BatchNorm1d(c2),
            nn.ReLU(),
            nn.Dropout(0.3),
            # ★ 修复：原写法 nn.Linear(out_channels) 少了 in_features，会报
            #   "Linear.__init__() missing 1 required positional argument"。
            #   上一层输出是 c2（=256）个特征。
            nn.Linear(c2, out_channels)
        )

    def forward(self, x):
        out = self.f1(x)
        # ★ 修复：torch.flatten 的参数叫 start_dim，没有 dims 这个关键字
        #   （写成 dims=1 会报 unexpected keyword argument）。
        out = torch.flatten(out, 1)
        return self.f2(out)

    def predict(self, x):
        with torch.no_grad():
            return torch.argmax(self.forward(x), dim=1)


def main():
    name = 'MNIST'          # 换成 'CIFAR10' 就是彩色图像分类
    info = DATASETS[name]

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"device: {device} | dataset: {name} "
          f"({info['channels']}ch, {info['size']}x{info['size']}, {info['n_class']} classes)")

    train_loader, test_loader = fabricate_data(name)

    model = InceptionNet(in_channels=info['channels'],
                         out_channels=info['n_class'],
                         in_h=info['size'], in_w=info['size']).to(device)
    print(f"参数量 = {sum(p.numel() for p in model.parameters()):,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

    fit(model, device, criterion, optimizer, train_loader, test_loader, num_epochs=5)

    print(f"\n最终测试准确率: {evaluate_accuracy(model, device, test_loader):.4f}")


if __name__ == "__main__":
    main()
