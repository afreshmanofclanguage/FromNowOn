import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms

def conv(in_channels,out_channels,f,s = 1,p = 0,g = 1):
    # ★ 拼写错误：nn.Sequantial -> nn.Sequential
    # ★ ReLU -> ReLU6：MobileNet 原版用 ReLU6（截断到 [0,6]），配合定点量化部署
    layer = nn.Sequential(
            nn.Conv2d(in_channels,out_channels,f,s,p,groups = g,bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU6(inplace=True)
    )
    return layer

def linear(in_features,out_features,p):
    layer = nn.Sequential(
        nn.Linear(in_features,out_features),
        nn.BatchNorm1d(out_features),
        nn.ReLU(),
        nn.Dropout(p) 
    )
    return layer

class MobileBlock(nn.Module):
    # 首先按照通道，3*3独立卷积，再堆叠起来；
    # 然后1*1*nc卷积改变通道数量
    def __init__(self,in_channels,out_channels,s = 1):
        super().__init__()
        self.conv = conv(in_channels,in_channels,3,g = in_channels)
        self.conv1x1 = conv(in_channels,out_channels,1)

    def forward(self,x):
        return self.conv1x1(self.conv(x))

class MobileNet(nn.Module):
    def __init__(self,in_channels,out,in_h,in_w):
        super().__init__()
        # 先进行两次大卷积，再池化一次，再接入3个MobileNet，再池化一次，再连接fc
        # 一个卷积后，尺寸减少f-1
        self.conv = nn.Sequential(
            conv(in_channels,16,3), # - 2
            conv(16,32,5), # -4

            nn.MaxPool2d(2), # 尺寸缩小2*2

            # 一个mobile以后，一个尺寸减少2
            MobileBlock(32,64), # -2
            MobileBlock(64,128), # -2
            MobileBlock(128,256), # -2
            nn.MaxPool2d(2) # 尺寸缩小2*2
        )

        fc_h = ((in_h-6) // 2 - 6) // 2
        fc_w = ((in_w-6) // 2 - 6) // 2
        n_flatten = fc_h * fc_w * 256

        self.fc = nn.Sequential(
            # ★ linear 需要 3 个参数（含 dropout 概率），原来只传了 2 个
            linear(n_flatten,128,0.3),
            linear(128,256,0.3),
            nn.Linear(256,out)
        )

    def forward(self,x):
        x = self.conv(x)
        return self.fc(torch.flatten(x,start_dim=1))
        
    def predict(self,x):
        with torch.no_grad():
            result = self.forward(x)
        # result是张量，它是[batch,category]维的
        return torch.argmax(result,dim =1)


# ============================================================================
# 测试代码：换成 CIFAR-10（32×32 彩色自然图像，10 类，5 万训练 / 1 万测试）
# ============================================================================
from CNN import fabricate_data, DATASETS, evaluate_accuracy, fit   # 复用已写好的数据/训练函数


def main():
    # Fashion-MNIST：28×28 灰度、10 类服饰，只 30 MB，下载快，且比 MNIST 难得多
    # （CIFAR-10 是 163 MB，网络差的时候下载要很久，需要时再把这里的名字改掉即可）
    name = 'FashionMNIST'
    info = DATASETS[name]

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"device: {device} | dataset: {name} "
          f"({info['channels']}ch, {info['size']}x{info['size']}, {info['n_class']} classes)")

    train_loader, test_loader = fabricate_data(name, batch_size=64)
    print(f"train batches = {len(train_loader)}, test batches = {len(test_loader)}")

    model = MobileNet(info['channels'], info['n_class'], info['size'], info['size']).to(device)
    print(f"MobileNet 参数量 = {sum(p.numel() for p in model.parameters()):,}")

    # 逐层形状走一遍（eval 模式，避免 BN 在 batch=1 时报错）
    model.eval()
    with torch.no_grad():
        t = torch.zeros(1, info['channels'], info['size'], info['size'], device=device)
        t = model.conv(t)
        print(f"  卷积部分输出: {tuple(t.shape)}  -> 展平 {t.numel():,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

    fit(model, device, criterion, optimizer, train_loader, test_loader, num_epochs=20)

    print(f"\n最终测试准确率: {evaluate_accuracy(model, device, test_loader):.4f}")


if __name__ == "__main__":
    main()