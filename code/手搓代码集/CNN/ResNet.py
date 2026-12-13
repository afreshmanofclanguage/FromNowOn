# -*- coding: utf-8 -*-
"""标准 ResNet —— 严格按 He et al. 2015 的结构写。

和 CNN.py 里那个 Resnet 的差别，见文件末尾的对照表。

复用 CNN.py 里的数据加载和评估函数（说明模块化写法的好处）。
"""
import torch
import torch.nn as nn

from CNN import fabricate_data, DATASETS, evaluate_loss, evaluate_accuracy, fit

##################################################

def conv3x3(in_planes, out_planes, stride=1):
    """3×3 卷积，padding=1 保证 stride=1 时尺寸不变。

    ★ 标准做法里 Conv 不带 bias —— 后面紧跟 BN，bias 会被 BN 的 beta 取代，
      多一个 bias 是纯浪费参数。
    """
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride,
                     padding=1, bias=False)


def conv1x1(in_planes, out_planes, stride=1):
    """1×1 卷积，用来在 shortcut 上做【通道变换 + 降采样】。"""
    return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)


class BasicBlock(nn.Module):
    """标准残差基本块（ResNet-18/34 用这个）。

        x ──┬── conv3x3 ── BN ── ReLU ── conv3x3 ── BN ──┐
            │                                            + ── ReLU ── out
            └──────────── shortcut（Identity 或 1×1 conv）┘

    三个要点：
      ① **两个** 3×3 卷积，不是一个
      ② 第二层 BN 之后【先相加，再 ReLU】
      ③ 降采样靠 conv 的 stride=2，块内【没有】池化层
    """
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super().__init__()
        self.conv1 = conv3x3(inplanes, planes, stride)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(planes, planes)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        # 旁路：通道数或尺寸变了，就要先投影
        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity          # ★ 相加发生在【第二个 BN 之后、ReLU 之前】
        out = self.relu(out)
        return out


class ResNet(nn.Module):
    """标准 ResNet。layers=(2,2,2,2) 就是 ResNet-18，(3,4,6,3) 是 ResNet-34。"""

    def __init__(self, block, layers, num_classes=10, in_channels=1):
        super().__init__()
        self.inplanes = 64

        # ---- stem：大卷积 + 一次池化，这是全网络【唯一】的池化层 ----
        self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3,
                               bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # ---- 四个 stage，尺寸每次减半、通道翻倍 ----
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)

        # ---- 全局平均池化 + 一个 FC ----
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(512 * block.expansion, num_classes)

        self._init_weights()

    def _make_layer(self, block, planes, blocks, stride=1):
        """堆叠若干个 block；只有第一个 block 负责降采样。"""
        downsample = None
        # 什么时候需要给 shortcut 加投影？
        #   stride != 1（尺寸要变）或 通道数要变 —— 这两种情况 x 和 F(x) 加不到一起
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                conv1x1(self.inplanes, planes * block.expansion, stride),
                nn.BatchNorm2d(planes * block.expansion),
            )

        layers = [block(self.inplanes, planes, stride, downsample)]
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes))
        return nn.Sequential(*layers)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)              # (B, 512, 1, 1)
        x = torch.flatten(x, 1)          # (B, 512)
        x = self.fc(x)                   # (B, num_classes)
        return x

    def predict(self, x):
        with torch.no_grad():
            return torch.argmax(self.forward(x), dim=1)




def resnet18(num_classes=10, in_channels=1):
    return ResNet(BasicBlock, [2, 2, 2, 2], num_classes=num_classes, in_channels=in_channels)


def resnet34(num_classes=10, in_channels=1):
    return ResNet(BasicBlock, [3, 4, 6, 3], num_classes=num_classes, in_channels=in_channels)

#################################


def main():
    import torch.optim as optim

    name = 'MNIST'
    info = DATASETS[name]
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"device: {device} | dataset: {name}")

    train_loader, test_loader = fabricate_data(name)

    model = resnet18(num_classes=info['n_class'], in_channels=info['channels']).to(device)
    print(f"ResNet-18 参数量 = {sum(p.numel() for p in model.parameters()):,}")

    # 看一下特征图尺寸怎么变的
    # ★ 必须切到 eval()：训练模式下 BN 要求每个通道至少有 2 个值，
    #   而 batch=1、空间又只剩 1×1 时会直接报错。
    model.eval()
    with torch.no_grad():
        t = torch.zeros(1, info['channels'], info['size'], info['size'], device=device)
        print(f"  输入 {tuple(t.shape)}")
        t = model.maxpool(model.relu(model.bn1(model.conv1(t))))
        print(f"  stem 后 {tuple(t.shape)}")
        for i, layer in enumerate([model.layer1, model.layer2, model.layer3, model.layer4], 1):
            t = layer(t)
            print(f"  layer{i} 后 {tuple(t.shape)}")
        print(f"  GAP 后 {tuple(model.avgpool(t).shape)}")

    # MNIST 只有 28×28，ResNet-18 的 1100 万参数会很快过拟合，5 轮足够看出效果
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    fit(model, device, criterion, optimizer, train_loader, test_loader, num_epochs=5)

    print(f"\n最终测试准确率: {evaluate_accuracy(model, device, test_loader):.4f}")


if __name__ == "__main__":
    main()


# ============================================================================
# 你的版本 vs 标准版：五处关键差异
# ============================================================================
#
# | 项目         | 你写的                          | 标准 ResNet-18              | 为什么要改 |
# |--------------|--------------------------------|-----------------------------|-----------|
# | 块内卷积数     | 1 层                           | 2 层 3×3                     | 一层做不出"两层变换再回加"的残差 |
# | 块内池化       | MaxPool2d(2) 放在块里          | **块里没有池化**            | 池化会让 x 和 F(x) 尺寸不同，加不了 |
# | 降采样方式     | 靠池化                         | **靠 conv 的 stride=2**     | 降采样同时还能学参数，比暴力取最大信息更多 |
# | 相加后的激活   | 直接返回，没有 ReLU            | **相加后要 ReLU**           | 不加 ReLU 就不是原始的 ResNet 形式 |
# | 通道变化       | 没处理（3→16 直接加）           | **shortcut 加 1×1 conv**    | 通道数不同无法相加 |
# | 分类头         | Linear(n_flat, 128) 两层       | **GAP + 单个 Linear**       | 参数量从百万级降到 5 千，还不受输入尺寸限制 |
#
# 另外两点小事：
#   · 标准版 Conv 不带 bias（后面紧跟 BN，bias 冗余）
#   · 用了 Kaiming 初始化，而不是 PyTorch 默认的均匀分布
