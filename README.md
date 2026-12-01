# FromNowOn

时空数据补全方向的学习记录：**手写模型 + 学习笔记 + 实验曲线**。

所有模型都是**从零手写**的——只用 `nn.Linear` / `nn.Sequential` 这类基础模块，不调现成的模型库。

---

## 目录结构

```
FromNowOn/
├── code/
│   ├── 01_mf_completion.py            低秩矩阵补全（矩阵分解 + 核范数松弛）
│   └── 手搓代码集/
│       ├── pytorch_practise.py        二分类 MLP（从零搭训练循环）
│       ├── multiclass.py              多分类 MLP
│       ├── vectorization.py           向量化 vs for 循环的速度对比
│       ├── normalization.py           标准化
│       ├── AE.py                      自编码器（瓶颈维 = 数据秩）
│       ├── DAE.py                     降噪自编码器（滑窗 + 掩码，做补全）
│       ├── deepmatrixdegeneration.py  深度矩阵分解 DMF
│       └── Data_Completion_and_Prediction_System/
│           ├── MCS.py                 模拟群智感知数据 + 稀疏采样
│           ├── DMF.py                 解方程补全（训练阶段）
│           ├── NAR.py                 逐区域非线性自回归预测
│           ├── SDAE.py                堆叠降噪自编码器（空间校准）
│           └── MainSystem.py          三阶段流水线串联
├── notes/                             学习笔记（原理 + 踩坑）
├── progress/                          进度记录
└── figures/                           自己跑出来的实验曲线
```

---

## 环境

```
Python 3.13.5
torch 2.6.0+cu124
numpy / pandas / matplotlib
```

---

## 学习笔记

`notes/` 下：

- `阶段0_笔记.md` —— 问题直觉（矩阵语言、掩码、观测率）
- `第3层_深度学习.md` —— 深度学习基础对照表
- `PyTorch实践手册.md` —— 7 个练习 + 18 个踩坑记录 + 调试清单

`progress/学习进度.md` —— 按日期的进度记录，含每个阶段的结论和踩过的坑。
