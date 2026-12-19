"""
这里用来书写各种插件
比如说Position Encoding，add & Norm之类的
似乎add & norm不太方便成为一个层，我还是直接写进Encoder / Decoder中吧
"""
import numpy as np
import torch
import torch.nn as nn

class PositionEncoding(nn.Module):
    # 就只是执行了一个变换而已，没有任何可以学习的参数
    # 让嵌入向量同时包含位置信息
    # 但是出于设计的考虑，我们把它写成一个层，类似d于MaxPool2
    def __init__(self): 
        super().__init__()
    def forward(self,inputs): 
        # inputs是词向量，(B,embedding_dim)
        B,E_dims = inputs.shape()
        for row in range(B):
            i = 0
            flag = True # True:sin False: cos
            for p in range(E_dims):
                inputs[row][p] += self.triangle(p,flag,E_dims,i // 2)
                i += 1
                flag = False if flag is True else True

        return inputs
    def triangle(self,p,flag,d,i):
        N = 10000
        num = p / (N ** (2 * i / d)) 
        if flag:
            return np.sin(num)
        else:
            return np.cos(num)
        