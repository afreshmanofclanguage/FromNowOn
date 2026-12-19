"""
这里用来书写各种注意力层
我们需要书写：自注意力层，多头注意力层，掩码多头注意力层
"""
import math
import numpy as np
import torch
import torch.nn as nn

def projection(input_size,hidden_size,output_size):
    return nn.Sequential(
        nn.Linear(input_size,hidden_size),
        nn.Tanh(),
        nn.Linear(hidden_size,output_size)
    )

class Self_Attention_Layer(nn.Module):
    """
    自注意力层。它需要接受相同or不同的句子，分别计算Q K V。
    注意：Decoder的设计中，第二层的Q作用于译文，K V 作用于对于Encoder发来的理解。Q K V并不总是作用于相同的句子。

    所以inputs最好是一个3元组(Q_seq,K_seq,V_seq)。
    它是最基本的模块，用来合成多头注意力层.

    输入：input_dims = (a,b,c) ,QK_size,V_size

    输出是本层的上下文向量c。

    """
    def __init__(self,input_dims,QK_size,V_size,linear_size):
        super().__init__()
        (q_dims,k_dims,v_dims) = input_dims
        self.Q = projection(q_dims,linear_size,QK_size)
        self.K = projection(k_dims,linear_size,QK_size)
        self.V = projection(v_dims,linear_size,V_size)

    def forward(self,inputs,mask = None):
        (q_in,k_in,v_in) = inputs
        # 设置上下文窗口长度为C
        q = self.Q(q_in) # (B,T,QK_size)
        k = self.K(k_in)  # (B,C,QK_size)
        v = self.V(v_in)  # (B,C,V_size)


        scores = q @ k.transpose(1, 2)          # (B, T, S)
        # 在这里，整句已经被扔进去计算了

        if mask is not None:
            scores = scores.masked_fill(~mask,float("-inf"))
        """
        这句话的意思是：计算一下这批句子的注意力，不考虑mask没盖住的部分。
        这样一来，cats <EOS>的证据强度很低，注意力直接归0.
        """
        
        scores = scores / math.sqrt(q.size(-1))
        probs = torch.softmax(scores, dim=-1)  # 每一行和为 1
        c = probs @ v                       # (B, T, V)

        return c  # (B, V)

        # masked_fill方法是Pytorch.Tensor自带的方法。
        """
            scores = torch.tensor(
                [[1., 2., 3.],
                [4., 5., 6.]]
            )
            mask = torch.ones(2, 3, dtype=torch.bool).tril()   # 下三角 True
            这里的mask是一个 0,1的下三角矩阵 2 * 3 ，他的结构为：
            [
                [1,0,0]
                [1,1,0]
            ]
            ~mask就是：
            [
                [0,1,1]
                [0,0,1]
            ]

            scores.masked_fill(~mask, float("-inf"))
            这个方法的含义是：给定掩码 ~mask，把值为1的部分用后面的值全覆盖。
        """

class Multi_Head_Attention_Layer(nn.Module):
    """
    多头注意力层，它就是多个单头并行工作。
    """
    def __init__(self,num_heads,input_dims,QK_size,V_size,linear_size,combine_size):
        super().__init__()
        self.multi_attention = nn.ModuleList([
                    Self_Attention_Layer(input_dims, QK_size, V_size, linear_size)
                    for _ in range(num_heads)
        ])
        length = V_size * num_heads

        self.combine = projection(length,combine_size,V_size)
        # num_heads个上下文向量通过一个FC映射出一个上下文向量，这就是多头注意力机制

    def forward(self,inputs,mask = None): 
    # (B,(q_seq,k_seq,v_seq))
        result = None
        for atten in self.multi_attention:
            if result is None:
                result = atten(inputs,mask) # (B,V)
            else:
                result = torch.cat([result,atten(inputs,mask)],dim = -1) # (B,n * V)
        return self.combine(result) # (B,V)

# Decoder中，在计算分数时，love 不应当看到其后面的cats 和 <EOS>的任何信息。
"""
但是Decoder的输入是一整个英文句子。我们没有办法一个一个词的扔进去，训练是并发的。Decoder接受的数据结构是：

一路是从底部传入的英文前缀表示，另一路是从左侧 Encoder 传过来的整句中文表示
"""
