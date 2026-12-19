"""
这里是基于Transformer架构的翻译模型，包含完整的Encoder - Decoder，这里书写完整的架构设计。

模块都来自于plugins.py和attention_classes.py

"""

import numpy as np
import torch
import torch.nn as nn

from token import PAD_ID,BOS_ID,EOS_ID
from plugins import PositionEncoding
from attention_classes import Self_Attention_Layer,Multi_Head_Attention_Layer,projection



class Encoder(nn.Module):
    def __init__(self,embedding_dim,num_heads,QK_size,linear_size):
    #直接写 attention 部分
        super().__init__()
        # 输入进去的是(B,Tx,embedding_dim)
        self.attention = Multi_Head_Attention_Layer(
            num_heads = num_heads,
            input_dims = (embedding_dim, embedding_dim, embedding_dim),
            QK_size = QK_size,
            V_size=embedding_dim,
            linear_size=linear_size,
            combine_size=embedding_dim
            )
        # 一个多头注意力取得的是(B,V)，一整个句子就是(B,Tx,V)
        self.norm1 = nn.LayerNorm(embedding_dim)
        self.norm2 = nn.LayerNorm(embedding_dim)
        self.ffn = projection(embedding_dim,4 * embedding_dim,embedding_dim)        

    def forward(self,sequence):
        out = self.attention((sequence, sequence, sequence)) 
        # out:(B,Tx,V)
        sequence = self.norm1(out + sequence)

        out = self.ffn(sequence) 
        sequence = self.norm2(out + sequence)        

        return sequence # (B,embedding_dim)

class Decoder(nn.Module):
    def __init__(self,heads,embedding_dim,qk,linear):
        # heads qk linear设为长度为2的列表
        super().__init__()
        self.atten0 = Multi_Head_Attention_Layer(
            num_heads = heads[0],
            input_dims = (embedding_dim, embedding_dim, embedding_dim),
            QK_size = qk[0],
            V_size=embedding_dim,
            linear_size=linear[0],
            combine_size=embedding_dim
        )
        self.atten1 = Multi_Head_Attention_Layer(
            num_heads = heads[1],
            input_dims = (embedding_dim, embedding_dim, embedding_dim),
            QK_size = qk[1],
            V_size=embedding_dim,
            linear_size=linear[1],
            combine_size=embedding_dim
        ) # encoder的输出也是embedding维度的，所以这里input_dims不影响
        self.norm1 = nn.LayerNorm(embedding_dim)
        self.norm2 = nn.LayerNorm(embedding_dim)
        self.norm3 = nn.LayerNorm(embedding_dim)
        self.ffn = projection(embedding_dim,4 * embedding_dim,embedding_dim) 

    def forward(self,encoder_states,after_ids,source_mask = None):
        # after_ids：已经加入位置编码的英文词向量 (B,Ty,embedding_dim)
        # encoder_states：Encoder对中文的全部理解

        x = after_ids
        # 第一层的掩码：假设译文完整句子是 <BOS> I LOVE CATS <EOS>
        """
        after_ids[0][0] → BOS 的向量   ← 它是「query 0」
        after_ids[0][1] → I   的向量   ← 它是「query 1」
        after_ids[0][2] → love 的向量  ← 它是「query 2」
        我们要做的就是：
        当after_ids[0][0]进入时，它看不到after_ids[0][1,2]
        当after_ids[0][1]进入时，它看不到after_ids[0][2]

        但是x毕竟就这一份训练样本，不可以用mask破坏，所以只能修改注意力。

        当一整个句子after_ids[0] (Ty,embdding_dim)进入时：
        它会先进入注意力层进行正常的打分，打分的结果是：
        比如我们取出一个中心词x来打分，q_x (embedding_dim,) 上下文长度为C，k = (C,embedding_dim)，然后qx和每一个k进行数量积，获得的就是维度为C的向量。

        所以一整个句子，scores的维度就是(Ty * C)
        为了改变注意力，我需要手动修改scores。这个结构的含义是：
        
        其中1表示应当考虑，0表示不应当考虑。

          上下文 <BOS>  I   LOVE CATS <EOS>       
        中心词
        <BOS>     1    0    0    0     0
         I        1    1    0    0     0
        LOVE      1    1    1    0     0
        CATS      1    1    1    1     0
        <EOS>         not impossible

        这个表就写清楚，哪些词的计算结果不应该写进注意力，哪些应该。
        使用mask的思路就是修改scores矩阵，把不该考虑的部分写成-inf，然后softmax。

        我们在train_loader的实践中，把训练数据设计为错一位，保证上面的词预测下面的词语，所以Ty = 4.
        """
        Ty = x.size(1) # 序列长度
        casual_mask = torch.ones(
            Ty,Ty,dtype=bool,device=x.device).tril() 
        # attention的行为是：保留这里的mask的所有数值，未被保护的设为-inf
        out = self.atten0((x,x,x),mask = casual_mask)
        x = self.norm1(x + out)

        memory_mask = None if source_mask is None else source_mask.unsqueeze(1)
        out = self.atten1((x, encoder_states, encoder_states), mask=memory_mask)
        # 这个mask是交叉注意力用的中文填充掩码，它告诉每个英文位置，Encoder 输出的 memory 里，哪些位置是真正的中文 token，哪些位置是为了凑齐批次长度加的 <pad>。
        x = self.norm2(x + out)  # (B, Ty, D)

        return self.norm3(x + self.ffn(x))  # (B, Ty, D)

class Translator(nn.Module):
    # 词汇ID表 -- 词汇向量表 -- PositionEncoding 
    # 附带上Encoder和Decoder
    def __init__(self,input_size,embedding_dim):
        self.embed = nn.Embedding(input_size,embedding_dim,padding_idx=PAD_ID)
        self.pos_enc = PositionEncoding()
