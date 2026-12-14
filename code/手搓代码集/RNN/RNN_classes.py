import torch
import torch.nn as nn
from RNN_full import BOS_ID, EOS_ID, PAD_ID

class MySimpleRNN(nn.Module):
    def __init__(self,vocab_size,embedding_dim,hidden_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size,embedding_dim,padding_idx = PAD_ID) 
        # 建立一个词汇向量表， V * embedding_dim <PAD>的记号设计为PAD_ID。
        # 词汇向量表可以接受Batch个encode过的句子  (Batch * Tx)，转换为Batch * Tx * embedding_dim
        self.rnn = nn.RNN(embedding_dim,hidden_size,batch_first=True)
        # 在这里默认是单向单层RNN，输出有state和hidden
        # 隐藏状态的数量是Tx，维度数是hidden_size
        self.fc = nn.Linear(hidden_size,vocab_size) # 接受每一个状态a<i>，输出y<i>
        # 输出维度变为词汇表的长度，方便解读成一个词语
    
    def forward(self,token_ids,hidden = None):
        embed = self.embedding(token_ids) # 获得词汇向量
        state,hidden = self.rnn(embed,hidden)
        logits = self.fc(state)
        logits[..., [PAD_ID, BOS_ID]] = -torch.inf
        return logits, hidden
        # logits: (B, T, V)，hidden: (1, B, hidden_size)

class MyGRU(nn.Module):
    def __init__(self,vocab_size,embedding_dim,hidden_size):
        super().__init__()
        # 只需要把nn.RNN改成nn.GRU即可完工，因此架构还是一样的，embedding -- GRU -- fc
        self.embedding = nn.Embedding(vocab_size,embedding_dim,padding_idx=PAD_ID)
        self.gru = nn.GRU(embedding_dim,hidden_size,batch_first=True)
        self.fc = nn.Linear(hidden_size,vocab_size)
    def forward(self,token_ids,hidden = None):
        sequences = self.embedding(token_ids)
        state,hidden = self.gru(sequences,hidden)
        logits = self.fc(state)
        logits[..., [PAD_ID, BOS_ID]] = -torch.inf
        return logits, hidden

class MyLSTM(nn.Module):
    # 因此架构还是一样的，embedding -- LSTM -- fc
    def __init__(self,vocab_size,embedding_dim,hidden_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size,embedding_dim,padding_idx=PAD_ID)
        self.lstm = nn.LSTM(embedding_dim,hidden_size,batch_first = True)
        self.fc = nn.Linear(hidden_size,vocab_size)

    def forward(self,token_ids,hidden = None):
        sequences = self.embedding(token_ids)
    # 请注意:LSTM返回的参数是 state,(hidden,c)，左边是一个向量，右边是一个元组。
    # 这样的好处是，把hidden看成两个东西，和GRU SimpleRNN兼容，和testbench互不干扰。
        state,(hidden,c) = self.lstm(sequences,hidden)
        logits = self.fc(state)
        logits[..., [PAD_ID, BOS_ID]] = -torch.inf
        return logits, (hidden,c)

        