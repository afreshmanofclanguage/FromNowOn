import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence
from RNN_full import BOS_ID, EOS_ID, PAD_ID

class MySimpleRNN(nn.Module):
    def __init__(self,vocab_size,embedding_dim,hidden_size,bidirectional=False):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size,embedding_dim,padding_idx = PAD_ID) 
        # 建立一个词汇向量表， V * embedding_dim <PAD>的记号设计为PAD_ID。
        # 词汇向量表可以接受Batch个encode过的句子  (Batch * Tx)，转换为Batch * Tx * embedding_dim
        self.rnn = nn.RNN(embedding_dim,hidden_size,batch_first=True,bidirectional=bidirectional)
        # bidirectional=True 时输出维度是 2*hidden_size（正向+反向拼接）
        self.fc = nn.Linear(hidden_size * (2 if bidirectional else 1),vocab_size)
        # 接受每一个状态a<i>，输出y<i>；输出维度变为词汇表的长度，方便解读成一个词语
    
    def forward(self,token_ids,hidden = None):
        embed = self.embedding(token_ids) # 获得词汇向量
        state,hidden = self.rnn(embed,hidden)
        logits = self.fc(state)
        logits[..., [PAD_ID, BOS_ID]] = -torch.inf
        return logits, hidden
        # logits: (B, T, V)，hidden: (num_dir, B, hidden_size)

class MyGRU(nn.Module):
    def __init__(self,vocab_size,embedding_dim,hidden_size,bidirectional=False):
        super().__init__()
        # 只需要把nn.RNN改成nn.GRU即可完工，因此架构还是一样的，embedding -- GRU -- fc
        self.embedding = nn.Embedding(vocab_size,embedding_dim,padding_idx=PAD_ID)
        self.gru = nn.GRU(embedding_dim,hidden_size,batch_first=True,bidirectional=bidirectional)
        self.fc = nn.Linear(hidden_size * (2 if bidirectional else 1),vocab_size)
    def forward(self,token_ids,hidden = None):
        sequences = self.embedding(token_ids)
        state,hidden = self.gru(sequences,hidden)
        logits = self.fc(state)
        logits[..., [PAD_ID, BOS_ID]] = -torch.inf
        return logits, hidden

class MyLSTM(nn.Module):
    # 因此架构还是一样的，embedding -- LSTM -- fc
    def __init__(self,vocab_size,embedding_dim,hidden_size,bidirectional=False):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size,embedding_dim,padding_idx=PAD_ID)
        self.lstm = nn.LSTM(embedding_dim,hidden_size,batch_first = True,bidirectional=bidirectional)
        self.fc = nn.Linear(hidden_size * (2 if bidirectional else 1),vocab_size)

    def forward(self,token_ids,hidden = None):
        sequences = self.embedding(token_ids)
    # 请注意:LSTM返回的参数是 state,(hidden,c)，左边是一个向量，右边是一个元组。
    # 这样的好处是，把hidden看成两个东西，和GRU SimpleRNN兼容，和testbench互不干扰。
        state,(hidden,c) = self.lstm(sequences,hidden)
        logits = self.fc(state)
        logits[..., [PAD_ID, BOS_ID]] = -torch.inf
        return logits, (hidden,c)

class MyStackGRUs(nn.Module):
# 架构还是一样的，embedding -- MODEL -- fc
    def __init__(self,vocab_size,embedding_dim,hidden_size,bidirectional=False):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size,embedding_dim,padding_idx=PAD_ID)
        self.stackGRU = nn.GRU(embedding_dim,hidden_size,num_layers=3,batch_first=True,bidirectional=bidirectional)
        self.fc = nn.Linear(hidden_size * (2 if bidirectional else 1),vocab_size)

    def forward(self,token_ids,hidden = None):
        embeds = self.embedding(token_ids)
        state,hidden = self.stackGRU(embeds,hidden)
        logits = self.fc(state)
        logits[..., [PAD_ID, BOS_ID]] = -torch.inf
        return logits, hidden

class StackedLSTMEncoder(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_size, layers, bidirectional=False):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size,embedding_dim,padding_idx=PAD_ID)
        self.stackLSTM = nn.LSTM(embedding_dim,hidden_size,num_layers=layers,batch_first=True,bidirectional=bidirectional)

    def encode(self, token_ids, hidden=None, lengths=None):
        embeds = self.embedding(token_ids)
        if lengths is not None:
            embeds = pack_padded_sequence(
                embeds, lengths.cpu(), batch_first=True, enforce_sorted=False
            )
        return self.stackLSTM(embeds, hidden)


class MyStackLSTMs(StackedLSTMEncoder):
    def __init__(self, vocab_size, embedding_dim, hidden_size, layers, bidirectional=False):
        super().__init__(vocab_size, embedding_dim, hidden_size, layers, bidirectional)
        self.fc = nn.Linear(hidden_size * (2 if bidirectional else 1),vocab_size)

    def forward(self,token_ids,hidden = None):
        state, (hidden, c) = self.encode(token_ids, hidden)
        logits = self.fc(state)
        logits[..., [PAD_ID, BOS_ID]] = -torch.inf
        return logits, (hidden,c)
