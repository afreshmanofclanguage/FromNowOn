"""
这是机器翻译模型的定义，就采用Encoder - Decoder架构
就先以支持中文翻译为英文为目标。想用别的语言去训练也应该不是难事
"""
import torch
import torch.nn as nn
from torch.nn.utils.rnn import PackedSequence, pack_padded_sequence, pad_packed_sequence

from .tokens import BOS_ID, PAD_ID

class Encoder(nn.Module):
    """用双向堆叠 LSTM 编码中文，返回各位置的输出和 (h_n, c_n)。"""
    def __init__(self,vocab_size1,embedding_dim,hidden_size,num_layers,dropout=0.0):
        super().__init__()
        self.embed = nn.Embedding(vocab_size1,embedding_dim,padding_idx=PAD_ID)
        self.input_dropout = nn.Dropout(dropout)
        self.bistackLSTM = nn.LSTM(
            embedding_dim, hidden_size, num_layers, batch_first=True,
            dropout=0.2 if num_layers > 1 else 0.0, bidirectional=True,
        )
    
    def forward(self, token_ids, hidden=None, lengths=None):
        sequence = self.input_dropout(self.embed(token_ids))
        if lengths is not None:
            # 双向终态要取自真实句子边界，跳过右侧的 <pad>。
            sequence = pack_padded_sequence(
                sequence, lengths.cpu(), batch_first=True, enforce_sorted=False
            )
        return self.bistackLSTM(sequence,hidden)

class Decoder(nn.Module):
    """读取英文 token，返回下一词的 logits 和新的 LSTM 状态。"""

    def __init__(self,vocab_size2,embedding_dim,hidden_size,num_layers,dropout=0.0,
                 context_dim=0):
        super().__init__()
        # 这里的 vocab_size 是英文词表大小。
        self.embed = nn.Embedding(vocab_size2, embedding_dim, padding_idx=PAD_ID)
        self.dropout = nn.Dropout(dropout)
        self.stackLSTM = nn.LSTM(
            embedding_dim + context_dim, hidden_size, num_layers, batch_first=True,
            dropout=0.2 if num_layers > 1 else 0.0,
        )
        self.fc = nn.Linear(hidden_size,vocab_size2)

    def forward(self, token_ids, initial_state, context=None):
        # token_ids: (B, T)，训练时传入错位后的英文输入，推理时每次传一个词。
        # initial_state: (h, c)，首次来自 Encoder，逐词解码时来自上一步。
        sequence = self.dropout(self.embed(token_ids))  # (B, T, embedding_dim)
        if context is not None:
            # 带注意力时每次只读一个英文 token。
            sequence = torch.cat((sequence, context.unsqueeze(1)), dim=-1)
        state, (hidden, c) = self.stackLSTM(sequence, initial_state)
        logits = self.fc(self.dropout(state))
        logits[..., [PAD_ID, BOS_ID]] = -torch.inf
        return logits, (hidden,c)

class AttentionLayer(nn.Module):
    """用 Decoder 的上一轮状态对中文各位置打分。"""

    def __init__(self, decoder_dim, hidden_size, score_size):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(decoder_dim + hidden_size, score_size),
            nn.Tanh(),
            nn.Linear(score_size, 1),
        )

    def forward(self, s, encoder_states, source_mask):
        # s: (B, H_dec)，encoder_states: (B, Tx, 2H_enc)。
        # 束搜索的多条候选共享同一句中文的状态和掩码。
        encoder_states = encoder_states.expand(s.size(0), -1, -1)
        queries = s.unsqueeze(1).expand(-1, encoder_states.size(1), -1)
        pairs = torch.cat((queries, encoder_states), dim=-1)
        scores = self.fc(pairs).squeeze(-1)  # (B, Tx)，每个中文位置一个分数
        scores = scores.masked_fill(~source_mask, -torch.inf)
        weights = scores.softmax(dim=1)
        return (weights.unsqueeze(-1) * encoder_states).sum(dim=1)  # (B, 2H_enc)

class Translator(nn.Module):
    def __init__(self,vocab_size1,vocab_size2,embedding_dim,hidden_size,num_layers1,num_layers2,
                 dropout=0.0, context_dim=0):
        super().__init__()
        self.encoder = Encoder(vocab_size1, embedding_dim, hidden_size, num_layers1, dropout)
        self.decoder = Decoder(vocab_size2, embedding_dim, hidden_size * 2, num_layers2,
                               dropout, context_dim=context_dim)

    def _merge_directions(self, state):
        # (2 * encoder_layers, B, H) -> (encoder_layers, B, 2H)。
        state = torch.cat((state[0::2], state[1::2]), dim=-1)
        decoder_layers = self.decoder.stackLSTM.num_layers
        if decoder_layers > state.size(0):
            # Decoder 更深时，额外的层从 Encoder 的顶层状态起步。
            extra = state[-1:].expand(decoder_layers - state.size(0), -1, -1)
            state = torch.cat((state, extra), dim=0)
        return state[-decoder_layers:].contiguous()

    def encode(self, before_ids, lengths=None):
        _, (hidden, cell) = self.encoder(before_ids, lengths=lengths)
        return self._merge_directions(hidden), self._merge_directions(cell)

    def forward(self, before_ids, after_ids, lengths=None):
        return self.decoder(after_ids, self.encode(before_ids, lengths))

    def prepare_decode(self, before_ids, lengths=None):
        return self.encode(before_ids, lengths), None

    def decode_step(self, token_ids, state, source_context):
        return self.decoder(token_ids, state)


class TranslatorWithAttention(Translator):
    def __init__(self, vocab_size1, vocab_size2, embedding_dim, hidden_size, num_layers1,
                 num_layers2, score_size, dropout=0.0):
        context_dim = hidden_size * 2
        super().__init__(vocab_size1, vocab_size2, embedding_dim, hidden_size,
                         num_layers1, num_layers2, dropout, context_dim=context_dim)
        self.attention = AttentionLayer(context_dim, context_dim, score_size)

    def prepare_decode(self, before_ids, lengths=None):
        encoder_states, (hidden, cell) = self.encoder(before_ids, lengths=lengths)
        if isinstance(encoder_states, PackedSequence):
            encoder_states, _ = pad_packed_sequence(
                encoder_states, batch_first=True, total_length=before_ids.size(1)
            )
        # 双向 LSTM 的逐位置输出已拼接。只有终态要用 _merge_directions。
        initial_state = self._merge_directions(hidden), self._merge_directions(cell)
        source_mask = before_ids != PAD_ID
        return initial_state, (encoder_states, source_mask)

    def decode_step(self, token_ids, state, source_context):
        encoder_states, source_mask = source_context
        hidden, _ = state
        context = self.attention(hidden[-1], encoder_states, source_mask)
        return self.decoder(token_ids, state, context)

    def forward(self, before_ids, after_ids, lengths=None):
        state, source_context = self.prepare_decode(before_ids, lengths)
        step_logits = []
        # Teacher forcing：按顺序读参考译文输入，每一步用新状态重算注意力。
        for token_ids in after_ids.split(1, dim=1):
            logits, state = self.decode_step(token_ids, state, source_context)
            step_logits.append(logits)
        return torch.cat(step_logits, dim=1), state
