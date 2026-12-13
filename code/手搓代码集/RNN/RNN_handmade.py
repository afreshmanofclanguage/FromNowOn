import bz2
import random
from collections import Counter
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from RNN_full import BOS_ID, EOS_ID, PAD_ID, collate_batch

# 单层、单向的 RNN 语言模型。训练目标是根据已读的字符预测下一个字符。
# 张量形状用 B 表示批大小，T 表示当前批次补齐后的长度，
# D 表示词向量维度，H 表示隐藏状态维度，V 表示词表大小。
# 数据沿着 (B, T) 的词 ID → (B, T, D) 的词向量
# → (B, T, H) 的隐藏状态 → (B, T, V) 的 logits 流动。

CORPUS_URL = "https://downloads.tatoeba.org/exports/per_language/cmn/cmn_sentences.tsv.bz2"
CORPUS_PATH = Path(__file__).resolve().parent / "data" / "cmn_sentences.tsv.bz2"

device = 'cuda' if torch.cuda.is_available() else 'cpu'

def encode_words(text, word_to_id):
    """按字符编码，保留标点，跳过空白，没见过的字符用 <unk>。"""
    unknown_id = word_to_id["<unk>"]
    return [word_to_id.get(char, unknown_id) for char in text if not char.isspace()]

class MyDataset(Dataset):
    def __init__(self, sentences, word_to_id):
        self.sequences = [
            torch.tensor([BOS_ID, *encode_words(sentence, word_to_id), EOS_ID],
                         dtype=torch.long)
            for sentence in sentences
        ] # 所有句子要加入一个BOS_ID

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, index):
        sequence = self.sequences[index]
        # 自监督目标来自原句，输入和目标错开一个字符。
        return sequence[:-1], sequence[1:]


def load_sentences():
    if not CORPUS_PATH.exists():
        CORPUS_PATH.parent.mkdir(parents=True, exist_ok=True)
        print(f"正在下载 Tatoeba 普通话语料到 {CORPUS_PATH}", flush=True)
        with TemporaryDirectory(dir=CORPUS_PATH.parent) as temp_dir:
            download_path = Path(temp_dir) / CORPUS_PATH.name
            urlretrieve(CORPUS_URL, download_path)
            # 完整下载以后再移动到缓存位置，避免保留只下载了一半的文件。
            download_path.replace(CORPUS_PATH)

    sentences = set()
    with bz2.open(CORPUS_PATH, "rt", encoding="utf-8") as corpus:
        for line in corpus:
            # Tatoeba TSV 的三列是句子 ID、语言代码和正文。
            fields = line.rstrip("\r\n").split("\t", maxsplit=2)
            if len(fields) != 3:
                continue
            sentence = "".join(fields[2].split())
            if 5 <= len(sentence) <= 40 and any("一" <= char <= "鿿" for char in sentence):
                sentences.add(sentence)
    return sorted(sentences)


def fabricate_data(batch_size=32, num_sentences=10**6):
    """num_sentences 上限设得很大，等于"语料有多少用多少"（当前约 8.6 万句）。

    原来默认 5000 句，只用了语料的 1/17。
    """
    sentences = load_sentences()
    num_sentences = min(num_sentences, len(sentences))
    if num_sentences < 2:
        raise ValueError("至少需要两条有效句子才能划分训练集和验证集")
    selected = random.Random(0).sample(sentences, num_sentences)
    validation_size = max(1, num_sentences // 10)
    validation_sentences = selected[:validation_size]
    train_sentences = selected[validation_size:]

    # 只用训练集建词表。只出现一次的字也映射成 <unk>，
    # 这样模型在训练时就能学到如何处理未知字符。
    word_to_id = {"<pad>": PAD_ID, "<bos>": BOS_ID, "<eos>": EOS_ID, "<unk>": 3}
    character_counts = Counter(char for sentence in train_sentences for char in sentence)
    characters = sorted(char for char, count in character_counts.items() if count >= 2)
    word_to_id.update({char: index for index, char in enumerate(characters, start=len(word_to_id))})

    train_loader = DataLoader(MyDataset(train_sentences, word_to_id),
                              batch_size=batch_size, shuffle=True, collate_fn=collate_batch)
    validation_loader = DataLoader(MyDataset(validation_sentences, word_to_id),
                                   batch_size=batch_size, collate_fn=collate_batch)
    return train_loader, validation_loader, word_to_id

"""
模型结构定义: Embedding -- rnn -- Linear
"""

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
    
    def forward(self,sentence_of_ids,hidden = None):
        embed = self.embedding(sentence_of_ids) # 获得词汇向量
        state,hidden = self.rnn(embed,hidden)
        logits = self.fc(state)
        logits[..., [PAD_ID, BOS_ID]] = -torch.inf
        return logits, hidden
        # logits: (B, T, V)，hidden: (1, B, hidden_size)

"""
训练过程: 和CNN差别不大
"""
@torch.no_grad()
def evaluate_loss(model,device,criterion,loader):
    total_loss,total_tokens = 0,0
    for inputs,targets in loader:
        inputs,targets = inputs.to(device),targets.to(device)
        out,_ = model(inputs,None)
        loss = criterion(out.transpose(1,2),targets)
        # 批次损失按非 PAD 的位置平均，汇总时也用有效字符数加权。
        token_count = (targets != PAD_ID).sum().item()
        total_loss += loss.item() * token_count
        total_tokens += token_count
    return total_loss / total_tokens

def fit(model,device,criterion,optimizer,train_loader,test_loader,num_epochs,patience=5):
    best_val_loss = float("inf")
    best_epoch = 0
    best_weights = None
    for epoch in range(1,num_epochs + 1):
        model.train()
        # ★ 改动：训练损失在训练循环里累积，不再事后把训练集整个再跑一遍。
        #   原来每个 epoch 要过 3 遍数据（训练 + 评估训练 + 评估验证），
        #   现在只过 2 遍，省约 1/3 时间，数值完全等价。
        running_loss, running_tokens = 0.0, 0
        for inputs,targets in train_loader:
            inputs,targets = inputs.to(device),targets.to(device)
            optimizer.zero_grad()
            out,_ = model(inputs,None)
            loss = criterion(out.transpose(1,2),targets) 
            loss.backward()
            optimizer.step()
            token_count = (targets != PAD_ID).sum().item()
            running_loss += loss.item() * token_count
            running_tokens += token_count

        model.eval()
        train_loss = running_loss / running_tokens
        val_loss = evaluate_loss(model,device,criterion,test_loader)
        print(f"epoch:{epoch},train_loss:{train_loss:.4f},val_loss:{val_loss:.4f}")
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            best_weights = deepcopy(model.state_dict())
        elif epoch - best_epoch >= patience:
            print(f"验证损失连续 {patience} 轮未下降，第 {epoch} 轮停止训练。")
            break

    # 训练越久不一定越好。生成前恢复验证损失最低时的参数。
    if best_weights is not None:
        model.load_state_dict(best_weights)
        print(f"采样使用第 {best_epoch} 轮的权重，验证损失：{best_val_loss:.4f}")

@torch.no_grad()
def sample(model,prefix,word_to_id,max_additional_length,top_k=None,temperature=1.0):
    id_to_word = {index:word for word,index in word_to_id.items()}
    unknown_id = word_to_id["<unk>"]
    device=model.embedding.weight.device
    result = prefix
    hidden = None
    inputs = torch.tensor([[BOS_ID, *encode_words(prefix, word_to_id)]],dtype=torch.long,device = device)
    for _ in range(max_additional_length):
        out,hidden = model(inputs,hidden)
        scores = out[:, -1, :] / temperature  # (1, V)，温度越低，高分字符越占优势。
        # <unk> 能参与训练和评分，生成文本时只抽取真实字符或结束符。
        scores[:, unknown_id] = -torch.inf
        if top_k is None:
            inputs = torch.multinomial(scores.softmax(dim=-1), num_samples=1)
        else:
            # 只在分数最高的 k 个字符里抽样，再把局部编号换回词表 ID。
            top_scores, top_ids = scores.topk(min(top_k, scores.size(-1)), dim=-1)
            sampled_index = torch.multinomial(top_scores.softmax(dim=-1), num_samples=1)
            inputs = top_ids.gather(dim=1, index=sampled_index)
        next_id = inputs.item()
        if next_id == EOS_ID:
            break
        result += id_to_word[next_id]
    return result

def main():
    torch.manual_seed(0)
    num_epochs = 25
    alpha = 2e-3
    train_loader,test_loader,word_to_id = fabricate_data(batch_size=64)
    print(f"训练句数：{len(train_loader.dataset)}，验证句数：{len(test_loader.dataset)}，"
          f"词表大小（含特殊符号）：{len(word_to_id)}，设备：{device}")

    model = MySimpleRNN(len(word_to_id), embedding_dim=64, hidden_size=256).to(device)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID)
    optimizer = optim.Adam(model.parameters(),lr = alpha,weight_decay= 1e-4)

    fit(model,device,criterion,optimizer,train_loader,test_loader,num_epochs)

    for prefix in ("我觉得", "今天", "你知道"):
        for _ in range(10):
            result = sample(model, prefix, word_to_id, 40, top_k=5, temperature=0.8)
            print(f"前缀「{prefix}」 → {result}")

if __name__ == "__main__":
    main()
