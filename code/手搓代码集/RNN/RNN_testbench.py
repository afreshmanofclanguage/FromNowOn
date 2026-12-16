import bz2
import random
from collections import Counter
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve

import json
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from RNN_full import BOS_ID, EOS_ID, PAD_ID, collate_batch

from RNN_classes import MySimpleRNN, MyGRU, MyLSTM, MyStackGRUs

# 单层、单向的 RNN 语言模型。训练目标是根据已读的字符预测下一个字符。
# 张量形状用 B 表示批大小，T 表示当前批次补齐后的长度，
# D 表示词向量维度，H 表示隐藏状态维度，V 表示词表大小。
# 数据沿着 (B, T) 的词 ID → (B, T, D) 的词向量
# → (B, T, H) 的隐藏状态 → (B, T, V) 的 logits 流动。

CORPUS_URL = "https://downloads.tatoeba.org/exports/per_language/cmn/cmn_sentences.tsv.bz2"
CORPUS_PATH = Path(__file__).resolve().parent / "data" / "cmn_sentences.tsv.bz2"
# 中文维基百科过滤版，已在上游切成句子、一行一句（约 11.9 万句 / 279 万字符）
WIKI_PATH = Path(__file__).resolve().parent / "data" / "wiki_zh.txt"

# 每次训练的结果写到这里，一个子目录记一次
RECORD_DIR = Path(__file__).resolve().parent / "record"


def make_record_dir(tag="GRU"):
    """建一个带时间戳的记录目录，返回 Path。"""
    d = RECORD_DIR / f"{datetime.now():%Y%m%d_%H%M%S}_{tag}"
    d.mkdir(parents=True, exist_ok=True)
    return d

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


class LengthBucketBatchSampler:
    """按长度分桶的 batch 采样器。

    原来随机组 batch 时，一个 batch 的 T 等于这批里【最长】那句的长度，
    大部分短句被 padding 到一样长。实测 T=41 而平均句长只有 ~11，
    等于 3/4 的计算花在 PAD 上。

    做法：按长度排序 → 每 bucket_batches 个 batch 切成一个桶 →
    桶内打乱再切 batch → 桶之间打乱。这样一个 batch 里句子长度相近。
    """
    def __init__(self, lengths, batch_size, bucket_batches=50):
        self.lengths = list(lengths)
        self.batch_size = batch_size
        self.bucket_batches = bucket_batches

    def __len__(self):
        n = len(self.lengths)
        return (n + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        idx = sorted(range(len(self.lengths)), key=lambda i: self.lengths[i])
        chunk = self.batch_size * self.bucket_batches
        batches = []
        for start in range(0, len(idx), chunk):
            part = idx[start:start + chunk]
            random.shuffle(part)
            for i in range(0, len(part), self.batch_size):
                batches.append(part[i:i + self.batch_size])
        random.shuffle(batches)
        return iter(batches)


def load_sentences(use_wiki=True):
    """读语料，默认把两个来源合并。

    · Tatoeba `cmn`（约 8.6 万句 / 98 万字符）：口语化短句，但有翻译腔、简繁混杂
    · 中文维基百科（约 11.9 万句 / 279 万字符）：书面语，词汇和语法质量高

    合并的理由：口语的句式来自 Tatoeba，词汇和语法来自维基，两者互补。
    只用维基会让生成的文本偏"百科腔"。
    """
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
    # ---- 来源二：中文维基百科（上游已切成句子，一行一句）----
    if use_wiki and WIKI_PATH.exists():
        with WIKI_PATH.open("rt", encoding="utf-8") as f:
            for line in f:
                sentence = line.strip()
                if 8 <= len(sentence) <= 40:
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

    train_dataset = MyDataset(train_sentences, word_to_id)
    # 按长度分桶，减少 padding 浪费（顺序随机句子时 T 由最长的决定）
    lengths = [len(seq) for seq in train_dataset.sequences]
    sampler = LengthBucketBatchSampler(lengths, batch_size, bucket_batches=50)
    train_loader = DataLoader(train_dataset, batch_sampler=sampler,
                              collate_fn=collate_batch)
    validation_loader = DataLoader(MyDataset(validation_sentences, word_to_id),
                                   batch_size=batch_size, collate_fn=collate_batch)
    return train_loader, validation_loader, word_to_id


# ============================================================================
# 双向模型专用：完形填空（Masked Language Model, MLM）
# ============================================================================
MASK_ID = 4        # <pad>=0, <bos>=1, <eos>=2, <unk>=3, <mask>=4


class MyMLMDataset(Dataset):
    """完形填空数据集：每次取样本时随机遮掉 mask_prob 比例的字符。

    返回 (输入, 目标)：
      · 输入 = 被遮住的序列（遮住的位置换成 MASK_ID）
      · 目标 = 只在被遮的位置写成原字符，其余位置写 PAD_ID
        —— PAD_ID 正好是 criterion 的 ignore_index，所以损失只在被遮位置算。

    遮罩是【每次 __getitem__ 现做】的，所以每轮遮的位置都不一样。
    """
    def __init__(self, sentences, word_to_id, mask_prob=0.15):
        self.sequences = [
            torch.tensor([BOS_ID, *encode_words(s, word_to_id), EOS_ID], dtype=torch.long)
            for s in sentences
        ]
        self.mask_prob = mask_prob
        self.mask_id = word_to_id["<mask>"]

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, index):
        seq = self.sequences[index]
        n = len(seq) - 2                       # 可遮位置：1 .. len-2（不动 BOS / EOS）
        k = max(1, int(round(n * self.mask_prob)))
        positions = torch.randperm(n)[:k] + 1  # 随机选 k 个位置

        masked = seq.clone()
        targets = torch.full_like(seq, PAD_ID)   # 默认全忽略
        targets[positions] = seq[positions]      # 只有被遮位置有监督
        masked[positions] = self.mask_id
        return masked, targets


def fabricate_mlm_data(batch_size=32, num_sentences=10**6, mask_prob=0.15):
    """给双向模型用的数据：完形填空（随机遮字符，目标是还原被遮的原字符）。"""
    sentences = load_sentences()
    num_sentences = min(num_sentences, len(sentences))
    if num_sentences < 2:
        raise ValueError("至少需要两条有效句子才能划分训练集和验证集")
    selected = random.Random(0).sample(sentences, num_sentences)
    validation_size = max(1, num_sentences // 10)
    validation_sentences = selected[:validation_size]
    train_sentences = selected[validation_size:]

    # 词表和 fabricate_data 一样，但多一个 <mask>（id=4）
    word_to_id = {"<pad>": PAD_ID, "<bos>": BOS_ID, "<eos>": EOS_ID,
                  "<unk>": 3, "<mask>": MASK_ID}
    character_counts = Counter(char for sentence in train_sentences for char in sentence)
    characters = sorted(char for char, count in character_counts.items() if count >= 2)
    word_to_id.update({char: index for index, char in enumerate(characters, start=len(word_to_id))})

    train_dataset = MyMLMDataset(train_sentences, word_to_id, mask_prob)
    lengths = [len(seq) for seq in train_dataset.sequences]
    sampler = LengthBucketBatchSampler(lengths, batch_size, bucket_batches=50)
    train_loader = DataLoader(train_dataset, batch_sampler=sampler, collate_fn=collate_batch)

    val_dataset = MyMLMDataset(validation_sentences, word_to_id, mask_prob)
    validation_loader = DataLoader(val_dataset, batch_size=batch_size, collate_fn=collate_batch)
    return train_loader, validation_loader, word_to_id

"""
模型结构定义: Embedding -- rnn -- Linear
"""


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
        # ★ 改动：不在循环里 .item()（会强制 GPU-CPU 同步），
        #   在 GPU 上累加，函数结束才取一次回 CPU。
        token_count = (targets != PAD_ID).sum()
        total_loss = total_loss + loss.detach() * token_count
        total_tokens = total_tokens + token_count
    return (total_loss / total_tokens).item()

def fit(model,device,criterion,optimizer,train_loader,test_loader,num_epochs,patience=5,record_dir=None):
    best_val_loss = float("inf")
    best_epoch = 0
    best_weights = None
    history = []          # [(epoch, train_loss, val_loss), ...]
    for epoch in range(1,num_epochs + 1):
        model.train()
        # ★ 改动：在 GPU 上累加，循环里不做 .item()。
        #   原来每批两次 .item() 会强制 GPU 同步，实测多花约 10 ms/批。
        running_loss, running_tokens = 0.0, 0
        for inputs,targets in train_loader:
            inputs,targets = inputs.to(device),targets.to(device)
            optimizer.zero_grad()
            out,_ = model(inputs,None)
            loss = criterion(out.transpose(1,2),targets) 
            loss.backward()
            # ★ 梯度裁剪放在 backward 之后、step 之前（仅在需要时钳制，不影响正常梯度）
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            token_count = (targets != PAD_ID).sum()
            running_loss = running_loss + loss.detach() * token_count
            running_tokens = running_tokens + token_count

        model.eval()
        train_loss = (running_loss / running_tokens).item()
        val_loss = evaluate_loss(model,device,criterion,test_loader)
        history.append((epoch, train_loss, val_loss))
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

    # ★ 新增：每轮曲线写进 record
    if record_dir is not None:
        with open(Path(record_dir) / "train_log.txt", "w", encoding="utf-8") as f:
            f.write("epoch,train_loss,val_loss\n")
            for e, tr, va in history:
                f.write(f"{e},{tr:.6f},{va:.6f}\n")
            f.write(f"# best_epoch={best_epoch}, best_val_loss={best_val_loss:.6f}\n")

    return history, best_epoch, best_val_loss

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


@torch.no_grad()
def evaluate_mlm_accuracy(model, device, loader):
    """完形填空：被遮住的字符预测对的比例。"""
    model.eval()
    correct = total = 0
    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)
        out, _ = model(inputs, None)
        out = out.clone()
        out[..., [PAD_ID, BOS_ID, MASK_ID]] = -torch.inf
        pred = out.argmax(-1)
        mask = targets != PAD_ID
        correct += (pred[mask] == targets[mask]).sum().item()
        total += mask.sum().item()
    return correct / max(total, 1)


@torch.no_grad()
def fill_in_blank(model, sentences, word_to_id, device, mask_prob=0.2, n=8, seed=0):
    """随机遮掉句子里的一同部分字符，让双向模型来填。

    返回 [(原句, 遮罩后的句子, 模型填好的句子), ...]
    """
    id_to_word = {i: w for w, i in word_to_id.items()}
    rng = random.Random(seed)
    model.eval()
    rows = []
    for s in sentences[:n]:
        ids = [BOS_ID, *encode_words(s, word_to_id), EOS_ID]
        n_pos = len(ids) - 2
        k = max(1, int(round(n_pos * mask_prob)))
        positions = sorted(rng.sample(range(1, len(ids) - 1), min(k, n_pos)))

        x = torch.tensor([ids], dtype=torch.long, device=device)
        for p in positions:
            x[0, p] = MASK_ID

        logits, _ = model(x, None)
        logits = logits.clone()
        logits[..., [PAD_ID, BOS_ID, MASK_ID]] = -torch.inf
        pred = logits.argmax(-1)[0].tolist()

        chars = ids[1:-1]
        masked_chars = [id_to_word.get(t, "?") for t in chars]
        for p in positions:
            masked_chars[p - 1] = "□"
        filled = [id_to_word.get(pred[i], "?") if i in positions else id_to_word.get(ids[i], "?")
                  for i in range(1, len(ids) - 1)]
        rows.append((s, "".join(masked_chars), "".join(filled)))
    return rows

def main(MODEL="StackGRU", BIDIRECTIONAL=False, num_epochs=25, alpha=2e-3, mask_prob=0.15):
    """MODEL: "RNN" / "GRU" / "LSTM / StackGRU"。

    BIDIRECTIONAL=False → 单向模型，语言模型 + 采样
    BIDIRECTIONAL=True  → 双向模型，完形填空（Masked LM）
    """
    torch.manual_seed(0)
    model_cls = {"RNN": MySimpleRNN, "GRU": MyGRU, "LSTM": MyLSTM,
                 "StackGRU": MyStackGRUs}[MODEL]

    if BIDIRECTIONAL:
        task = "mlm"
        train_loader, test_loader, word_to_id = fabricate_mlm_data(
            batch_size=64, mask_prob=mask_prob)
    else:
        task = "lm"
        train_loader, test_loader, word_to_id = fabricate_data(batch_size=64)

    print(f"任务：{'完形填空（双向）' if BIDIRECTIONAL else '语言模型（单向）'}")
    print(f"训练句数：{len(train_loader.dataset)}，验证句数：{len(test_loader.dataset)}，"
          f"词表大小（含特殊符号）：{len(word_to_id)}，设备：{device}")

    tag = MODEL + ("_Bi" if BIDIRECTIONAL else "")
    record_dir = make_record_dir(tag=tag)
    print(f"本次记录目录：{record_dir}")

    model = model_cls(len(word_to_id), embedding_dim=64, hidden_size=256,
                      bidirectional=BIDIRECTIONAL).to(device)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID)
    optimizer = optim.Adam(model.parameters(), lr=alpha, weight_decay=1e-4)

    history, best_epoch, best_val_loss = fit(
        model, device, criterion, optimizer, train_loader, test_loader, num_epochs,
        record_dir=record_dir)

    samples = []
    mlm_accuracy = None

    if BIDIRECTIONAL:
        # ---- 双向：用完形填空评估（不做自回归采样）----
        mlm_accuracy = evaluate_mlm_accuracy(model, device, test_loader)
        print(f"\n完形填空 · 被遮字符准确率：{mlm_accuracy:.4f}")

        id_to_word = {i: w for w, i in word_to_id.items()}
        val_ds = test_loader.dataset
        val_sentences = ["".join(id_to_word.get(t, "?") for t in seq[1:-1].tolist())
                         for seq in val_ds.sequences[:8]]
        rows = fill_in_blank(model, val_sentences, word_to_id, device, n=8)
        for orig, masked, filled in rows:
            print(f"  原句  {orig}")
            print(f"  遮罩  {masked}")
            print(f"  填空  {filled}")
            samples.append((masked, filled))
    else:
        # ---- 单向：自回归采样 ----
        for prefix in ("我觉得", "今天", "你知道"):
            for _ in range(10):
                result = sample(model, prefix, word_to_id, 40, top_k=5, temperature=0.8)
                print(f"前缀「{prefix}」 → {result}")
                samples.append((prefix, result))

    # ---- 写记录 ----
    config = {
        "model": MODEL,
        "task": task,
        "bidirectional": BIDIRECTIONAL,
        "seed": 0,
        "batch_size": 64,
        "num_epochs": num_epochs,
        "lr": alpha,
        "weight_decay": 1e-4,
        "embedding_dim": 64,
        "hidden_size": 256,
        "vocab_size": len(word_to_id),
        "train_sentences": len(train_loader.dataset),
        "val_sentences": len(test_loader.dataset),
        "device": str(device),
        "sampling": {"top_k": 5, "temperature": 0.8, "max_additional_length": 40}
                    if not BIDIRECTIONAL else None,
        "mask_prob": mask_prob if BIDIRECTIONAL else None,
    }
    (record_dir / "config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")

    summary = {
        "model": MODEL,
        "task": task,
        "bidirectional": BIDIRECTIONAL,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "final_train_loss": history[-1][1] if history else None,
        "final_val_loss": history[-1][2] if history else None,
        "epochs_run": len(history),
        "mlm_accuracy": mlm_accuracy,
    }
    (record_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    with open(record_dir / "samples.txt", "w", encoding="utf-8") as f:
        for a, b in samples:
            f.write(f"{a} → {b}\n")

    print(f"\n记录已写入：{record_dir}")

if __name__ == "__main__":
    main()
