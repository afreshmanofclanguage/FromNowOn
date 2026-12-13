import math

import torch
import torch.nn as nn
import torch.optim as optim
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

# 单层、单向的 RNN 语言模型。训练目标是根据已读的词预测下一个词。
# 张量形状用 B 表示批大小，T 表示当前批次补齐后的长度，
# D 表示词向量维度，H 表示隐藏状态维度，V 表示词表大小。
# 数据沿着 (B, T) 的词 ID → (B, T, D) 的词向量
# → (B, T, H) 的隐藏状态 → (B, T, V) 的 logits 流动。

# <pad> 补齐批次，<bos> 让模型能预测句首的第一个词，<eos> 表示结束。
PAD_ID, BOS_ID, EOS_ID = 0, 1, 2


def encode_words(text, word_to_id):
    """把以空格分开的词转成 ID。"""
    # 语料已经用空格分好词，split() 会把「我 喜欢 猫」拆成三个词。
    try:
        return [word_to_id[word] for word in text.split()]
    except KeyError as error:
        raise ValueError(f"词表中没有这个词：{error.args[0]}") from None


class MyDataset(Dataset):
    def __init__(self, sentences, word_to_id):
        # 每条句子先存成一维整数张量。* 把词 ID 列表展开到开始符与结束符之间。
        # torch.long 是这里用于 Embedding 查表和 CrossEntropyLoss 目标的整数类型。
        self.sequences = [
            torch.tensor([BOS_ID, *encode_words(sentence, word_to_id), EOS_ID],
                         dtype=torch.long)
            for sentence in sentences
        ]

    def __len__(self):
        # Dataset 的长度是样本数，DataLoader 据此决定有哪些索引可取。
        return len(self.sequences)

    def __getitem__(self, index):
        sequence = self.sequences[index]
        # DataLoader 按索引取单条样本。sequence[:-1] 去掉最后一个 ID，
        # sequence[1:] 去掉第一个 ID。这样同一位置恰好相差一个词。
        # 输入 [<bos>, 我, 喜欢, 猫]，目标 [我, 喜欢, 猫, <eos>]。
        return sequence[:-1], sequence[1:]


def collate_batch(batch):
    # batch 是 [(输入1, 目标1), (输入2, 目标2), ...]。
    # zip(*batch) 把各样本的输入放在一起，再把各样本的目标放在一起。
    inputs, targets = zip(*batch)
    # pad_sequence 在右边补 PAD_ID，直到这批样本等长。
    # batch_first=True 让输入和目标都变成 (B, T)，其中 T 是本批最长的长度。
    return (
        pad_sequence(inputs, batch_first=True, padding_value=PAD_ID),
        pad_sequence(targets, batch_first=True, padding_value=PAD_ID),
    )


def fabricate_data(batch_size=4):
    train_sentences = [
        "我 喜欢 猫", "我 喜欢 狗", "我 喜欢 小 鸟",
        "你 喜欢 猫", "你 喜欢 狗", "你 喜欢 小 鸟",
        "我 想 喝水", "我 想 回家", "你 想 喝水",
        "她 想 回家", "她 喜欢 猫", "她 喜欢 小 鸟",
    ]
    test_sentences = ["她 喜欢 狗", "你 想 回家"]
    # 在训练句中找所有不同的词，排序后编号。前三个编号留给特殊符号。
    words = sorted({word for sentence in train_sentences for word in sentence.split()})
    word_to_id = {word: index for index, word in enumerate(["<pad>", "<bos>", "<eos>", *words])}

    # batch_size 是每批的样本数。训练每轮打乱句子的顺序，每句话内部顺序照旧。
    # collate_fn 指定如何把取到的多条样本拼成一个批次。
    train_loader = DataLoader(MyDataset(train_sentences, word_to_id),
                              batch_size=batch_size, shuffle=True, collate_fn=collate_batch)
    test_loader = DataLoader(MyDataset(test_sentences, word_to_id),
                             batch_size=batch_size, collate_fn=collate_batch)
    return train_loader, test_loader, word_to_id


class SimpleRNN(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_size):
        # 初始化 nn.Module 后，把层赋给 self 会注册为子模块。
        # model.parameters() 就能找到这些层的可训练参数。
        super().__init__()
        # Embedding(num_embeddings, embedding_dim) 有一张 (V, D) 的表。
        # 输入的每个词 ID 取出表的一行。padding_idx 让 PAD 那一行初始化为 0，
        # 并且不接收 Embedding 的梯度。
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=PAD_ID)
        # RNN(input_size, hidden_size) 每步读 D 个特征，更新 H 维的隐藏状态。
        # 默认是一层、单向、tanh 激活。batch_first=True 让序列的批次维在最前。
        self.rnn = nn.RNN(embedding_dim, hidden_size, batch_first=True)
        # Linear(in_features, out_features) 只变换最后一维，B 和 T 保留。
        # 每个位置都用同一组权重，把 H 个隐藏特征映射到 V 个词表分数。
        self.output_layer = nn.Linear(hidden_size, vocab_size)

    def forward(self, token_ids, hidden=None):
        # model(token_ids, hidden) 会调用这里。token_ids 的形状是 (B, T)。
        # RNN 的初始状态 hidden 为 None 时，从全零开始。也可以传入 (1, B, H)
        # 的状态，让生成时的下一次调用接着上一段继续读。
        embeddings = self.embedding(token_ids)          # (B, T, embedding_dim)
        # states 收集当前输入的每一步状态，hidden 只保留最后一步。
        # hidden 的第一维对应 RNN 层数，在这个单向例子里为 1。
        # 训练批次里，短句的最后一步可能是补齐位置。训练只用各位置的
        # logits 算损失。生成时传入未补齐的单句前缀，再接着用 hidden。
        states, hidden = self.rnn(embeddings, hidden)    # (B, T, hidden_size), (1, B, hidden_size)
        logits = self.output_layer(states)              # (B, T, vocab_size)
        # ... 保留前面的所有维度，列表索引只选词表中的 PAD 和 BOS 两列。
        # 把这两列的分数设为负无穷，softmax 后它们的概率就是 0。
        logits[..., [PAD_ID, BOS_ID]] = -torch.inf
        return logits, hidden


# no_grad() 关闭这个函数里的梯度记录，评估时省去反向传播所需的计算图。
@torch.no_grad()
def evaluate_loss(model, device, loader, criterion):
    # eval() 切换模块的运行模式。梯度记录由上面的 no_grad() 控制。
    model.eval()
    total_loss, total_tokens = 0.0, 0
    for inputs, targets in loader:
        # .to(device) 把张量放到和模型相同的 CPU 或 GPU 上。
        inputs, targets = inputs.to(device), targets.to(device)
        # 只用词表分数计算损失，_ 表示这里没有用到最终隐藏状态。
        logits, _ = model(inputs)
        # CrossEntropyLoss 要求类别维在第 1 轴。transpose(1, 2) 交换时间轴
        # 和词表轴，把 (B, T, V) 变成 (B, V, T)。目标仍为 (B, T)。
        loss = criterion(logits.transpose(1, 2), targets)
        # 比较产生布尔张量，sum() 统计非 PAD 的目标数，item() 取出 Python 数字。
        token_count = (targets != PAD_ID).sum().item()
        # 每个 batch 的 loss 是有效目标词的平均值。乘回本批词数再累计，
        # 最后除以全数据的有效词数，得到按词平均的损失。
        total_loss += loss.item() * token_count
        total_tokens += token_count
    return total_loss / total_tokens


def fit(model, device, criterion, optimizer, train_loader, test_loader, num_epochs):
    # 一个 epoch 遍历整个训练集。每处理一个 batch，模型更新一次参数。
    for epoch in range(1, num_epochs + 1):
        model.train()
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            # PyTorch 默认累加梯度。新 batch 开始前先清掉上一批的梯度。
            optimizer.zero_grad()
            logits, _ = model(inputs)
            # 直接传 logits，CrossEntropyLoss 内部会计算对数概率。
            # 每个位置按目标 ID 取对应的负对数概率，再对有效位置求平均。
            loss = criterion(logits.transpose(1, 2), targets)
            # backward() 算梯度并写入各参数的 .grad，step() 用梯度更新参数。
            loss.backward()
            optimizer.step()

        if epoch == 1 or epoch % 10 == 0 or epoch == num_epochs:
            train_loss = evaluate_loss(model, device, train_loader, criterion)
            test_loss = evaluate_loss(model, device, test_loader, criterion)
            print(f"epoch {epoch:2d} | train_loss {train_loss:.4f} | test_loss {test_loss:.4f}")


@torch.no_grad()
def next_word_probabilities(model, prefix, word_to_id):
    # 从模型参数的 device 读取当前设备。双层方括号给单句加上批次维。
    device = model.embedding.weight.device
    inputs = torch.tensor([[BOS_ID, *encode_words(prefix, word_to_id)]], device=device)
    logits, _ = model(inputs)
    # [0, -1] 选批次第 0 条、最后一个时间步，得到 (V,)。
    # softmax(dim=-1) 沿词表维归一化，输出所有下一词的概率。
    probabilities = logits[0, -1].softmax(dim=-1)
    return {word: probabilities[index].item() for word, index in word_to_id.items()}


@torch.no_grad()
def sentence_log_probability(model, sentence, word_to_id):
    device = model.embedding.weight.device
    word_ids = encode_words(sentence, word_to_id)
    inputs = torch.tensor([[BOS_ID, *word_ids]], device=device)
    targets = torch.tensor([*word_ids, EOS_ID], device=device)
    logits, _ = model(inputs)
    # logits[0] 取出单条句子的 (T, V) 分数。log_softmax 直接算对数概率，
    # 避免先 softmax 得到非常小的数、再取对数时出现数值问题。
    log_probabilities = logits[0].log_softmax(dim=-1)
    # unsqueeze(1) 把目标 ID 从 (T,) 变成 (T, 1)，使索引和 (T, V) 同为二维。
    # gather(dim=1, index=...) 在第 t 行取该行目标词所在的列，得到 (T, 1)。
    # sum() 把各步的对数概率加起来，得到整句的对数概率（包括 <eos>）。
    return log_probabilities.gather(dim=1, index=targets.unsqueeze(1)).sum().item()


@torch.no_grad()
def generate(model, prefix, word_to_id, max_new_tokens=12):
    device = model.embedding.weight.device
    id_to_word = {index: word for word, index in word_to_id.items()}
    words = prefix.split()
    inputs = torch.tensor([[BOS_ID, *encode_words(prefix, word_to_id)]], device=device)
    hidden = None
    # 第一轮读入 <bos> 和整个前缀。从第二轮开始，每次只读刚抽到的一个词。
    for _ in range(max_new_tokens):
        logits, hidden = model(inputs, hidden)
        # [:, -1, :] 取最后一个时间步，同时保留批次维，得到 (1, V)。
        probabilities = logits[:, -1, :].softmax(dim=-1)
        # multinomial 按每一行的权重抽下标。每行抽 1 个，所以返回 ID 的
        # 形状为 (1, 1)，正好是下一次需要的一个批次、一个时间步。
        inputs = torch.multinomial(probabilities, num_samples=1)  # (1, 1)
        next_id = inputs.item()
        if next_id == EOS_ID:
            break
        words.append(id_to_word[next_id])
        # 下一轮只输入刚抽到的词，之前的内容由 hidden 传递。
    return " ".join(words)


def main():
    # 设置随机种子，方便重复观察初始化、乱数据和采样的结果。
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_loader, test_loader, word_to_id = fabricate_data()
    model = SimpleRNN(len(word_to_id), embedding_dim=16, hidden_size=32).to(device)
    # ignore_index=PAD_ID 使补齐位置既不计入损失，也不计入平均值的分母。
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID)
    # parameters() 提供所有可训练参数，lr 是 Adam 的学习率。
    optimizer = optim.Adam(model.parameters(), lr=0.01)
    fit(model, device, criterion, optimizer, train_loader, test_loader, num_epochs=60)

    model.eval()
    prefix = "我 喜欢"
    probabilities = next_word_probabilities(model, prefix, word_to_id)
    print(f"\n给定「{prefix}」，下一个词的概率：")
    for word in sorted(probabilities, key=probabilities.get, reverse=True)[:3]:
        print(f"  {word}: {probabilities[word]:.3f}")

    for sentence in ("我 喜欢 猫", "我 喜欢 喝水"):
        log_probability = sentence_log_probability(model, sentence, word_to_id)
        # 对整句的对数概率取 exp，恢复为普通概率。
        print(f"整句概率 P(「{sentence}」): {math.exp(log_probability):.6f}")

    for _ in range(3):
        print(f"采样结果：{generate(model, prefix, word_to_id)}")


if __name__ == "__main__":
    main()
