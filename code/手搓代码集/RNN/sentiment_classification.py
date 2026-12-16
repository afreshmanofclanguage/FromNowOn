from copy import deepcopy

import torch
import torch.nn as nn
import torch.optim as optim
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

from RNN_classes import StackedLSTMEncoder
from RNN_full import BOS_ID, EOS_ID, PAD_ID


LABELS = ("很差", "偏差", "中性", "偏好", "很好")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def encode_review(text, word_to_id):
    unknown_id = word_to_id["<unk>"]
    chars = [word_to_id.get(char, unknown_id) for char in text if not char.isspace()]
    return torch.tensor([BOS_ID, *chars, EOS_ID], dtype=torch.long)


class ReviewDataset(Dataset):
    def __init__(self, examples, word_to_id):
        self.samples = [
            (encode_review(text, word_to_id), label) for text, label in examples
        ]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.samples[index]


def collate_reviews(batch):
    sequences, labels = zip(*batch)
    # 长度包括开始符和结束符，在补齐之前记录。
    lengths = torch.tensor([len(sequence) for sequence in sequences], dtype=torch.long)
    inputs = pad_sequence(sequences, batch_first=True, padding_value=PAD_ID)
    targets = torch.tensor(labels, dtype=torch.long)
    return inputs, lengths, targets


def fabricate_data(batch_size=8):
    # 手工标注的小演示，每档最后两条留作验证。
    reviews_by_label = (
        (
            "实在太糟糕了", "太差了绝对不会再来", "糟糕透了真想退货", "质量太差完全不能用",
            "非常失望再也不买了", "体验太糟糕了", "真的太差了", "太糟糕了完全不能接受",
        ),
        (
            "有点失望还需要改进", "味道不太好有点失望", "质量有点差", "体验不太好",
            "做工不好有点粗糙", "不太满意希望改进", "服务不太好", "有点失望质量不太好",
        ),
        (
            "感觉一般没什么特别的", "东西还行没什么惊喜", "价格和描述一样", "表现中规中矩",
            "体验一般就那样", "和预期差不多", "感觉一般没什么惊喜", "体验中规中矩",
        ),
        (
            "味道不错下次还会来", "用起来挺方便的", "总体不错比较满意", "价格合适质量不错",
            "做工挺好的", "服务挺好比较满意", "质量不错比较满意", "体验挺好下次还来",
        ),
        (
            "太棒了非常满意", "体验非常好强烈推荐", "非常好用我特别喜欢", "太好吃了强烈推荐",
            "质量特别好非常满意", "太喜欢了以后一定再买", "太棒了强烈推荐", "非常满意以后一定再来",
        ),
    )
    train_examples = [
        (text, label)
        for label, reviews in enumerate(reviews_by_label)
        for text in reviews[:-2]
    ]
    val_examples = [
        (text, label)
        for label, reviews in enumerate(reviews_by_label)
        for text in reviews[-2:]
    ]
    word_to_id = {"<pad>": PAD_ID, "<bos>": BOS_ID, "<eos>": EOS_ID, "<unk>": 3}
    chars = sorted({char for text, _ in train_examples for char in text})
    word_to_id.update({char: index for index, char in enumerate(chars, start=len(word_to_id))})

    train_loader = DataLoader(
        ReviewDataset(train_examples, word_to_id), batch_size=batch_size,
        shuffle=True, collate_fn=collate_reviews,
    )
    val_loader = DataLoader(
        ReviewDataset(val_examples, word_to_id), batch_size=batch_size,
        collate_fn=collate_reviews,
    )
    return train_loader, val_loader, word_to_id


class SentimentClassfier(nn.Module):
    def __init__(self, output_size, vocab_size, embedding_dim, hidden_size, layers,
                 bidirectional=True):
        super().__init__()
        self.bi_stack_LSTM = StackedLSTMEncoder(
            vocab_size, embedding_dim, hidden_size, layers, bidirectional
        )
        self.num_directions = 2 if bidirectional else 1
        self.fc = nn.Linear(self.num_directions * hidden_size, output_size)

    def forward(self, token_ids, lengths):
        _, (hidden, _) = self.bi_stack_LSTM.encode(token_ids, lengths=lengths)
        # hidden 的形状为 (层数 × 方向数, B, H)。每层先正向，再反向。
        top_states = hidden[-self.num_directions:].transpose(0, 1).flatten(1)
        # 每条评论得到 (方向数 × H) 个特征，分类头输出 (B, 类别数)。
        return self.fc(top_states)


@torch.no_grad()
def evaluate_loss(model, device, criterion, loader):
    model.eval()
    total_loss, total_correct, total_reviews = 0.0, 0, 0
    for inputs, lengths, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)
        logits = model(inputs, lengths)
        total_loss += criterion(logits, targets).item() * targets.size(0)
        total_correct += (logits.argmax(dim=1) == targets).sum().item()
        total_reviews += targets.size(0)
    return total_loss / total_reviews, total_correct / total_reviews


def fit(model, device, criterion, optimizer, train_loader, val_loader, num_epochs, patience=5):
    best_val_loss = float("inf")
    best_epoch = 0
    best_weights = None

    for epoch in range(1, num_epochs + 1):
        model.train()
        running_loss, total_reviews = 0.0, 0
        for inputs, lengths, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            logits = model(inputs, lengths)
            loss = criterion(logits, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            running_loss += loss.item() * targets.size(0)
            total_reviews += targets.size(0)

        train_loss = running_loss / total_reviews
        val_loss, val_accuracy = evaluate_loss(model, device, criterion, val_loader)
        print(f"epoch:{epoch:02d} | train_loss:{train_loss:.4f} | "
              f"val_loss:{val_loss:.4f} | val_acc:{val_accuracy:.0%}")
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            best_weights = deepcopy(model.state_dict())
        elif epoch - best_epoch >= patience:
            print(f"验证损失连续 {patience} 轮未下降，停止训练。")
            break

    if best_weights is not None:
        model.load_state_dict(best_weights)
    return best_epoch, best_val_loss


@torch.no_grad()
def predict(model, text, word_to_id):
    model.eval()
    sequence = encode_review(text, word_to_id)
    device = model.fc.weight.device
    lengths = torch.tensor([sequence.numel()], dtype=torch.long)
    logits = model(sequence.unsqueeze(0).to(device), lengths)
    return logits.argmax(dim=1).item()


def main():
    torch.manual_seed(0)
    train_loader, val_loader, word_to_id = fabricate_data()
    model = SentimentClassfier(
        output_size=len(LABELS), vocab_size=len(word_to_id),
        embedding_dim=32, hidden_size=48, layers=2,
    ).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.003)
    best_epoch, best_loss = fit(
        model, DEVICE, criterion, optimizer, train_loader, val_loader, num_epochs=40
    )
    print(f"预测使用第 {best_epoch} 轮的权重，验证损失：{best_loss:.4f}")
    for text in ("质量太差了", "服务不太好", "感觉一般", "味道不错", "太棒了强烈推荐"):
        label = predict(model, text, word_to_id)
        print(f"{text} → {LABELS[label]}")


if __name__ == "__main__":
    main()
