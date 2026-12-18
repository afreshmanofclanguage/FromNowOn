"""训练和运行一个中文到英文的 LSTM 翻译器。"""

import argparse
from copy import deepcopy
from functools import partial
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.nn as nn

from src.DataManager import DataManager
from src.tokens import BOS_ID, EOS_ID, PAD_ID
from src.translator import (
    Translator, TranslatorWithAdditionalAttention, TranslatorWithMultiHeadAttention,
    TranslatorWithSelfAttention,
)


DEFAULT_CHECKPOINT = Path(__file__).resolve().parent / "data" / "translator.pt"
ATTENTION_CHECKPOINT = DEFAULT_CHECKPOINT.with_name("translator_attention.pt")
SELF_ATTENTION_CHECKPOINT = DEFAULT_CHECKPOINT.with_name("translator_self_attention.pt")
MULTI_HEAD_CHECKPOINT = DEFAULT_CHECKPOINT.with_name("translator_multi_head.pt")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class TranslationSystem:
    def __init__(self, datamanager, model_config, device=DEVICE):
        self.datamanager = datamanager
        self.model_config = model_config
        self.device = device
        if "num_heads" in model_config:
            model_class = TranslatorWithMultiHeadAttention
        elif "qk_size" in model_config:
            model_class = TranslatorWithSelfAttention
        elif "score_size" in model_config:
            model_class = TranslatorWithAdditionalAttention
        else:
            model_class = Translator
        self.model = model_class(
            len(datamanager.source_vocab), len(datamanager.target_vocab), **model_config
        ).to(device)

    @torch.no_grad()
    def evaluate_loss(self, criterion, loader):
        self.model.eval()
        total_loss, total_tokens = 0.0, 0
        for source, lengths, decoder_inputs, targets in loader:
            logits, _ = self.model(source.to(self.device), decoder_inputs.to(self.device), lengths)
            targets = targets.to(self.device)
            loss = criterion(logits.transpose(1, 2), targets)
            token_count = (targets != PAD_ID).sum()
            total_loss += loss * token_count
            total_tokens += token_count
        return (total_loss / total_tokens).item()

    def fit(self, optimizer, train_loader, val_loader, num_epochs, patience=5, scheduler=None):
        criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID)
        best_loss, best_epoch = float("inf"), 0
        best_weights = None

        for epoch in range(1, num_epochs + 1):
            self.model.train()
            total_loss, total_tokens = 0.0, 0
            for source, lengths, decoder_inputs, targets in train_loader:
                optimizer.zero_grad()
                logits, _ = self.model(
                    source.to(self.device), decoder_inputs.to(self.device), lengths
                )
                targets = targets.to(self.device)
                loss = criterion(logits.transpose(1, 2), targets)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=5.0)
                optimizer.step()
                token_count = (targets != PAD_ID).sum()
                total_loss += loss.detach() * token_count
                total_tokens += token_count

            val_loss = self.evaluate_loss(criterion, val_loader)
            train_loss = (total_loss / total_tokens).item()
            lr = optimizer.param_groups[0]["lr"]
            print(f"epoch {epoch:02d} | train_loss {train_loss:.4f} "
                  f"| val_loss {val_loss:.4f} | lr {lr:.3g}", flush=True)
            if scheduler is not None:
                scheduler.step(val_loss)
            if val_loss < best_loss:
                best_loss, best_epoch = val_loss, epoch
                best_weights = deepcopy(self.model.state_dict())
            elif epoch - best_epoch >= patience:
                break

        if best_weights is None:
            raise RuntimeError("训练未得到有效的验证损失")
        self.model.load_state_dict(best_weights)
        print(f"恢复第 {best_epoch} 轮权重，val_loss {best_loss:.4f}", flush=True)
        return best_epoch, best_loss

    @torch.inference_mode()
    def translate(self, sentence, max_tokens=32, beam_size=1, length_penalty=0.6):
        if not sentence.strip():
            raise ValueError("请输入一句中文。")
        source = self.datamanager.encode(sentence)
        if source.numel() > 42:
            raise ValueError("请输入不超过 40 个字符的中文短句，空白不计入长度。")
        self.model.eval()
        state, source_context = self.model.prepare_decode(source.unsqueeze(0).to(self.device))
        if beam_size > 1 and max_tokens > 0:
            return self.datamanager.decode(
                self._beam_decode(state, source_context, max_tokens, beam_size, length_penalty)
            )

        token = torch.tensor([[BOS_ID]], device=self.device)
        output_ids = []
        # Decoder 每轮读取上一步选出的英文词，并继续使用上一步的 (h, c)。
        for _ in range(max_tokens):
            logits, state = self.model.decode_step(token, state, source_context)
            token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            token_id = token.item()
            if token_id == EOS_ID:
                break
            output_ids.append(token_id)
        return self.datamanager.decode(output_ids)

    def _beam_decode(self, state, source_context, max_tokens, beam_size, length_penalty):
        paths = [(BOS_ID,)]
        scores = torch.zeros(1, device=self.device)
        best_finished = ()
        best_score = -math.inf

        for step in range(1, max_tokens + 1):
            tokens = torch.tensor([[path[-1]] for path in paths], device=self.device)
            logits, state = self.model.decode_step(tokens, state, source_context)
            cumulative = scores[:, None] + logits[:, -1, :].log_softmax(dim=-1)
            # 结束符计入整句分数和长度。所有活跃候选在本轮等长。
            penalty = ((5 + step) / 6) ** length_penalty
            finished, parent = cumulative[:, EOS_ID].max(dim=0)
            finished_score = finished.item() / penalty
            if finished_score > best_score:
                best_score = finished_score
                best_finished = paths[parent.item()][1:]

            cumulative[:, EOS_ID] = -torch.inf
            vocab_size = cumulative.size(-1)
            scores, indices = cumulative.flatten().topk(min(beam_size, cumulative.numel()))
            indices = indices[torch.isfinite(scores)]
            scores = scores[:indices.numel()]
            if not indices.numel():
                break
            parents, tokens = indices // vocab_size, indices % vocab_size
            paths = [paths[parent] + (token,) for parent, token in zip(parents.tolist(), tokens.tolist())]
            state = tuple(value.index_select(1, parents) for value in state)

            # 后续只能增加非正的对数概率。最大允许长度给出最乐观的归一化分数。
            upper_bound = scores[0].item() / (((5 + max_tokens) / 6) ** length_penalty)
            if best_score >= upper_bound:
                break

        return best_finished

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as directory:
            temporary = Path(directory) / path.name
            torch.save({
                "model": self.model.state_dict(),
                "config": self.model_config,
                "source_vocab": self.datamanager.source_vocab,
                "target_vocab": self.datamanager.target_vocab,
            }, temporary)
            temporary.replace(path)

    @classmethod
    def load(cls, path, device=DEVICE):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        datamanager = DataManager(checkpoint["source_vocab"], checkpoint["target_vocab"])
        system = cls(datamanager, checkpoint["config"], device)
        system.model.load_state_dict(checkpoint["model"])
        system.model.eval()
        return system


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("请输入正整数")
    return number


def nonnegative_float(value):
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("请输入有限的非负数")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="从随机初始化训练并保存模型")
    train.add_argument("--corpus", type=Path, help="本地中英 TSV，每行中文、Tab、英文")
    train.add_argument("--demo", action="store_true", help="用内置少量句对检查训练流程")
    train.add_argument("--max-pairs", type=positive_int, default=12000)
    train.add_argument("--batch-size", type=positive_int, default=64)
    train.add_argument("--epochs", type=positive_int, default=20)
    train.add_argument("--embedding-dim", type=positive_int, default=64)
    train.add_argument("--hidden-size", type=positive_int, default=96)
    train.add_argument("--encoder-layers", type=positive_int, default=2)
    train.add_argument("--decoder-layers", type=positive_int, default=1)
    train.add_argument("--dropout", type=nonnegative_float, default=0.0)
    train.add_argument("--lr", type=nonnegative_float, default=0.002)
    train.add_argument("--weight-decay", type=nonnegative_float, default=0.0)
    train.add_argument("--lr-patience", type=positive_int, help="验证损失停滞时减半学习率")
    train.add_argument("--patience", type=positive_int, default=5)
    train.add_argument("--attention", action="store_true", help="使用加性注意力")
    train.add_argument("--self-attention", action="store_true",
                       help="在加性交叉注意力之前加入中文自注意力")
    train.add_argument("--qk-size", type=positive_int, default=64, help="中文自注意力的 Q、K 维度")
    train.add_argument("--num-heads", type=positive_int,
                       help="与 --self-attention 一起指定头数，启用多头版本")
    train.add_argument("--score-size", type=positive_int, default=128, help="注意力打分网络的宽度")
    train.add_argument("--checkpoint", type=Path)
    translate = commands.add_parser("translate", help="加载模型，翻译一句中文")
    translate.add_argument("sentence")
    translate.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    serve = commands.add_parser("serve", help="启动本地 Flask 翻译页面")
    serve.add_argument("--port", type=positive_int, default=5000)
    serve.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    for command in (translate, serve):
        command.add_argument("--beam-size", type=positive_int, default=3)
        command.add_argument("--length-penalty", type=nonnegative_float, default=0.6)
    args = parser.parse_args()

    if args.command == "train":
        if args.demo and args.corpus is not None:
            parser.error("--demo 和 --corpus 请选择其中一种")
        if args.num_heads is not None and not args.self_attention:
            parser.error("--num-heads 需要与 --self-attention 一起使用")
        if args.dropout >= 1 or args.lr == 0:
            parser.error("--dropout 必须小于 1，--lr 必须大于 0")
        torch.manual_seed(0)
        try:
            data, train_loader, val_loader = DataManager.prepare(
                corpus_path=args.corpus, max_pairs=args.max_pairs,
                batch_size=args.batch_size, demo=args.demo,
            )
        except (OSError, ValueError) as error:
            parser.error(str(error))
        config = dict(embedding_dim=args.embedding_dim, hidden_size=args.hidden_size,
                      num_layers1=args.encoder_layers, num_layers2=args.decoder_layers,
                      dropout=args.dropout)
        if args.attention or args.self_attention:
            config["score_size"] = args.score_size
        if args.self_attention:
            config["qk_size"] = args.qk_size
        if args.num_heads is not None:
            config["num_heads"] = args.num_heads
        system = TranslationSystem(data, config)
        print(f"训练句对 {len(train_loader.dataset)} | 验证句对 {len(val_loader.dataset)} "
              f"| 中文词表 {len(data.source_vocab)} | 英文词表 {len(data.target_vocab)} "
              f"| {system.device}", flush=True)
        optimizer = torch.optim.AdamW(
            system.model.parameters(), lr=args.lr, weight_decay=args.weight_decay
        )
        scheduler = None
        if args.lr_patience is not None:
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, factor=0.5, patience=args.lr_patience
            )
        print(f"模型 {config} | AdamW lr={args.lr:g} weight_decay={args.weight_decay:g}", flush=True)
        system.fit(optimizer, train_loader, val_loader, args.epochs,
                   patience=args.patience, scheduler=scheduler)
        default_checkpoint = DEFAULT_CHECKPOINT
        if args.num_heads is not None:
            default_checkpoint = MULTI_HEAD_CHECKPOINT
        elif args.self_attention:
            default_checkpoint = SELF_ATTENTION_CHECKPOINT
        elif args.attention:
            default_checkpoint = ATTENTION_CHECKPOINT
        checkpoint = args.checkpoint or default_checkpoint
        system.save(checkpoint)
        print(f"模型和词表已保存到 {checkpoint}")
        return

    if not args.checkpoint.is_file():
        parser.error(f"没有找到模型 {args.checkpoint}，请先运行 python main.py train")
    system = TranslationSystem.load(args.checkpoint)
    decode = partial(system.translate, beam_size=args.beam_size, length_penalty=args.length_penalty)
    if args.command == "translate":
        try:
            print(decode(args.sentence))
        except ValueError as error:
            parser.error(str(error))
    else:
        from src.GUI import GUI

        GUI(decode).run(args.port)


if __name__ == "__main__":
    main()
