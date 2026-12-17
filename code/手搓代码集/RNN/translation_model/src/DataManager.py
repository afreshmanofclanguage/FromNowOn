"""读取中英平行语料，建立词表并准备 teacher forcing 批次。"""

import random
import re
import shutil
import subprocess
import unicodedata
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import URLError
from urllib.request import Request, urlopen
from zipfile import BadZipFile, ZipFile

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader

from .tokens import BOS_ID, EOS_ID, PAD_ID, SPECIAL_TOKENS, UNK_ID


CORPUS_URL = "https://www.manythings.org/anki/cmn-eng.zip"
CORPUS_PATH = Path(__file__).resolve().parents[1] / "data" / "cmn-eng.zip"

DEMO_PAIRS = (
    ("我喜欢猫", "I like cats."),
    ("我喜欢狗", "I like dogs."),
    ("她喜欢猫", "She likes cats."),
    ("她喜欢狗", "She likes dogs."),
    ("他喜欢猫", "He likes cats."),
    ("他喜欢狗", "He likes dogs."),
    ("我喜欢苹果", "I like apples."),
    ("她喜欢苹果", "She likes apples."),
    ("他喜欢苹果", "He likes apples."),
    ("我喜欢梨", "I like pears."),
    ("她喜欢梨", "She likes pears."),
    ("他喜欢梨", "He likes pears."),
)


def chinese_tokens(text):
    return [char for char in unicodedata.normalize("NFKC", text) if not char.isspace()]


def english_tokens(text):
    text = unicodedata.normalize("NFKC", text).lower().replace("’", "'")
    return re.findall(r"\w+(?:'\w+)*|[^\w\s]", text)


def build_vocab(sentences, min_count):
    counts = Counter(token for sentence in sentences for token in sentence)
    tokens = [token for token, count in counts.most_common() if count >= min_count]
    return {token: index for index, token in enumerate((*SPECIAL_TOKENS, *tokens))}


def collate_pairs(batch):
    source, target = zip(*batch)
    source_lengths = torch.tensor([ids.numel() for ids in source], dtype=torch.long)
    source = pad_sequence(source, batch_first=True, padding_value=PAD_ID)
    # 分开补齐，保证每条译文的 <eos> 只作为目标出现。
    decoder_inputs = pad_sequence([ids[:-1] for ids in target], batch_first=True,
                                  padding_value=PAD_ID)
    labels = pad_sequence([ids[1:] for ids in target], batch_first=True,
                          padding_value=PAD_ID)
    return source, source_lengths, decoder_inputs, labels


def download_corpus(destination):
    request = Request(CORPUS_URL, headers={
        "User-Agent": "Mozilla/5.0", "Accept": "application/zip, */*",
    })
    try:
        with urlopen(request, timeout=30) as response, destination.open("wb") as output:
            shutil.copyfileobj(response, output)
    except (URLError, TimeoutError) as error:
        curl = shutil.which("curl")
        if curl is None:
            raise ValueError(f"语料下载失败：{error}") from error
        try:
            subprocess.run(
                [curl, "--fail", "--location", "--silent", "--show-error", "--max-time", "60",
                 "--output", str(destination), CORPUS_URL],
                check=True,
            )
        except subprocess.CalledProcessError as failure:
            raise ValueError("Python 和 curl 均未能下载语料") from failure
    with ZipFile(destination) as archive:
        if "cmn.txt" not in archive.namelist() or archive.testzip() is not None:
            raise BadZipFile("压缩包缺少 cmn.txt 或未通过完整性校验")


def read_pairs(corpus_path):
    if corpus_path is None:
        if not CORPUS_PATH.exists():
            CORPUS_PATH.parent.mkdir(parents=True, exist_ok=True)
            print(f"正在下载中英平行语料 {CORPUS_URL}", flush=True)
            with TemporaryDirectory(dir=CORPUS_PATH.parent) as directory:
                download = Path(directory) / CORPUS_PATH.name
                try:
                    download_corpus(download)
                except (OSError, BadZipFile, ValueError) as error:
                    raise ValueError(
                        f"无法下载中英语料（{error}）。可下载压缩包放到 {CORPUS_PATH}，"
                        "或用 --corpus 指定本地 TSV。"
                    ) from error
                download.replace(CORPUS_PATH)
        # ManyThings 的 cmn.txt 格式为英文、中文、来源信息。
        with ZipFile(CORPUS_PATH) as archive:
            with archive.open("cmn.txt") as raw:
                for line in raw:
                    fields = line.decode("utf-8-sig").rstrip("\r\n").split("\t", 2)
                    if len(fields) >= 2:
                        yield fields[1], fields[0]
    else:
        # 用户提供的 UTF-8 TSV 每行依次为中文和英文。
        with Path(corpus_path).open(encoding="utf-8-sig") as raw:
            for number, line in enumerate(raw, 1):
                if not line.strip():
                    continue
                fields = line.rstrip("\r\n").split("\t")
                if len(fields) != 2:
                    raise ValueError(f"语料第 {number} 行应为中文、Tab、英文")
                yield fields[0], fields[1]


class DataManager:
    def __init__(self, source_vocab, target_vocab):
        self.source_vocab = source_vocab
        self.target_vocab = target_vocab
        self.target_words = {index: token for token, index in target_vocab.items()}

    def encode(self, sentence):
        ids = [self.source_vocab.get(token, UNK_ID) for token in chinese_tokens(sentence)]
        return torch.tensor([BOS_ID, *ids, EOS_ID], dtype=torch.long)

    def decode(self, token_ids):
        text = " ".join(self.target_words[index] for index in token_ids)
        text = re.sub(r"\s+([.,!?;:%)\]])", r"\1", text)
        text = re.sub(r"([(\[])\s+", r"\1", text)
        return text[:1].upper() + text[1:]

    @classmethod
    def prepare(cls, corpus_path=None, max_pairs=12000, batch_size=64, seed=0, demo=False):
        pairs = DEMO_PAIRS if demo else read_pairs(corpus_path)
        tokenized = set()
        for source, target in pairs:
            source = tuple(chinese_tokens(source))
            target = tuple(english_tokens(target))
            if 1 <= len(source) <= 40 and 1 <= len(target) <= 30:
                tokenized.add((source, target))
        selected = sorted(tokenized)
        rng = random.Random(seed)
        rng.shuffle(selected)
        selected = selected[:max_pairs]

        # 同一个中文源句的不同译法留在同一侧，避免把同一输入泄漏到验证集。
        sources = list(dict.fromkeys(source for source, _ in selected))
        if len(sources) < 2:
            raise ValueError("语料至少需要两条不同的有效中文源句")
        validation_sources = set(sources[:max(1, len(sources) // 10)])
        train_pairs = [pair for pair in selected if pair[0] not in validation_sources]
        validation_pairs = [pair for pair in selected if pair[0] in validation_sources]
        min_count = 1 if demo else 2
        manager = cls(
            build_vocab((source for source, _ in train_pairs), min_count),
            build_vocab((target for _, target in train_pairs), min_count),
        )

        def encode_pairs(items):
            return [
                (manager.encode("".join(source)), torch.tensor(
                    [BOS_ID, *(manager.target_vocab.get(token, UNK_ID) for token in target), EOS_ID],
                    dtype=torch.long,
                ))
                for source, target in items
            ]

        train_loader = DataLoader(encode_pairs(train_pairs), batch_size=batch_size,
                                  shuffle=True, collate_fn=collate_pairs)
        val_loader = DataLoader(encode_pairs(validation_pairs), batch_size=batch_size,
                                collate_fn=collate_pairs)
        return manager, train_loader, val_loader
