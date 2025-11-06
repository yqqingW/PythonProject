# src/data.py
import os
import random
import torch
from datasets import load_dataset
from transformers import AutoTokenizer

PAD = "<pad>"
SOS = "<s>"
EOS = "</s>"

def prepare_tokenizer_and_data(dataset_name, max_len=128):
    """
    Tiny Shakespeare: local raw text -> char-level tokenizer
    IWSLT: HuggingFace mbart tokenizer
    """
    if dataset_name == "tiny_shakespeare":
        # load local tiny shakespeare text
        with open("data/tiny_shakespeare.txt", "r", encoding="utf-8") as f:
            text = f.read()

        # char vocab
        chars = sorted(list(set(text)))
        stoi = {c: i + 4 for i, c in enumerate(chars)}  # 0..3 for specials
        stoi["<pad>"] = 0
        stoi["<s>"] = 1
        stoi["</s>"] = 2
        stoi["<unk>"] = 3
        itos = {i: s for s, i in stoi.items()}
        vocab_size = len(stoi)

        def encode(s):
            return [stoi.get(c, 3) for c in s]

        return {
            "type": "char",
            "text": text,
            "stoi": stoi,
            "itos": itos,
            "vocab_size": vocab_size,
            "encode": encode,
        }

    elif dataset_name == "iwslt":
        tokenizer = AutoTokenizer.from_pretrained("facebook/mbart-large-50", use_fast=True)
        return {"type": "hf", "tokenizer": tokenizer, "vocab_size": tokenizer.vocab_size}

    else:
        raise ValueError("dataset must be tiny_shakespeare or iwslt")


def collate_fn_char(batch, stoi, max_len=128):
    xs, ys = [], []
    for txt in batch:
        txt = txt.strip()
        if not txt:
            continue
        tokens = [1] + [stoi.get(c, 3) for c in txt][: max_len - 2] + [2]  # <s> ... </s>
        xs.append(tokens[:-1])
        ys.append(tokens[1:])

    maxl = max(len(x) for x in xs)
    X = torch.full((len(xs), maxl), stoi["<pad>"], dtype=torch.long)
    Y = torch.full((len(xs), maxl), stoi["<pad>"], dtype=torch.long)

    for i, (x, y) in enumerate(zip(xs, ys)):
        X[i, : len(x)] = torch.tensor(x)
        Y[i, : len(y)] = torch.tensor(y)
    return X, Y

# IWSLT dataprep handled in train.py