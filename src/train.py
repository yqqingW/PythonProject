# src/train.py
import argparse
import os
import math
import time
from typing import List, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from datasets import load_dataset
from transformers import AutoTokenizer
from model import Transformer
from data import prepare_tokenizer_and_data, collate_fn_char
from utils import set_seed, save_model
from tqdm import tqdm
import matplotlib.pyplot as plt


class CharDataset(Dataset):
    def __init__(self, text: str, stoi: dict, max_len: int = 128):
        # store raw text; we will produce samples as short lines for collate
        # Here we simply split by newline to make short samples
        self.lines = [ln for ln in text.splitlines() if ln.strip()]
        if len(self.lines) == 0:
            # fallback: chunk the text by windows
            self.lines = [text[i:i+max_len] for i in range(0, max(1,len(text)), max(1, max_len))]
        self.stoi = stoi
        self.max_len = max_len

    def __len__(self):
        return len(self.lines)

    def __getitem__(self, idx):
        return self.lines[idx]


def build_dataloaders_char(text: str, stoi: dict, batch_size: int, max_len: int = 128):
    dataset = CharDataset(text, stoi, max_len=max_len)
    # We'll use simple DataLoader with collate_fn that tokenizes lines
    def collate(batch: List[str]):
        X, Y = collate_fn_char(batch, stoi, max_len=max_len)
        return X, Y

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=collate)
    return loader


def train_epoch(model: nn.Module, dataloader: DataLoader, optimizer, device, pad_idx, scheduler=None, clip=1.0):
    model.train()
    total_loss = 0.0
    criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)
    for src, tgt in tqdm(dataloader, desc="train"):
        src = src.to(device)
        tgt = tgt.to(device)
        decoder_in = torch.cat([torch.full((tgt.size(0), 1), 1, dtype=torch.long, device=device), tgt[:, :-1]], dim=1)
        logits, *_ = model(src, decoder_in, pad_idx, pad_idx)
        B, T, V = logits.size()
        loss = criterion(logits.view(B * T, V), tgt.view(B * T))
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        total_loss += loss.item()
    return total_loss / len(dataloader)


def eval_epoch(model: nn.Module, dataloader: DataLoader, device, pad_idx):
    model.eval()
    criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)
    total_loss = 0.0
    with torch.no_grad():
        for src, tgt in tqdm(dataloader, desc="eval"):
            src = src.to(device)
            tgt = tgt.to(device)
            decoder_in = torch.cat([torch.full((tgt.size(0), 1), 1, dtype=torch.long, device=device), tgt[:, :-1]], dim=1)
            logits, *_ = model(src, decoder_in, pad_idx, pad_idx)
            B, T, V = logits.size()
            loss = criterion(logits.view(B * T, V), tgt.view(B * T))
            total_loss += loss.item()
    return total_loss / len(dataloader)


def run_tiny_shakespeare(args):
    print("Loading Tiny Shakespeare (local file)...")
    meta = prepare_tokenizer_and_data("tiny_shakespeare", max_len=args.max_len)
    text = meta.get("text")
    if text is None:
        raise RuntimeError("tiny_shakespeare text not found in prepare_tokenizer_and_data output")
    stoi = meta["stoi"]
    vocab_size = meta["vocab_size"]

    # split by characters for train/val -- we keep line-based sampling in dataloader
    split_idx = int(0.9 * len(text))
    train_text = text[:split_idx]
    val_text = text[split_idx:]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Transformer(src_vocab=vocab_size, tgt_vocab=vocab_size,
                        d_model=args.d_model, n_layers=args.n_layers, num_heads=args.n_heads,
                        d_ff=args.d_ff, max_len=args.max_len).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    pad_idx = stoi["<pad>"]

    train_loader = build_dataloaders_char(train_text, stoi, args.batch_size, max_len=args.max_len)
    val_loader = build_dataloaders_char(val_text, stoi, args.batch_size, max_len=args.max_len)

    best_val = float("inf")
    train_losses, val_losses = [], []
    os.makedirs(args.save_dir, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        train_loss = train_epoch(model, train_loader, optimizer, device, pad_idx, clip=1.0)
        val_loss = eval_epoch(model, val_loader, device, pad_idx)
        train_losses.append(train_loss); val_losses.append(val_loss)
        print(f"Epoch {epoch} train_loss={train_loss:.4f} val_loss={val_loss:.4f}")
        if val_loss < best_val:
            best_val = val_loss
            save_model(model, optimizer, os.path.join(args.save_dir, "best.pt"), epoch)

    plt.plot(train_losses, label='train')
    plt.plot(val_losses, label='val')
    plt.legend(); plt.savefig(os.path.join(args.save_dir, "loss.png"))
    print("Finished training tiny_shakespeare. Best val:", best_val)


def run_iwslt(args):
    print("Loading IWSLT2017 (subset) via HuggingFace datasets...")

    model_name = "Helsinki-NLP/opus-mt-en-de"
    from transformers import AutoModelForSeq2SeqLM

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    hf_model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

    ds = load_dataset("iwslt2017", "iwslt2017-en-de")
    train = ds["train"].select(range(min(20000, len(ds["train"]))))
    val = ds["validation"].select(range(min(2000, len(ds["validation"]))))
    src_lang = "en"; tgt_lang = "de"

    def encode_pair(pair):
        s = tokenizer(pair["translation"][src_lang], truncation=True, max_length=args.max_len, padding='max_length', return_tensors='pt')["input_ids"].squeeze(0)
        t = tokenizer(pair["translation"][tgt_lang], truncation=True, max_length=args.max_len, padding='max_length', return_tensors='pt')["input_ids"].squeeze(0)
        return s, t

    train_pairs = [encode_pair(ex) for ex in train]
    val_pairs = [encode_pair(ex) for ex in val]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocab_size = tokenizer.vocab_size

    model = Transformer(
        vocab_size, vocab_size,
        d_model=args.d_model, n_layers=args.n_layers,
        num_heads=args.n_heads, d_ff=args.d_ff,
        max_len=args.max_len
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    best_val = float('inf')
    train_losses = []; val_losses = []
    os.makedirs(args.save_dir, exist_ok=True)

    for epoch in range(1, args.epochs+1):
        model.train()
        total_loss = 0.0
        for i in range(0, len(train_pairs), args.batch_size):
            batch = train_pairs[i:i+args.batch_size]
            srcs = torch.stack([b[0] for b in batch]).to(device)
            tgts = torch.stack([b[1] for b in batch]).to(device)

            decoder_in = torch.cat(
                [torch.full((tgts.size(0), 1), tokenizer.eos_token_id, dtype=torch.long, device=device),
                 tgts[:, :-1]], dim=1
            )

            logits, *_ = model(srcs, decoder_in, tokenizer.pad_token_id, tokenizer.pad_token_id)
            loss = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_token_id)(
                logits.view(-1, logits.size(-1)),
                tgts.view(-1)
            )
            optimizer.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()

        avg_train = total_loss / max(1, (len(train_pairs)/args.batch_size))

        # validation
        model.eval(); total_val = 0.0
        with torch.no_grad():
            for i in range(0, len(val_pairs), args.batch_size):
                batch = val_pairs[i:i+args.batch_size]
                srcs = torch.stack([b[0] for b in batch]).to(device)
                tgts = torch.stack([b[1] for b in batch]).to(device)
                decoder_in = torch.cat(
                    [torch.full((tgts.size(0), 1), tokenizer.eos_token_id, dtype=torch.long, device=device),
                     tgts[:, :-1]], dim=1
                )
                logits, *_ = model(srcs, decoder_in, tokenizer.pad_token_id, tokenizer.pad_token_id)
                loss = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_token_id)(
                    logits.view(-1, logits.size(-1)), tgts.view(-1))
                total_val += loss.item()

        avg_val = total_val / max(1, (len(val_pairs)/args.batch_size))
        train_losses.append(avg_train); val_losses.append(avg_val)

        print(f"Epoch {epoch} train={avg_train:.4f} val={avg_val:.4f}")
        if avg_val < best_val:
            best_val = avg_val
            save_model(model, optimizer, os.path.join(args.save_dir, "best.pt"), epoch)

    plt.plot(train_losses, label='train'); plt.plot(val_losses, label='val'); plt.legend(); plt.savefig(os.path.join(args.save_dir, "loss.png"))
    print("Finished iwslt. Best val:", best_val)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="tiny_shakespeare", choices=["tiny_shakespeare","iwslt"])
    parser.add_argument("--save_dir", type=str, default="results/run")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--d_model", type=int, default=256)
    parser.add_argument("--n_layers", type=int, default=4)
    parser.add_argument("--n_heads", type=int, default=8)
    parser.add_argument("--d_ff", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_len", type=int, default=128)
    args = parser.parse_args()
    os.makedirs(args.save_dir, exist_ok=True)
    set_seed(args.seed)
    if args.dataset == "tiny_shakespeare":
        run_tiny_shakespeare(args)
    else:
        run_iwslt(args)
