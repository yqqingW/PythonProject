import torch
from datasets import load_dataset
from model import Transformer
from utils import load_model
from data import prepare_tokenizer_and_data
from sacrebleu import corpus_bleu

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# Load char tokenizer + text encoding
meta = prepare_tokenizer_and_data("tiny_shakespeare")
stoi = meta["stoi"]; itos = meta["itos"]; vocab_size = meta["vocab_size"]

# Create model
d_model = 256; n_layers = 4; n_heads = 8; d_ff = 1024; max_len = 128
model = Transformer(vocab_size, vocab_size, d_model, n_layers, n_heads, d_ff, max_len).to(device)
load_model(model, None, "results/tiny/best.pt")
model.eval()

def encode(s):
    return [stoi.get(c, stoi["<unk>"]) for c in s]

def decode(tokens):
    return "".join([itos[t] for t in tokens if t in itos])

def generate(text, max_len=200):
    x = torch.tensor([encode(text)], dtype=torch.long, device=device)
    y = torch.tensor([[stoi["<s>"]]], dtype=torch.long, device=device)

    for _ in range(max_len):
        logits = model(x, y, stoi["<pad>"], stoi["<pad>"])[0]
        next_token = logits[:,-1].argmax(dim=-1).item()
        y = torch.cat([y, torch.tensor([[next_token]], device=device)], dim=1)
        if next_token == stoi["</s>"]:
            break

    return decode(y[0].tolist())

# Use 100 samples from Shakespeare dataset for BLEU proxy
dataset = load_dataset("karpathy/tiny_shakespeare")["train"]["text"][:100]

refs = []
preds = []

print("Evaluating on character generation...")

for i, text in enumerate(dataset):
    inp = text[:50]   # prompt
    pred = generate(inp)
    preds.append(pred)
    refs.append([text])

bleu = corpus_bleu(preds, refs)
print("BLEU (char-level proxy):", bleu.score)


