import torch
from transformers import AutoTokenizer
from model import Transformer
from utils import load_model

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

config = dict(
    d_model=256,
    n_layers=4,
    num_heads=8,
    d_ff=1024,
    max_len=128,
)

ckpt_path = "results/iwslt/best.pt"
model_name = "Helsinki-NLP/opus-mt-en-de"

# tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_name)
vocab_size = tokenizer.vocab_size

# build model
model = Transformer(
    vocab_size, vocab_size,
    d_model=config["d_model"],
    n_layers=config["n_layers"],
    num_heads=config["num_heads"],
    d_ff=config["d_ff"],
    max_len=config["max_len"],
).to(device)

optimizer = torch.optim.AdamW(model.parameters())
load_model(model, optimizer, ckpt_path)

model.eval()

# sample sentence
src_text = "Hello, how are you?"
inputs = tokenizer(src_text, return_tensors="pt", padding=True).to(device)
src_ids = inputs["input_ids"]

# autoregressive decode
tgt = torch.tensor([[tokenizer.eos_token_id]], device=device)
for _ in range(50):
    logits, *_ = model(src_ids, tgt, tokenizer.pad_token_id, tokenizer.pad_token_id)
    next_id = logits[:, -1, :].argmax(-1, keepdim=True)
    tgt = torch.cat([tgt, next_id], dim=1)
    if next_id.item() == tokenizer.eos_token_id:
        break

out = tokenizer.decode(tgt[0], skip_special_tokens=True)
print("Input:", src_text)
print("Output:", out)
