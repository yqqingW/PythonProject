# src/model.py
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---- Positional Encoding ----
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x: (B, T, d_model)
        x = x + self.pe[:, : x.size(1)]
        return x

# ---- Scaled Dot-Product Attention implemented inside MultiHeadAttention ----
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads, dropout=0.1):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_head = d_model // num_heads
        self.num_heads = num_heads
        self.scale = self.d_head ** 0.5

        self.q_lin = nn.Linear(d_model, d_model)
        self.k_lin = nn.Linear(d_model, d_model)
        self.v_lin = nn.Linear(d_model, d_model)
        self.out_lin = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, q, k, v, mask=None):
        # q,k,v: (B, T, d_model)
        B = q.size(0)
        def shape(x):
            # -> (B, heads, T, d_head)
            return x.view(B, -1, self.num_heads, self.d_head).transpose(1,2)
        Q = shape(self.q_lin(q))
        K = shape(self.k_lin(k))
        V = shape(self.v_lin(v))
        # Scaled dot product
        # (B, heads, T_q, d_head) @ (B, heads, d_head, T_k) -> (B, heads, T_q, T_k)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale
        if mask is not None:
            # mask: (B, 1, T_q, T_k) or (B, T_q, T_k)
            scores = scores.masked_fill(mask == 0, float('-inf'))
        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        context = torch.matmul(attn, V)  # (B, heads, Tq, d_head)
        context = context.transpose(1,2).contiguous().view(B, -1, self.num_heads * self.d_head)
        out = self.out_lin(context)
        return out, attn

# ---- Position-wise Feed-Forward ----
class PositionwiseFFN(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )
    def forward(self, x):
        return self.net(x)

# ---- Encoder / Decoder Layer ----
class EncoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.ffn = PositionwiseFFN(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model, eps=1e-6)
        self.norm2 = nn.LayerNorm(d_model, eps=1e-6)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        # Self-attention
        attn_out, attn = self.self_attn(x, x, x, mask)
        x = self.norm1(x + self.dropout(attn_out))
        ffn_out = self.ffn(x)
        x = self.norm2(x + ffn_out)
        return x, attn

class DecoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.cross_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.ffn = PositionwiseFFN(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model, eps=1e-6)
        self.norm2 = nn.LayerNorm(d_model, eps=1e-6)
        self.norm3 = nn.LayerNorm(d_model, eps=1e-6)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, enc_out, src_mask=None, tgt_mask=None):
        attn_out, self_attn = self.self_attn(x, x, x, tgt_mask)
        x = self.norm1(x + self.dropout(attn_out))
        cross_out, cross_attn = self.cross_attn(x, enc_out, enc_out, src_mask)
        x = self.norm2(x + self.dropout(cross_out))
        ffn_out = self.ffn(x)
        x = self.norm3(x + ffn_out)
        return x, self_attn, cross_attn

# ---- Full Encoder / Decoder / Transformer ----
class Encoder(nn.Module):
    def __init__(self, vocab_size, d_model, n_layers, num_heads, d_ff, max_len=512, dropout=0.1):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = PositionalEncoding(d_model, max_len)
        self.layers = nn.ModuleList([EncoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model, eps=1e-6)

    def forward(self, src, src_mask=None):
        x = self.tok_emb(src) * math.sqrt(self.tok_emb.embedding_dim)
        x = self.pos_emb(x)
        attns = []
        for layer in self.layers:
            x, attn = layer(x, src_mask)
            attns.append(attn)
        x = self.norm(x)
        return x, attns

class Decoder(nn.Module):
    def __init__(self, vocab_size, d_model, n_layers, num_heads, d_ff, max_len=512, dropout=0.1):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = PositionalEncoding(d_model, max_len)
        self.layers = nn.ModuleList([DecoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model, eps=1e-6)

    def forward(self, tgt, enc_out, src_mask=None, tgt_mask=None):
        x = self.tok_emb(tgt) * math.sqrt(self.tok_emb.embedding_dim)
        x = self.pos_emb(x)
        self_attns = []
        cross_attns = []
        for layer in self.layers:
            x, self_attn, cross_attn = layer(x, enc_out, src_mask, tgt_mask)
            self_attns.append(self_attn)
            cross_attns.append(cross_attn)
        x = self.norm(x)
        return x, self_attns, cross_attns

class Transformer(nn.Module):
    def __init__(self, src_vocab, tgt_vocab, d_model=512, n_layers=6, num_heads=8, d_ff=2048, max_len=512, dropout=0.1):
        super().__init__()
        self.encoder = Encoder(src_vocab, d_model, n_layers, num_heads, d_ff, max_len, dropout)
        self.decoder = Decoder(tgt_vocab, d_model, n_layers, num_heads, d_ff, max_len, dropout)
        self.generator = nn.Linear(d_model, tgt_vocab)

    def make_src_mask(self, src, pad_idx):
        # src: (B, S)
        mask = (src != pad_idx).unsqueeze(1).unsqueeze(2)  # (B,1,1,S)
        return mask  # used in attention where 0 = masked

    def make_tgt_mask(self, tgt, pad_idx):
        B, T = tgt.size()
        mask = (tgt != pad_idx).unsqueeze(1).unsqueeze(2)  # (B,1,1,T)
        # subsequent (causal) mask
        subsequent = torch.triu(torch.ones((1, T, T), device=tgt.device), diagonal=1).bool()  # (1,T,T)
        mask = mask & (~subsequent)  # broadcast: (B,1,T,T)
        return mask

    def forward(self, src, tgt, src_pad_idx, tgt_pad_idx):
        src_mask = self.make_src_mask(src, src_pad_idx)
        tgt_mask = self.make_tgt_mask(tgt, tgt_pad_idx)
        enc_out, enc_attns = self.encoder(src, src_mask)
        dec_out, self_attns, cross_attns = self.decoder(tgt, enc_out, src_mask, tgt_mask)
        logits = self.generator(dec_out)
        return logits, enc_attns, self_attns, cross_attns
