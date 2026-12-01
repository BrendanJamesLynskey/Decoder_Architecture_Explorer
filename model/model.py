"""Float reference model of the token engine (REQ-MOD-1). Its architecture matches the RTL exactly:
pre-norm decoder, learned token + position embeddings, causal multi-head attention with no biases and scores scaled
by 1/sqrt(d_head) = 0.25, ReLU FFN with biases, LayerNorm with scale and shift (eps = 1/256, matching the hardware's
"variance + 1 LSB" in Q8.8), final LayerNorm, LM head tied to the token embedding (no bias)."""
from dataclasses import dataclass, asdict
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Config:
    vocab: int = 512
    d_model: int = 64
    n_heads: int = 4
    d_ff: int = 256
    n_layers: int = 2
    ctx: int = 128
    ln_eps: float = 1.0 / 256

    @property
    def d_head(self):
        return self.d_model // self.n_heads


class Attention(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.c = c
        self.wq = nn.Linear(c.d_model, c.d_model, bias=False)
        self.wk = nn.Linear(c.d_model, c.d_model, bias=False)
        self.wv = nn.Linear(c.d_model, c.d_model, bias=False)
        self.wo = nn.Linear(c.d_model, c.d_model, bias=False)
        self.register_buffer("mask", torch.tril(torch.ones(c.ctx, c.ctx, dtype=torch.bool)), persistent=False)

    def forward(self, x):
        B, T, D = x.shape
        h, dh = self.c.n_heads, self.c.d_head
        q = self.wq(x).view(B, T, h, dh).transpose(1, 2)
        k = self.wk(x).view(B, T, h, dh).transpose(1, 2)
        v = self.wv(x).view(B, T, h, dh).transpose(1, 2)
        s = (q @ k.transpose(-2, -1)) * (dh ** -0.5)
        s = s.masked_fill(~self.mask[:T, :T], float("-inf"))
        y = F.softmax(s, dim=-1) @ v
        return self.wo(y.transpose(1, 2).reshape(B, T, D))


class Block(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.ln1 = nn.LayerNorm(c.d_model, eps=c.ln_eps)
        self.attn = Attention(c)
        self.ln2 = nn.LayerNorm(c.d_model, eps=c.ln_eps)
        self.w1 = nn.Linear(c.d_model, c.d_ff, bias=True)
        self.w2 = nn.Linear(c.d_ff, c.d_model, bias=True)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.w2(F.relu(self.w1(self.ln2(x))))


class Decoder(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.c = c
        self.tok = nn.Embedding(c.vocab, c.d_model)
        self.pos = nn.Embedding(c.ctx, c.d_model)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.n_layers))
        self.ln_f = nn.LayerNorm(c.d_model, eps=c.ln_eps)
        self.apply(self._init)
        for b in self.blocks:  # GPT-2 style scaled init on residual projections
            nn.init.normal_(b.attn.wo.weight, std=0.02 / (2 * c.n_layers) ** 0.5)
            nn.init.normal_(b.w2.weight, std=0.02 / (2 * c.n_layers) ** 0.5)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        x = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))
        for b in self.blocks:
            x = b(x)
        logits = self.ln_f(x) @ self.tok.weight.T
        loss = None if targets is None else F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss

    def n_params(self):
        return sum(p.numel() for p in self.parameters())
