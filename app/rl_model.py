"""Standalone inference using the GPT architecture from Assignment5_RL.ipynb."""

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


def causal_attention_mask(n_dest, n_src, device):
    """Allow each query to attend only to its own position and earlier keys."""
    i = torch.arange(n_dest, device=device).unsqueeze(1)
    j = torch.arange(n_src, device=device).unsqueeze(0)
    return i >= j


class TokenAndPositionEmbedding(nn.Module):
    def __init__(self, max_len, vocab_size, embed_dim):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, embed_dim)
        self.pos_emb = nn.Embedding(max_len, embed_dim)

    def forward(self, x):
        positions = torch.arange(x.size(1), device=x.device).unsqueeze(0)
        pos_embeddings = self.pos_emb(positions)
        token_embeddings = self.token_emb(x)
        return token_embeddings + pos_embeddings


class TransformerBlock(nn.Module):
    def __init__(self, num_heads, embed_dim, ff_dim, dropout_rate=0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim, num_heads, dropout=dropout_rate, batch_first=True
        )
        self.ln_1 = nn.LayerNorm(embed_dim)
        self.dropout_1 = nn.Dropout(dropout_rate)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, ff_dim),
            nn.ReLU(),
            nn.Linear(ff_dim, embed_dim),
            nn.Dropout(dropout_rate),
        )
        self.ln_2 = nn.LayerNorm(embed_dim)

    def forward(self, x):
        seq_len = x.size(1)
        allowed = causal_attention_mask(seq_len, seq_len, x.device)
        # MultiheadAttention uses True to block an attention position.
        attn_output, attn_weights = self.attn(
            x, x, x,
            attn_mask=~allowed,
            need_weights=True,
            average_attn_weights=True,
        )
        x = self.ln_1(x + self.dropout_1(attn_output))
        x = self.ln_2(x + self.ffn(x))
        return x, attn_weights


class GPT(nn.Module):
    def __init__(self, max_len, vocab_size, embed_dim, num_heads, ff_dim):
        super().__init__()
        self.embed = TokenAndPositionEmbedding(max_len, vocab_size, embed_dim)
        self.transformer = TransformerBlock(num_heads, embed_dim, ff_dim)
        self.lm_head = nn.Linear(embed_dim, vocab_size)

    def forward(self, x):
        x = self.embed(x)
        x, attn_weights = self.transformer(x)
        logits = self.lm_head(x)
        return logits, attn_weights


class RLTextGenerator:
    def __init__(self, model, vocab, seq_len):
        self.model = model
        self.vocab = vocab
        self.inv_vocab = {index: word for word, index in vocab.items()}
        self.seq_len = seq_len

    @classmethod
    def from_checkpoint(cls, path: Path):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        model = GPT(**checkpoint["config"]).to("cpu")
        model.load_state_dict(checkpoint["model_state"], strict=True)
        model.eval()
        model.requires_grad_(False)
        return cls(model, checkpoint["vocab"], checkpoint["config"]["max_len"])

    @torch.inference_mode()
    def generate(self, prompt: str) -> list[str]:
        tokens = [
            self.vocab.get(word, self.vocab["<UNK>"])
            for word in prompt.lower().split()
        ]
        if not tokens:
            raise ValueError("Prompt must contain at least one word.")

        new_words = []
        for _ in range(8):
            context = torch.tensor([tokens[-self.seq_len:]], dtype=torch.long)
            logits, _ = self.model(context)
            next_logits = logits[0, -1].clone()
            next_logits[[self.vocab["<PAD>"], self.vocab["<UNK>"]]] = -torch.inf
            # Evaluation uses temperature 1.0 and the full remaining vocabulary.
            probs = F.softmax(next_logits / 1.0, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1).item()
            tokens.append(next_id)
            new_words.append(self.inv_vocab[next_id])

        return new_words
