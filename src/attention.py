import math
import torch
import torch.nn as nn


class MultiHeadAttentionBlock(nn.Module):
    def __init__(self, d_model: int, h: int = 8, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.h = h
        assert d_model % h == 0, "d_model must be divisible by h"

        self.d_k = d_model // h

        # Learnable projection matrices: W_q, W_k, W_v, W_o
        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)

        self.dropout = nn.Dropout(dropout)

    @staticmethod
    def attention(query, key, value, mask, dropout: nn.Dropout | None):
        d_k = query.shape[-1]

        attention_scores = (query @ key.transpose(-2, -1)) / math.sqrt(d_k)
        if mask is not None:
            attention_scores = attention_scores.masked_fill(mask == 0, -1e9)

        attention_scores = attention_scores.softmax(dim=-1)

        if dropout is not None:
            attention_scores = dropout(attention_scores)

        return (attention_scores @ value), attention_scores

    def forward(self, q, k, v, mask=None):
        query = self.w_q(q)
        key = self.w_k(k)
        value = self.w_v(v)

        # Split d_model across h attention heads: (B, S, d_model) -> (B, h, S, d_k)
        query = query.view(query.shape[0], query.shape[1], self.h, self.d_k).transpose(1, 2)
        key = key.view(key.shape[0], key.shape[1], self.h, self.d_k).transpose(1, 2)
        value = value.view(value.shape[0], value.shape[1], self.h, self.d_k).transpose(1, 2)

        x, self.attention_scores = MultiHeadAttentionBlock.attention(
            query, key, value, mask, self.dropout
        )

        # Concatenate all h heads back to (B, S, d_model)
        x = x.transpose(1, 2).contiguous().view(x.shape[0], -1, self.h * self.d_k)

        return self.w_o(x)


if __name__ == "__main__":
    B, S, d_model, h = 2, 10, 512, 8
    dummy_input = torch.randn(B, S, d_model)

    mha = MultiHeadAttentionBlock(d_model=d_model, h=h, dropout=0.1)

    output = mha(dummy_input, dummy_input, dummy_input)

    print("Input shape           :", dummy_input.shape)          # [2, 10, 512]
    print("Output shape          :", output.shape)               # [2, 10, 512]
    print("Attention heads (h)   :", mha.h, "d_k:", mha.d_k)     # 8, 64
    print("Attention scores shape:", mha.attention_scores.shape) # [2, 8, 10, 10]