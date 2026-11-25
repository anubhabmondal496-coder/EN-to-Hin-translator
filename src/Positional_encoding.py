import math
import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, seq_len: int, dropout: float):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        # 1. Create an empty matrix of shape (seq_len, d_model)
        pe = torch.zeros(seq_len, d_model)

        # 2. Create position vector [0, 1, ..., seq_len-1] -> shape (seq_len, 1)
        position = torch.arange(0, seq_len, dtype=torch.float).unsqueeze(1)

        # 3. Compute 1 / (10000^(2i / d_model)) in log space -> shape (d_model // 2,)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )

        # 4. Apply sin to even columns (0, 2, 4...) and cos to odd columns (1, 3, 5...)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        # 5. Add batch dimension -> shape (1, seq_len, d_model)
        pe = pe.unsqueeze(0)

        # Save as a non-trainable buffer (moves to GPU with the model)
        self.register_buffer("pe", pe)

    def forward(self, x):
        # Slice pe to match the current batch's sequence length and add to embeddings
        x = x + self.pe[:, : x.shape[1], :].requires_grad_(False)
        return self.dropout(x)