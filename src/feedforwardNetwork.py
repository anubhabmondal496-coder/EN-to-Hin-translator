import torch
import torch.nn as nn


class FeedForwardBlock(nn.Module):
    def __init__(self, d_model: int = 512, d_ff: int = 2048, dropout: float = 0.1) -> None:
        super().__init__()
        self.linear_1 = nn.Linear(d_model, d_ff)
        self.dropout = nn.Dropout(dropout)
        self.linear_2 = nn.Linear(d_ff, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (B, S, d_model) -> (B, S, d_ff) -> (B, S, d_model)
        return self.linear_2(self.dropout(torch.relu(self.linear_1(x))))


if __name__ == "__main__":
    B, S, d_model, d_ff = 2, 10, 512, 2048
    dummy_input = torch.randn(B, S, d_model)

    ffn = FeedForwardBlock(d_model=d_model, d_ff=d_ff, dropout=0.1)
    output = ffn(dummy_input)

    print("Input shape :", dummy_input.shape)
    print("Hidden dim  :", ffn.linear_1.out_features)
    print("Output shape:", output.shape)
