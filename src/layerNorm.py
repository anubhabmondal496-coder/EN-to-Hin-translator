import torch
import torch.nn as nn


class LayerNormalization(nn.Module):
    def __init__(self, features: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.alpha = nn.Parameter(torch.ones(features))
        self.bias = nn.Parameter(torch.zeros(features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        return self.alpha * (x - mean) / torch.sqrt(var + self.eps) + self.bias


if __name__ == "__main__":
    B, S, d_model = 2, 10, 512
    dummy_input = torch.randn(B, S, d_model)

    layer_norm = LayerNormalization(features=d_model)
    output = layer_norm(dummy_input)

    print("Input shape :", dummy_input.shape)
    print("Output shape:", output.shape)
    print("Mean (approx 0):", output.mean(dim=-1).abs().max().item())
    print("Std  (approx 1):", output.std(dim=-1, unbiased=False).mean().item())
