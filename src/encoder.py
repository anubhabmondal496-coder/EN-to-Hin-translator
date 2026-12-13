import torch
import torch.nn as nn

try:
    from .attention import MultiHeadAttentionBlock
    from .feedforwardNetwork import FeedForwardBlock
    from .layerNorm import LayerNormalization
except ImportError:
    from attention import MultiHeadAttentionBlock
    from feedforwardNetwork import FeedForwardBlock
    from layerNorm import LayerNormalization


class ResidualConnection(nn.Module):
    """Pre-norm residual connection: x + Dropout(Sublayer(LayerNorm(x)))."""

    def __init__(self, features: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.norm = LayerNormalization(features)

    def forward(self, x: torch.Tensor, sublayer) -> torch.Tensor:
        return x + self.dropout(sublayer(self.norm(x)))


class EncoderBlock(nn.Module):
    """Single Transformer encoder layer with self-attention and feed-forward sublayers."""

    def __init__(
        self,
        features: int,
        self_attention_block: MultiHeadAttentionBlock,
        feed_forward_block: FeedForwardBlock,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.self_attention_block = self_attention_block
        self.feed_forward_block = feed_forward_block
        self.residual_connections = nn.ModuleList(
            [ResidualConnection(features, dropout) for _ in range(2)]
        )

    def forward(self, x: torch.Tensor, src_mask: torch.Tensor | None = None) -> torch.Tensor:
        x = self.residual_connections[0](
            x, lambda norm_x: self.self_attention_block(norm_x, norm_x, norm_x, src_mask)
        )
        x = self.residual_connections[1](x, self.feed_forward_block)
        return x


class Encoder(nn.Module):
    """Stack of N Transformer encoder blocks followed by final LayerNormalization."""

    def __init__(self, features: int, layers: nn.ModuleList) -> None:
        super().__init__()
        self.layers = layers
        self.norm = LayerNormalization(features)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, mask)
        return self.norm(x)


def build_encoder(
    d_model: int = 512,
    n_heads: int = 8,
    n_layers: int = 6,
    d_ff: int = 2048,
    dropout: float = 0.1,
) -> Encoder:
    """Builds an N-layer Transformer encoder with distinct attention and FFN blocks per layer."""
    layers = nn.ModuleList(
        [
            EncoderBlock(
                features=d_model,
                self_attention_block=MultiHeadAttentionBlock(d_model, n_heads, dropout),
                feed_forward_block=FeedForwardBlock(d_model, d_ff, dropout),
                dropout=dropout,
            )
            for _ in range(n_layers)
        ]
    )
    return Encoder(features=d_model, layers=layers)


if __name__ == "__main__":
    B, S, d_model = 2, 10, 512
    dummy_input = torch.randn(B, S, d_model)
    # Example padding mask: [B, 1, 1, S], masking out the last 2 tokens
    dummy_mask = torch.ones(B, 1, 1, S)
    dummy_mask[:, :, :, -2:] = 0

    encoder = build_encoder(d_model=d_model, n_heads=8, n_layers=6, d_ff=2048, dropout=0.1)
    output = encoder(dummy_input, mask=dummy_mask)

    print("Encoder layers:", len(encoder.layers))
    print("Input shape   :", dummy_input.shape)
    print("Output shape  :", output.shape)
    print("Contains NaN  :", torch.isnan(output).any().item())
