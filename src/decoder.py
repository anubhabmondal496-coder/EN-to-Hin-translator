import torch
import torch.nn as nn

try:
    from .attention import MultiHeadAttentionBlock
    from .encoder import ResidualConnection
    from .feedforwardNetwork import FeedForwardBlock
    from .layerNorm import LayerNormalization
    from .masked_multihead_attention import MaskedMultiHeadAttentionBlock, causal_mask
except ImportError:
    from attention import MultiHeadAttentionBlock
    from encoder import ResidualConnection
    from feedforwardNetwork import FeedForwardBlock
    from layerNorm import LayerNormalization
    from masked_multihead_attention import MaskedMultiHeadAttentionBlock, causal_mask


class DecoderBlock(nn.Module):
    """Single Transformer decoder layer with masked self-attention, cross-attention, and feed-forward sublayers."""

    def __init__(
        self,
        features: int,
        self_attention_block: MaskedMultiHeadAttentionBlock,
        cross_attention_block: MultiHeadAttentionBlock,
        feed_forward_block: FeedForwardBlock,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.self_attention_block = self_attention_block
        self.cross_attention_block = cross_attention_block
        self.feed_forward_block = feed_forward_block
        self.residual_connections = nn.ModuleList(
            [ResidualConnection(features, dropout) for _ in range(3)]
        )

    def forward(
        self,
        x: torch.Tensor,
        encoder_output: torch.Tensor,
        src_mask: torch.Tensor | None = None,
        tgt_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # 1. Masked Multi-Head Self-Attention (decoder attends only to past/current target tokens)
        x = self.residual_connections[0](
            x, lambda norm_x: self.self_attention_block(norm_x, norm_x, norm_x, tgt_mask)
        )
        # 2. Cross-Attention (queries from decoder, keys/values from encoder output)
        x = self.residual_connections[1](
            x,
            lambda norm_x: self.cross_attention_block(
                norm_x, encoder_output, encoder_output, src_mask
            ),
        )
        # 3. Position-wise Feed-Forward Network
        x = self.residual_connections[2](x, self.feed_forward_block)
        return x


class Decoder(nn.Module):
    """Stack of N Transformer decoder blocks followed by final LayerNormalization."""

    def __init__(self, features: int, layers: nn.ModuleList) -> None:
        super().__init__()
        self.layers = layers
        self.norm = LayerNormalization(features)

    def forward(
        self,
        x: torch.Tensor,
        encoder_output: torch.Tensor,
        src_mask: torch.Tensor | None = None,
        tgt_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, encoder_output, src_mask, tgt_mask)
        return self.norm(x)


class ProjectionLayer(nn.Module):
    """Projects decoder hidden states from d_model to target vocabulary probabilities (or raw logits)."""

    def __init__(self, d_model: int, vocab_size: int) -> None:
        super().__init__()
        self.proj = nn.Linear(d_model, vocab_size)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x: torch.Tensor, apply_softmax: bool = True) -> torch.Tensor:
        logits = self.proj(x)
        return self.softmax(logits) if apply_softmax else logits


def build_decoder(
    d_model: int = 512,
    n_heads: int = 8,
    n_layers: int = 6,
    d_ff: int = 2048,
    dropout: float = 0.1,
) -> Decoder:
    """Builds an N-layer Transformer decoder with distinct attention and FFN blocks per layer."""
    layers = nn.ModuleList(
        [
            DecoderBlock(
                features=d_model,
                self_attention_block=MaskedMultiHeadAttentionBlock(d_model, n_heads, dropout),
                cross_attention_block=MultiHeadAttentionBlock(d_model, n_heads, dropout),
                feed_forward_block=FeedForwardBlock(d_model, d_ff, dropout),
                dropout=dropout,
            )
            for _ in range(n_layers)
        ]
    )
    return Decoder(features=d_model, layers=layers)


if __name__ == "__main__":
    from Positional_encoding import PositionalEncoding
    from ouput_embeddings import OutputEmbeddings

    B, S_src, S_tgt = 2, 12, 10
    d_model, seq_len, vocab_size = 512, 128, 16000

    # 1. Target embeddings + Positional Encoding
    tgt_tokens = torch.randint(0, vocab_size, (B, S_tgt))
    tgt_embed = OutputEmbeddings(d_model=d_model, vocab_size=vocab_size)
    tgt_pos = PositionalEncoding(d_model=d_model, seq_len=seq_len, dropout=0.0)
    dec_input = tgt_pos(tgt_embed(tgt_tokens))

    # 2. Optional target padding mask (causal mask is applied inside MaskedMultiHeadAttentionBlock)
    tgt_pad_mask = torch.ones(B, 1, 1, S_tgt, dtype=torch.bool)
    src_mask = torch.ones(B, 1, 1, S_src, dtype=torch.bool)
    encoder_output = torch.randn(B, S_src, d_model)

    # 3. 6-layer Decoder + Projection
    decoder = build_decoder(d_model=d_model, n_heads=8, n_layers=6, d_ff=2048, dropout=0.0)
    decoder.eval()
    proj = ProjectionLayer(d_model=d_model, vocab_size=vocab_size)

    dec_output = decoder(dec_input, encoder_output, src_mask=src_mask, tgt_mask=tgt_pad_mask)
    probs = proj(dec_output)

    # 4. Causality check: changing the last target token must not affect earlier token outputs
    tgt_tokens_modified = tgt_tokens.clone()
    tgt_tokens_modified[:, -1] = (tgt_tokens_modified[:, -1] + 1) % vocab_size
    dec_input_modified = tgt_pos(tgt_embed(tgt_tokens_modified))
    dec_output_modified = decoder(
        dec_input_modified, encoder_output, src_mask=src_mask, tgt_mask=tgt_pad_mask
    )
    causality_diff = (dec_output[:, :-1, :] - dec_output_modified[:, :-1, :]).abs().max().item()

    print("Decoder layers       :", len(decoder.layers))
    print("Target input shape   :", dec_input.shape)
    print("Causal mask shape    :", causal_mask(S_tgt).shape)
    print("Decoder output shape :", dec_output.shape)
    print("Output probs shape   :", probs.shape)
    print("Prob sum max err     :", (probs.sum(dim=-1) - 1.0).abs().max().item())
    print("Causality max diff   :", causality_diff)
    print("Contains NaN         :", torch.isnan(probs).any().item())
