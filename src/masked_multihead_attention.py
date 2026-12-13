import torch
import torch.nn as nn

try:
    from .attention import MultiHeadAttentionBlock
except ImportError:
    from attention import MultiHeadAttentionBlock


def causal_mask(size: int, device: torch.device | None = None) -> torch.Tensor:
    """Returns a lower-triangular boolean mask of shape (1, 1, size, size) preventing attention to future tokens."""
    return torch.tril(torch.ones((1, 1, size, size), dtype=torch.bool, device=device))


class MaskedMultiHeadAttentionBlock(nn.Module):
    """8-head (by default) causal self-attention block for Transformer decoder inputs."""

    def __init__(self, d_model: int = 512, h: int = 8, dropout: float = 0.1) -> None:
        super().__init__()
        self.mha = MultiHeadAttentionBlock(d_model=d_model, h=h, dropout=dropout)

    @property
    def attention_scores(self) -> torch.Tensor:
        return self.mha.attention_scores

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        tgt_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        seq_len = q.shape[1]
        look_ahead_mask = causal_mask(seq_len, device=q.device)
        combined_mask = (
            tgt_mask.bool() & look_ahead_mask if tgt_mask is not None else look_ahead_mask
        )
        return self.mha(q, k, v, combined_mask)


if __name__ == "__main__":
    from Positional_encoding import PositionalEncoding
    from ouput_embeddings import OutputEmbeddings

    B, S, d_model, h, vocab_size = 2, 10, 512, 8, 16000
    tgt_tokens = torch.randint(0, vocab_size, (B, S))

    embed = OutputEmbeddings(d_model=d_model, vocab_size=vocab_size)
    pos = PositionalEncoding(d_model=d_model, seq_len=128, dropout=0.0)
    masked_mha = MaskedMultiHeadAttentionBlock(d_model=d_model, h=h, dropout=0.0)
    masked_mha.eval()

    dec_input = pos(embed(tgt_tokens))
    output = masked_mha(dec_input, dec_input, dec_input)

    # Verify strictly upper-triangular attention weights are 0
    upper_tri = torch.triu(torch.ones(S, S, dtype=torch.bool), diagonal=1)
    future_attn_max = masked_mha.attention_scores[:, :, upper_tri].abs().max().item()

    print("Decoder input shape   :", dec_input.shape)
    print("Output shape          :", output.shape)
    print("Attention scores shape:", masked_mha.attention_scores.shape)
    print("Future attn max weight:", future_attn_max)
