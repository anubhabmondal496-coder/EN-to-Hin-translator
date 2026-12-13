from pathlib import Path

import torch
import torch.nn as nn

try:
    from .Positional_encoding import PositionalEncoding
    from .decoder import Decoder, ProjectionLayer, build_decoder
    from .encoder import Encoder, build_encoder
    from .input_embeddings import InputEmbeddings
    from .masked_multihead_attention import causal_mask
    from .ouput_embeddings import OutputEmbeddings
except ImportError:
    from Positional_encoding import PositionalEncoding
    from decoder import Decoder, ProjectionLayer, build_decoder
    from encoder import Encoder, build_encoder
    from input_embeddings import InputEmbeddings
    from masked_multihead_attention import causal_mask
    from ouput_embeddings import OutputEmbeddings


def make_src_mask(src: torch.Tensor, pad_token_id: int) -> torch.Tensor:
    """Creates encoder padding mask of shape (B, 1, 1, S_src) where non-pad tokens are True."""
    return (src != pad_token_id).unsqueeze(1).unsqueeze(2)


def make_tgt_mask(tgt: torch.Tensor, pad_token_id: int) -> torch.Tensor:
    """Creates decoder mask of shape (B, 1, S_tgt, S_tgt) combining padding and causal masks."""
    pad_mask = (tgt != pad_token_id).unsqueeze(1).unsqueeze(2)
    return pad_mask & causal_mask(tgt.shape[1], device=tgt.device)


class Transformer(nn.Module):
    """Full Encoder-Decoder Transformer wiring embeddings, positional encodings, encoder, decoder, and linear+softmax projection."""

    def __init__(
        self,
        encoder: Encoder,
        decoder: Decoder,
        src_embed: InputEmbeddings,
        tgt_embed: OutputEmbeddings,
        src_pos: PositionalEncoding,
        tgt_pos: PositionalEncoding,
        projection_layer: ProjectionLayer,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.src_embed = src_embed
        self.tgt_embed = tgt_embed
        self.src_pos = src_pos
        self.tgt_pos = tgt_pos
        self.projection_layer = projection_layer

    def encode(self, src: torch.Tensor, src_mask: torch.Tensor | None = None) -> torch.Tensor:
        src = self.src_pos(self.src_embed(src))
        return self.encoder(src, src_mask)

    def decode(
        self,
        encoder_output: torch.Tensor,
        src_mask: torch.Tensor | None,
        tgt: torch.Tensor,
        tgt_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        tgt = self.tgt_pos(self.tgt_embed(tgt))
        return self.decoder(tgt, encoder_output, src_mask, tgt_mask)

    def project(self, x: torch.Tensor, apply_softmax: bool = True) -> torch.Tensor:
        return self.projection_layer(x, apply_softmax=apply_softmax)

    def forward(
        self,
        src: torch.Tensor,
        tgt: torch.Tensor,
        src_mask: torch.Tensor | None = None,
        tgt_mask: torch.Tensor | None = None,
        return_logits: bool = False,
    ) -> torch.Tensor:
        encoder_output = self.encode(src, src_mask)
        decoder_output = self.decode(encoder_output, src_mask, tgt, tgt_mask)
        return self.project(decoder_output, apply_softmax=not return_logits)


def build_transformer(
    src_vocab_size: int,
    tgt_vocab_size: int,
    src_seq_len: int = 128,
    tgt_seq_len: int = 128,
    d_model: int = 512,
    n_layers: int = 6,
    n_heads: int = 8,
    dropout: float = 0.1,
    d_ff: int = 2048,
) -> Transformer:
    """Instantiates and Xavier-initializes the full English-to-Hindi Transformer."""
    src_embed = InputEmbeddings(d_model=d_model, vocab_size=src_vocab_size)
    tgt_embed = OutputEmbeddings(d_model=d_model, vocab_size=tgt_vocab_size)

    src_pos = PositionalEncoding(d_model=d_model, seq_len=src_seq_len, dropout=dropout)
    tgt_pos = PositionalEncoding(d_model=d_model, seq_len=tgt_seq_len, dropout=dropout)

    encoder = build_encoder(
        d_model=d_model, n_heads=n_heads, n_layers=n_layers, d_ff=d_ff, dropout=dropout
    )
    decoder = build_decoder(
        d_model=d_model, n_heads=n_heads, n_layers=n_layers, d_ff=d_ff, dropout=dropout
    )
    projection_layer = ProjectionLayer(d_model=d_model, vocab_size=tgt_vocab_size)

    transformer = Transformer(
        encoder=encoder,
        decoder=decoder,
        src_embed=src_embed,
        tgt_embed=tgt_embed,
        src_pos=src_pos,
        tgt_pos=tgt_pos,
        projection_layer=projection_layer,
    )

    for p in transformer.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)

    return transformer


if __name__ == "__main__":
    from tokenizers import Tokenizer

    project_root = Path(__file__).resolve().parent.parent
    tok_en = Tokenizer.from_file(str(project_root / "data" / "tokenizer_en.json"))
    tok_hi = Tokenizer.from_file(str(project_root / "data" / "tokenizer_hi.json"))

    en_pad_id = tok_en.token_to_id("[PAD]")
    hi_pad_id = tok_hi.token_to_id("[PAD]")

    model = build_transformer(
        src_vocab_size=tok_en.get_vocab_size(),
        tgt_vocab_size=tok_hi.get_vocab_size(),
    )

    B, S_src, S_tgt = 2, 12, 10
    src = torch.randint(4, tok_en.get_vocab_size(), (B, S_src))
    tgt_in = torch.randint(4, tok_hi.get_vocab_size(), (B, S_tgt))
    labels = torch.randint(4, tok_hi.get_vocab_size(), (B, S_tgt))
    src[:, -2:] = en_pad_id
    tgt_in[:, -1:] = hi_pad_id
    labels[:, -1:] = hi_pad_id

    src_mask = make_src_mask(src, en_pad_id)
    tgt_mask = make_tgt_mask(tgt_in, hi_pad_id)

    # 1. Inference-style output probabilities (Linear -> Softmax)
    probs = model(src, tgt_in, src_mask=src_mask, tgt_mask=tgt_mask)

    # 2. Training-style loss & backward pass (logits -> CrossEntropyLoss)
    logits = model(src, tgt_in, src_mask=src_mask, tgt_mask=tgt_mask, return_logits=True)
    loss_fn = nn.CrossEntropyLoss(ignore_index=hi_pad_id)
    loss = loss_fn(logits.view(-1, tok_hi.get_vocab_size()), labels.view(-1))
    loss.backward()

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters    : {total_params:,}")
    print("Probs shape         :", probs.shape)
    print("Prob sum max err    :", (probs.sum(dim=-1) - 1.0).abs().max().item())
    print("Training loss       :", round(loss.item(), 4))
    print("Grad check (proj.w) :", model.projection_layer.proj.weight.grad is not None)
