import math
from pathlib import Path

import torch
import torch.nn as nn

try:
    from .Positional_encoding import PositionalEncoding
except ImportError:
    from Positional_encoding import PositionalEncoding


class OutputEmbeddings(nn.Module):
    """Token embedding layer for target (Hindi) sequences scaled by sqrt(d_model)."""

    def __init__(self, d_model: int, vocab_size: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.vocab_size = vocab_size
        self.embedding = nn.Embedding(vocab_size, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.embedding(x) * math.sqrt(self.d_model)


if __name__ == "__main__":
    from tokenizers import Tokenizer

    project_root = Path(__file__).resolve().parent.parent
    tokenizer_path = project_root / "data" / "tokenizer_hi.json"
    tok_hi = Tokenizer.from_file(str(tokenizer_path))
    vocab_size = tok_hi.get_vocab_size()
    d_model = 512

    sentence = "नमस्ते, आप कैसे हैं?"
    token_ids = tok_hi.encode(sentence).ids
    target_tensor = torch.tensor(token_ids, dtype=torch.long).unsqueeze(0)

    embed_layer = OutputEmbeddings(d_model=d_model, vocab_size=vocab_size)
    pos_layer = PositionalEncoding(d_model=d_model, seq_len=128, dropout=0.1)

    word_embeddings = embed_layer(target_tensor)
    final_decoder_input = pos_layer(word_embeddings)

    print("Target Token IDs shape :", target_tensor.shape)
    print("Word Embeddings shape  :", word_embeddings.shape)
    print("Final Decoder Input    :", final_decoder_input.shape)
