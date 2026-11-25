import math
import torch
import torch.nn as nn
from Positional_encoding import PositionalEncoding
from pathlib import Path

class InputEmbeddings(nn.Module):
    def __init__(self, d_model: int, vocab_size: int):
        super().__init__()
        self.d_model = d_model
        self.vocab_size = vocab_size
        self.embedding = nn.Embedding(vocab_size, d_model)

    def forward(self, x):

        return self.embedding(x) * math.sqrt(self.d_model)

if __name__ == "__main__":
    from tokenizers import Tokenizer

    # 1. Load your saved English tokenizer
    project_root = Path(__file__).resolve().parent.parent
    tokenizer_path = project_root / "data" / "tokenizer_en.json"
    tok_en = Tokenizer.from_file(str(tokenizer_path))
    vocab_size = tok_en.get_vocab_size()
    d_model = 512

    # 2. Tokenize a sentence and convert IDs to a PyTorch LongTensor
    sentence = "Hello, how are you?"
    token_ids = tok_en.encode(sentence).ids
    
    # Add a batch dimension: [Seq_Len] -> [1, Seq_Len]
    input_tensor = torch.tensor(token_ids, dtype=torch.long).unsqueeze(0)

    # 3. Generate embeddings + add positional encoding
    embed_layer = InputEmbeddings(d_model=d_model, vocab_size=vocab_size)
    pos_layer = PositionalEncoding(d_model=d_model, seq_len=128, dropout=0.1)

    word_embeddings = embed_layer(input_tensor)
    final_input = pos_layer(word_embeddings)

    print("Token IDs shape       :", input_tensor.shape)     # [1, Seq_Len]
    print("Word Embeddings shape :", word_embeddings.shape)  # [1, Seq_Len, 512]
    print("Final Encoder Input   :", final_input.shape)      # [1, Seq_Len, 512]