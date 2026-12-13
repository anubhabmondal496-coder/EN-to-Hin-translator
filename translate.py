import argparse
from pathlib import Path

import torch
from tokenizers import Tokenizer

import config
from src.transformer import build_transformer, make_src_mask
from train import get_device, greedy_decode


def translate_sentence(
    sentence: str,
    checkpoint_path: str | Path = "checkpoints/latest.pt",
    data_dir: str | Path = "data",
    device_name: str = "auto",
) -> str:
    device = get_device(device_name)
    data_path = Path(data_dir)
    tok_en = Tokenizer.from_file(str(data_path / f"tokenizer_{config.lang_in}.json"))
    tok_hi = Tokenizer.from_file(str(data_path / f"tokenizer_{config.lang_out}.json"))

    model = build_transformer(
        src_vocab_size=tok_en.get_vocab_size(),
        tgt_vocab_size=tok_hi.get_vocab_size(),
        src_seq_len=config.seq_len,
        tgt_seq_len=config.seq_len,
        d_model=config.d_model,
        n_layers=config.n_layers,
        n_heads=config.n_heads,
    ).to(device)

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    src_sos_id = tok_en.token_to_id("[SOS]")
    src_eos_id = tok_en.token_to_id("[EOS]")
    src_pad_id = tok_en.token_to_id("[PAD]")

    token_ids = tok_en.encode(sentence.strip()).ids[: config.seq_len - 2]
    pad_len = config.seq_len - len(token_ids) - 2
    encoder_input = torch.tensor(
        [[src_sos_id] + token_ids + [src_eos_id] + [src_pad_id] * pad_len],
        dtype=torch.long,
        device=device,
    )
    encoder_mask = make_src_mask(encoder_input, src_pad_id)

    with torch.no_grad():
        out_ids = greedy_decode(model, encoder_input, encoder_mask, tok_hi, config.seq_len, device)

    return tok_hi.decode(out_ids.detach().cpu().tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Translate an English sentence to Hindi.")
    parser.add_argument("sentence", type=str, help="English text to translate.")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/latest.pt")
    args = parser.parse_args()

    print(translate_sentence(args.sentence, checkpoint_path=args.checkpoint))
