from pathlib import Path
from typing import Any

import torch
from datasets import load_dataset
from tokenizers import Tokenizer
from torch.utils.data import DataLoader, Dataset, random_split

try:
    from .masked_multihead_attention import causal_mask
    from .tokenizer import get_or_build_tokenizer
except ImportError:
    from masked_multihead_attention import causal_mask
    from tokenizer import get_or_build_tokenizer


class BilingualDataset(Dataset):
    """PyTorch Dataset returning padded source inputs and right-shifted target inputs/labels."""

    def __init__(
        self,
        ds: Any,
        tokenizer_src: Tokenizer,
        tokenizer_tgt: Tokenizer,
        src_lang: str,
        tgt_lang: str,
        seq_len: int,
    ) -> None:
        super().__init__()
        self.ds = ds
        self.tokenizer_src = tokenizer_src
        self.tokenizer_tgt = tokenizer_tgt
        self.src_lang = src_lang
        self.tgt_lang = tgt_lang
        self.seq_len = seq_len

        self.src_sos_id = tokenizer_src.token_to_id("[SOS]")
        self.src_eos_id = tokenizer_src.token_to_id("[EOS]")
        self.src_pad_id = tokenizer_src.token_to_id("[PAD]")

        self.tgt_sos_id = tokenizer_tgt.token_to_id("[SOS]")
        self.tgt_eos_id = tokenizer_tgt.token_to_id("[EOS]")
        self.tgt_pad_id = tokenizer_tgt.token_to_id("[PAD]")

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        pair = self.ds[idx]["translation"]
        src_text = pair[self.src_lang].strip()
        tgt_text = pair[self.tgt_lang].strip()

        # Truncate safely if a sequence exceeds available room for special tokens
        enc_ids = self.tokenizer_src.encode(src_text).ids[: self.seq_len - 2]
        dec_ids = self.tokenizer_tgt.encode(tgt_text).ids[: self.seq_len - 1]

        enc_pad_len = self.seq_len - len(enc_ids) - 2
        dec_pad_len = self.seq_len - len(dec_ids) - 1

        encoder_input = torch.tensor(
            [self.src_sos_id] + enc_ids + [self.src_eos_id] + [self.src_pad_id] * enc_pad_len,
            dtype=torch.long,
        )
        # Shifted right: starts with [SOS] and ends before [EOS]
        decoder_input = torch.tensor(
            [self.tgt_sos_id] + dec_ids + [self.tgt_pad_id] * dec_pad_len,
            dtype=torch.long,
        )
        # Target labels: starts at first token and ends with [EOS]
        label = torch.tensor(
            dec_ids + [self.tgt_eos_id] + [self.tgt_pad_id] * dec_pad_len,
            dtype=torch.long,
        )

        encoder_mask = (encoder_input != self.src_pad_id).unsqueeze(0).unsqueeze(0)
        decoder_mask = (decoder_input != self.tgt_pad_id).unsqueeze(0).unsqueeze(0) & causal_mask(
            self.seq_len
        ).squeeze(0)

        return {
            "encoder_input": encoder_input,
            "decoder_input": decoder_input,
            "label": label,
            "encoder_mask": encoder_mask,
            "decoder_mask": decoder_mask,
            "src_text": src_text,
            "tgt_text": tgt_text,
        }


def get_dataloaders(
    src_lang: str = "en",
    tgt_lang: str = "hi",
    seq_len: int = 128,
    batch_size: int = 32,
    num_samples: int = 50000,
    val_split: float = 0.1,
    data_dir: str | Path = "data",
    seed: int = 42,
) -> tuple[DataLoader, DataLoader, Tokenizer, Tokenizer]:
    """Loads cfilt/iitb-english-hindi, builds/loads tokenizers, and returns train & val DataLoaders."""
    data_path = Path(data_dir)
    raw_ds = load_dataset("cfilt/iitb-english-hindi", split=f"train[:{num_samples}]")

    filtered_ds = raw_ds.filter(
        lambda x: 0 < len(x["translation"][src_lang].split()) <= 50
        and 0 < len(x["translation"][tgt_lang].split()) <= 50
    )

    tok_src = get_or_build_tokenizer(
        filtered_ds, src_lang, str(data_path / f"tokenizer_{src_lang}.json")
    )
    tok_tgt = get_or_build_tokenizer(
        filtered_ds, tgt_lang, str(data_path / f"tokenizer_{tgt_lang}.json")
    )

    # Filter out examples whose BPE token count exceeds seq_len budget
    filtered_ds = filtered_ds.filter(
        lambda x: len(tok_src.encode(x["translation"][src_lang].strip()).ids) <= seq_len - 2
        and len(tok_tgt.encode(x["translation"][tgt_lang].strip()).ids) <= seq_len - 1
    )

    val_size = max(1, int(len(filtered_ds) * val_split))
    train_size = len(filtered_ds) - val_size
    train_raw, val_raw = random_split(
        filtered_ds, [train_size, val_size], generator=torch.Generator().manual_seed(seed)
    )

    train_ds = BilingualDataset(train_raw, tok_src, tok_tgt, src_lang, tgt_lang, seq_len)
    val_ds = BilingualDataset(val_raw, tok_src, tok_tgt, src_lang, tgt_lang, seq_len)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False)

    return train_loader, val_loader, tok_src, tok_tgt


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    tok_en = Tokenizer.from_file(str(project_root / "data" / "tokenizer_en.json"))
    tok_hi = Tokenizer.from_file(str(project_root / "data" / "tokenizer_hi.json"))

    dummy_pairs = [
        {"translation": {"en": "Hello, how are you?", "hi": "नमस्ते, आप कैसे हैं?"}},
        {"translation": {"en": "Good morning.", "hi": "सुप्रभात।"}},
    ]
    ds = BilingualDataset(dummy_pairs, tok_en, tok_hi, "en", "hi", seq_len=16)
    sample = ds[0]

    print("Dataset length       :", len(ds))
    print("encoder_input shape  :", sample["encoder_input"].shape)
    print("decoder_input shape  :", sample["decoder_input"].shape)
    print("label shape          :", sample["label"].shape)
    print("encoder_mask shape   :", sample["encoder_mask"].shape)
    print("decoder_mask shape   :", sample["decoder_mask"].shape)
    print("decoder starts [SOS] :", sample["decoder_input"][0].item() == ds.tgt_sos_id)
    print("label ends with [EOS]:", ds.tgt_eos_id in sample["label"].tolist())
