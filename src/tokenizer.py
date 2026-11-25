from pathlib import Path
from datasets import load_dataset
from tokenizers import Tokenizer, decoders, pre_tokenizers
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer


def get_all_sentences(ds, lang: str):
    """Yields one sentence at a time to keep memory usage low."""
    for item in ds:
        text = item["translation"][lang].strip()
        if text:
            yield text


def get_or_build_tokenizer(
    ds,
    lang: str,
    tokenizer_path: str,
    vocab_size: int = 16000,
    min_frequency: int = 2,
) -> Tokenizer:
    """Loads an existing tokenizer from disk, or trains and saves a new BPE tokenizer."""
    path = Path(tokenizer_path)

    if path.exists():
        return Tokenizer.from_file(str(path))

    path.parent.mkdir(parents=True, exist_ok=True)

    # BPE with Metaspace preserves word boundaries cleanly when decoding Hindi
    tokenizer = Tokenizer(BPE(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Metaspace()
    tokenizer.decoder = decoders.Metaspace()

    trainer = BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=["[UNK]", "[PAD]", "[SOS]", "[EOS]"],
    )

    tokenizer.train_from_iterator(get_all_sentences(ds, lang), trainer=trainer)
    tokenizer.save(str(path))
    return tokenizer


if __name__ == "__main__":
    print("Loading 50k subset of cfilt/iitb-english-hindi...")
    raw_ds = load_dataset("cfilt/iitb-english-hindi", split="train[:50000]")

    # Filter out empty pairs and overly long sentences (> 50 words)
    filtered_ds = raw_ds.filter(
        lambda x: 0 < len(x["translation"]["en"].split()) <= 50
        and 0 < len(x["translation"]["hi"].split()) <= 50
    )
    print(f"Filtered dataset size: {len(filtered_ds)} pairs")

    # Build or load both tokenizers
    tok_en = get_or_build_tokenizer(filtered_ds, "en", "data/tokenizer_en.json")
    tok_hi = get_or_build_tokenizer(filtered_ds, "hi", "data/tokenizer_hi.json")

    # Quick sanity check
    sample = filtered_ds[0]["translation"]
    for lang, tok in [("en", tok_en), ("hi", tok_hi)]:
        encoded = tok.encode(sample[lang])
        decoded = tok.decode(encoded.ids)
        print(f"\n--- {lang.upper()} CHECK ---")
        print(f"Vocab size : {tok.get_vocab_size()}")
        print(f"Special IDs: UNK={tok.token_to_id('[UNK]')}, PAD={tok.token_to_id('[PAD]')}, SOS={tok.token_to_id('[SOS]')}, EOS={tok.token_to_id('[EOS]')}")
        print(f"Original   : {sample[lang]}")
        print(f"Token IDs  : {encoded.ids[:15]}...")
        print(f"Decoded    : {decoded}")