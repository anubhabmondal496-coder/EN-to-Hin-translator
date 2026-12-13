import argparse
from pathlib import Path

import torch
import torch.nn as nn
from tqdm import tqdm

import config
from src.dataset import get_dataloaders
from src.masked_multihead_attention import causal_mask
from src.transformer import build_transformer

try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:
    SummaryWriter = None

try:
    import sacrebleu
except ImportError:
    sacrebleu = None

try:
    import torch_directml
except ImportError:
    torch_directml = None


def get_device(preferred: str = "auto") -> torch.device:
    """Selects CUDA, DirectML (AMD/Intel Windows GPU), or CPU."""
    if preferred == "cpu":
        return torch.device("cpu")
    if preferred in ("auto", "cuda") and torch.cuda.is_available():
        return torch.device("cuda")
    if preferred in ("auto", "dml") and torch_directml is not None and torch_directml.is_available():
        return torch_directml.device()
    if preferred in ("cuda", "dml"):
        raise RuntimeError(f"Requested device '{preferred}' is not available.")
    return torch.device("cpu")


def _to_cpu(obj):
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu()
    if isinstance(obj, dict):
        return {k: _to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_cpu(v) for v in obj]
    return obj


def greedy_decode(
    model: nn.Module,
    encoder_input: torch.Tensor,
    encoder_mask: torch.Tensor,
    tok_tgt,
    max_len: int,
    device: torch.device,
) -> torch.Tensor:
    """Autoregressively decodes a single source sequence using greedy argmax over Softmax probabilities."""
    sos_id = tok_tgt.token_to_id("[SOS]")
    eos_id = tok_tgt.token_to_id("[EOS]")

    encoder_output = model.encode(encoder_input, encoder_mask)
    decoder_input = torch.tensor([[sos_id]], dtype=torch.long, device=device)

    for _ in range(max_len - 1):
        decoder_mask = causal_mask(decoder_input.size(1), device=device)
        dec_out = model.decode(encoder_output, encoder_mask, decoder_input, decoder_mask)
        probs = model.project(dec_out[:, -1], apply_softmax=True)
        next_token = torch.argmax(probs, dim=-1, keepdim=True)
        decoder_input = torch.cat([decoder_input, next_token], dim=1)
        if next_token.item() == eos_id:
            break

    return decoder_input.squeeze(0)


def run_validation(
    model: nn.Module,
    val_loader,
    tok_tgt,
    max_len: int,
    device: torch.device,
    num_examples: int = 2,
    max_val_batches: int = 50,
    writer=None,
    global_step: int = 0,
) -> None:
    """Runs greedy decoding on a subset of the validation set and optionally computes BLEU."""
    model.eval()
    sources: list[str] = []
    expected: list[str] = []
    predicted: list[str] = []

    with torch.no_grad():
        for idx, batch in enumerate(val_loader):
            if idx >= max_val_batches:
                break
            encoder_input = batch["encoder_input"].to(device)
            encoder_mask = batch["encoder_mask"].to(device)

            out_ids = greedy_decode(model, encoder_input, encoder_mask, tok_tgt, max_len, device)
            pred_text = tok_tgt.decode(out_ids.detach().cpu().tolist())

            sources.append(batch["src_text"][0])
            expected.append(batch["tgt_text"][0])
            predicted.append(pred_text)

            if idx < num_examples:
                print("-" * 60)
                print(f"SOURCE   : {sources[-1]}")
                print(f"TARGET   : {expected[-1]}")
                print(f"PREDICTED: {predicted[-1]}")

    if sacrebleu is not None and predicted:
        bleu = sacrebleu.corpus_bleu(predicted, [expected]).score
        print(f"Validation BLEU ({len(predicted)} samples): {bleu:.2f}")
        if writer is not None:
            writer.add_scalar("val/bleu", bleu, global_step)


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    global_step: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "global_step": global_step,
            "model_state_dict": _to_cpu(model.state_dict()),
            "optimizer_state_dict": _to_cpu(optimizer.state_dict()),
        },
        path,
    )


def train(args: argparse.Namespace) -> None:
    device = get_device(args.device)
    if device.type == "privateuseone" and torch_directml is not None:
        print(f"Using DirectML GPU: {torch_directml.device_name(0)} ({device})")
    else:
        print(f"Using device: {device}")

    train_loader, val_loader, tok_src, tok_tgt = get_dataloaders(
        src_lang=config.lang_in,
        tgt_lang=config.lang_out,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        num_samples=args.num_samples,
    )
    print(f"Train batches: {len(train_loader)} | Val samples: {len(val_loader)}")

    model = build_transformer(
        src_vocab_size=tok_src.get_vocab_size(),
        tgt_vocab_size=tok_tgt.get_vocab_size(),
        src_seq_len=args.seq_len,
        tgt_seq_len=args.seq_len,
        d_model=config.d_model,
        n_layers=config.n_layers,
        n_heads=config.n_heads,
    ).to(device)

    # foreach=False avoids DirectML _foreach_lerp_ CPU fallback warnings
    use_foreach = False if device.type == "privateuseone" else None
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, eps=1e-9, foreach=use_foreach)
    tgt_pad_id = tok_tgt.token_to_id("[PAD]")
    loss_fn = nn.CrossEntropyLoss(ignore_index=tgt_pad_id, label_smoothing=0.1).to(device)

    start_epoch = 0
    global_step = 0
    checkpoint_dir = Path(args.checkpoint_dir)

    if args.resume:
        ckpt_path = Path(args.resume)
        if ckpt_path.exists():
            state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            model.load_state_dict(state["model_state_dict"])
            optimizer.load_state_dict(state["optimizer_state_dict"])
            start_epoch = state["epoch"] + 1
            global_step = state["global_step"]
            print(f"Resumed from {ckpt_path} at epoch {start_epoch}")
        else:
            print(f"Warning: checkpoint {ckpt_path} not found; starting fresh.")

    writer = SummaryWriter(log_dir=args.log_dir) if SummaryWriter is not None else None

    for epoch in range(start_epoch, args.epochs):
        model.train()
        total_loss = 0.0
        steps_in_epoch = 0
        progress = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{args.epochs}")

        for step, batch in enumerate(progress):
            if args.max_batches is not None and step >= args.max_batches:
                break

            encoder_input = batch["encoder_input"].to(device)
            decoder_input = batch["decoder_input"].to(device)
            encoder_mask = batch["encoder_mask"].to(device)
            decoder_mask = batch["decoder_mask"].to(device)
            label = batch["label"].to(device)

            # Use raw logits here because CrossEntropyLoss applies LogSoftmax internally
            logits = model(
                encoder_input,
                decoder_input,
                src_mask=encoder_mask,
                tgt_mask=decoder_mask,
                return_logits=True,
            )

            loss = loss_fn(logits.view(-1, tok_tgt.get_vocab_size()), label.view(-1))

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += loss.item()
            steps_in_epoch += 1
            global_step += 1
            progress.set_postfix(loss=f"{loss.item():.4f}")

            if writer is not None:
                writer.add_scalar("train/loss", loss.item(), global_step)

        avg_loss = total_loss / max(1, steps_in_epoch)
        print(f"Epoch {epoch + 1} average loss: {avg_loss:.4f}")

        run_validation(
            model=model,
            val_loader=val_loader,
            tok_tgt=tok_tgt,
            max_len=args.seq_len,
            device=device,
            num_examples=2,
            max_val_batches=args.max_val_batches,
            writer=writer,
            global_step=global_step,
        )

        save_checkpoint(
            checkpoint_dir / f"transformer_epoch_{epoch + 1:02d}.pt",
            model,
            optimizer,
            epoch,
            global_step,
        )
        save_checkpoint(checkpoint_dir / "latest.pt", model, optimizer, epoch, global_step)

    if writer is not None:
        writer.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train English-to-Hindi Transformer.")
    parser.add_argument("--epochs", type=int, default=config.epochs)
    parser.add_argument("--batch-size", type=int, default=config.batch_size)
    parser.add_argument("--lr", type=float, default=config.lr)
    parser.add_argument("--seq-len", type=int, default=config.seq_len)
    parser.add_argument("--num-samples", type=int, default=50000)
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    parser.add_argument("--log-dir", type=str, default="runs/eng_hin_transformer")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume.")
    parser.add_argument(
        "--max-batches",
        type=int,
        default=None,
        help="Optional cap on training batches per epoch (useful for smoke tests).",
    )
    parser.add_argument("--max-val-batches", type=int, default=25)
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "dml", "cuda", "cpu"],
        help="Training device (auto picks CUDA, then DirectML GPU, then CPU).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
