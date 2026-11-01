"""Train the English -> Malayalam Transformer.

    python train.py                       # defaults: small model, 20 epochs
    python train.py --epochs 10 --d-model 512 --n-heads 8 --n-layers 6 --d-ff 2048
    python train.py --resume              # continue from checkpoints/last.pt

Saves checkpoints/best.pt (best dev chrF), checkpoints/last.pt, the weights
from the last few evals (step*.pt), their average (averaged.pt, written when
training finishes) and a log.
"""
import argparse
import math
import shutil
import time
from pathlib import Path

import sacrebleu
import torch
import torch.nn.functional as F

from average import average_checkpoints
from data import PairDataset, Tokenizer, collate, make_batches, normalize, read_lines
from model import PAD_ID, Transformer
from translate import get_device, translate_sentences

DATA = Path("data/processed")
RAW = Path("data/raw")


def lr_at(step, peak_lr, warmup):
    # Warm up linearly, then decay with 1/sqrt(step), as in "Attention Is All You Need"
    step = max(step, 1)
    return peak_lr * min(step / warmup, math.sqrt(warmup / step))


def tokenizer_conflict(new, existing):
    # A checkpoint folder already holding a different tokenizer has another
    # run's checkpoints, which would stop working if it were replaced
    return existing.exists() and existing.read_bytes() != new.read_bytes()


def compute_loss(model, src, tgt, label_smoothing):
    # The decoder sees <SOS> w1 w2 ... and must predict w1 w2 ... <EOS>
    logits = model(src, tgt[:, :-1])
    labels = tgt[:, 1:]
    loss = F.cross_entropy(
        logits.float().reshape(-1, logits.size(-1)), labels.reshape(-1),
        ignore_index=PAD_ID, label_smoothing=label_smoothing,
    )
    return loss, (labels != PAD_ID).sum().item()


@torch.no_grad()
def dev_loss(model, dataset, device, max_tokens):
    model.eval()
    total, n = 0.0, 0
    for batch in make_batches(dataset, max_tokens, shuffle=False):
        src, tgt = (x.to(device) for x in collate(dataset, batch))
        loss, tokens = compute_loss(model, src, tgt, label_smoothing=0.0)
        total += loss.item() * tokens
        n += tokens
    return total / n


def score(hyps, refs):
    refs = [normalize(r) for r in refs]
    return sacrebleu.corpus_bleu(hyps, [refs]).score, sacrebleu.corpus_chrf(hyps, [refs]).score


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="checkpoints")
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--n-layers", type=int, default=4)
    parser.add_argument("--d-ff", type=int, default=1024)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--max-steps", type=int, default=None, help="stop after this many updates")
    parser.add_argument("--max-tokens", type=int, default=8000, help="tokens per batch, padding included")
    parser.add_argument("--lr", type=float, default=7e-4, help="peak learning rate")
    parser.add_argument("--warmup", type=int, default=4000)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--eval-every", type=int, default=1000, help="updates between dev evaluations")
    parser.add_argument("--dev-decode", type=int, default=400, help="dev sentences to translate for chrF at each eval")
    parser.add_argument("--keep-snapshots", type=int, default=5,
                        help="keep the weights from the last N evals for average.py (0 = off)")
    parser.add_argument("--amp", action="store_true", help="bf16 mixed precision (CUDA only; no gain on Apple MPS)")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = get_device()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if not args.resume and (out / "last.pt").exists():
        parser.error(f"{out}/ already holds a training run. Add --resume to continue it, or train into another --out.")
    # Keep the tokenizer next to the checkpoints so a checkpoint folder is self-contained
    if tokenizer_conflict(DATA / "spm.model", out / "spm.model"):
        parser.error(f"{out}/ holds checkpoints made with a different tokenizer than {DATA / 'spm.model'}. "
                     "Train into another --out, or prepare the data that run used to resume it.")
    shutil.copy(DATA / "spm.model", out / "spm.model")
    log_file = open(out / "train.log", "a", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        log_file.write(msg + "\n")
        log_file.flush()

    train_set = PairDataset(DATA / "train.pt")
    dev_set = PairDataset(DATA / "dev.pt")
    dev_en, dev_ml = read_lines(RAW / "flores_dev.en"), read_lines(RAW / "flores_dev.ml")
    tok = Tokenizer(out / "spm.model")

    model = Transformer(
        vocab_size=len(tok), d_model=args.d_model, n_heads=args.n_heads,
        n_layers=args.n_layers, d_ff=args.d_ff, dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.98), eps=1e-9, weight_decay=0.0)

    # position = (epoch, number of batches of that epoch already trained on)
    step, position, best_chrf = 0, (0, 0), -1.0
    if args.resume:
        ckpt = torch.load(out / "last.pt", map_location="cpu")
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        step, position, best_chrf = ckpt["step"], tuple(ckpt["position"]), ckpt["best_chrf"]
        log(f"resumed from step {step}, epoch {position[0] + 1}, batch {position[1]}")

    use_amp = args.amp and device.type == "cuda"
    n_params = sum(p.numel() for p in model.parameters())
    log(f"device={device} params={n_params / 1e6:.1f}M train_pairs={len(train_set)} args={vars(args)}")

    def save(path):
        torch.save({
            "config": model.config, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "step": step, "position": position, "best_chrf": best_chrf, "args": vars(args),
        }, path)

    def save_snapshot():
        # Weights only, no optimizer state. Zero-padded so names sort by step.
        torch.save({"config": model.config, "model": model.state_dict(), "step": step}, out / f"step{step:07d}.pt")
        for old in sorted(out.glob("step*.pt"))[: -args.keep_snapshots]:
            old.unlink()

    def evaluate():
        nonlocal best_chrf, last_eval
        last_eval = step
        loss = dev_loss(model, dev_set, device, args.max_tokens)
        # chrF on a subset keeps evals quick; the loss above uses the whole dev set
        hyps = translate_sentences(model, tok, dev_en[: args.dev_decode], device, beam=1)
        bleu, chrf = score(hyps, dev_ml[: args.dev_decode])
        improved = chrf > best_chrf
        if improved:
            best_chrf = chrf
        save(out / "last.pt")
        if improved:
            shutil.copy(out / "last.pt", out / "best.pt")
        if args.keep_snapshots:
            save_snapshot()
        log(f"  dev step={step} loss={loss:.3f} ppl={math.exp(loss):.1f} bleu={bleu:.2f} chrf={chrf:.2f}"
            f"{' (best)' if improved else ''}")
        log(f"  sample: {dev_en[0][:80]}... -> {hyps[0][:120]}")
        if device.type == "mps":
            torch.mps.empty_cache()
        model.train()

    model.train()
    t0, tokens_seen, loss_sum, loss_tokens, last_eval = time.time(), 0, 0.0, 0, -1
    start_epoch, skip = position
    for epoch in range(start_epoch, args.epochs):
        # Same seed per epoch gives the same batch order, so a resume can skip
        # the batches it already trained on
        batches = make_batches(train_set, args.max_tokens, shuffle=True, seed=args.seed + epoch)
        if epoch != start_epoch:
            skip = 0
        for done, batch in enumerate(batches[skip:], start=skip + 1):
            src, tgt = (x.to(device) for x in collate(train_set, batch))
            for group in optimizer.param_groups:
                group["lr"] = lr_at(step + 1, args.lr, args.warmup)

            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                loss, n_tokens = compute_loss(model, src, tgt, args.label_smoothing)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            step += 1
            position = (epoch, done)

            tokens_seen += n_tokens
            loss_sum += loss.item() * n_tokens
            loss_tokens += n_tokens
            if device.type == "mps" and step % 50 == 0:
                # The MPS allocator keeps freed memory cached. With a different
                # batch shape every step it held 15+ GB while the model needed
                # under 1 GB, and the Mac started swapping. Clearing it keeps
                # usage around 5 GB for ~10% slower steps.
                torch.mps.empty_cache()
            if step % 100 == 0:
                elapsed = time.time() - t0
                log(f"epoch={epoch + 1} step={step} loss={loss_sum / loss_tokens:.3f} "
                    f"lr={optimizer.param_groups[0]['lr']:.2e} tok/s={tokens_seen / elapsed:,.0f}")
                loss_sum, loss_tokens = 0.0, 0
            if step % args.eval_every == 0:
                evaluate()
            if args.max_steps and step >= args.max_steps:
                break
        else:
            position = (epoch + 1, 0)
            log(f"finished epoch {epoch + 1}")
            continue
        break

    if last_eval != step:
        evaluate()
    if args.keep_snapshots > 1:
        snapshots = sorted(out.glob("step*.pt"))
        torch.save(average_checkpoints(snapshots), out / "averaged.pt")
        log(f"averaged {len(snapshots)} snapshots into {out / 'averaged.pt'}")
    log(f"done: {step} steps in {(time.time() - t0) / 60:.1f} min, best dev chrF {best_chrf:.2f}")


if __name__ == "__main__":
    main()
