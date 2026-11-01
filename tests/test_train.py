import math

import torch

from model import Transformer
from train import compute_loss, lr_at, tokenizer_conflict


def test_lr_warms_up_then_decays():
    assert math.isclose(lr_at(500, 1e-3, 1000), 0.5e-3)
    assert math.isclose(lr_at(1000, 1e-3, 1000), 1e-3)
    assert math.isclose(lr_at(4000, 1e-3, 1000), 0.5e-3)


def test_loss_under_bf16_autocast():
    # --amp runs the forward pass in bfloat16 on CUDA. CPU autocast takes the
    # same code path, so dtype mismatches in the model show up here too.
    torch.manual_seed(0)
    model = Transformer(20, d_model=32, n_heads=4, n_layers=2, d_ff=64)
    src = torch.tensor([[1, 4, 5, 6, 2], [1, 7, 2, 0, 0]])
    tgt = torch.tensor([[1, 9, 12, 2], [1, 11, 2, 0]])
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss, n_tokens = compute_loss(model, src, tgt, label_smoothing=0.1)
    loss.backward()
    assert n_tokens == 5
    assert loss.dtype == torch.float32 and torch.isfinite(loss)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_tokenizer_conflict(tmp_path):
    new = tmp_path / "spm.model"
    new.write_bytes(b"tokenizer A")
    existing = tmp_path / "run" / "spm.model"
    assert not tokenizer_conflict(new, existing)  # new folder
    existing.parent.mkdir()
    existing.write_bytes(b"tokenizer A")
    assert not tokenizer_conflict(new, existing)  # resuming the same run
    existing.write_bytes(b"tokenizer B")
    assert tokenizer_conflict(new, existing)  # another run's checkpoints
