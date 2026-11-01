import pytest
import torch

from average import average_checkpoints
from model import Transformer


def save_model(path, seed, **config):
    torch.manual_seed(seed)
    model = Transformer(20, **config)
    torch.save({"config": model.config, "model": model.state_dict(), "step": seed}, path)
    return model.state_dict()


def test_average_is_the_mean_of_the_weights(tmp_path):
    states = [save_model(tmp_path / f"{seed}.pt", seed, d_model=16, n_heads=2, n_layers=1, d_ff=32)
              for seed in range(3)]
    avg = average_checkpoints([tmp_path / f"{seed}.pt" for seed in range(3)])
    for name, t in avg["model"].items():
        assert torch.allclose(t, sum(s[name] for s in states) / 3, atol=1e-6)
    # The result loads like any other checkpoint
    Transformer(**avg["config"]).load_state_dict(avg["model"])


def test_average_keeps_tied_weights_shared(tmp_path):
    # The embedding and the output layer are one tensor. Saved as two, they
    # make the file bigger by a whole vocab x d_model matrix.
    for seed in range(2):
        save_model(tmp_path / f"{seed}.pt", seed, d_model=16, n_heads=2, n_layers=1, d_ff=32)
    avg = average_checkpoints([tmp_path / f"{seed}.pt" for seed in range(2)])
    assert avg["model"]["out_proj.weight"] is avg["model"]["embedding.weight"]


def test_average_rejects_different_models(tmp_path):
    save_model(tmp_path / "a.pt", 0, d_model=16, n_heads=2, n_layers=1, d_ff=32)
    save_model(tmp_path / "b.pt", 0, d_model=16, n_heads=2, n_layers=2, d_ff=32)
    with pytest.raises(ValueError):
        average_checkpoints([tmp_path / "a.pt", tmp_path / "b.pt"])
