"""Average the weights of several checkpoints into one.

    python average.py checkpoints/step*.pt --out checkpoints/averaged.pt
    python evaluate.py --checkpoint checkpoints/averaged.pt --sets flores_dev

train.py keeps the weights from its last few evaluations as step*.pt. Their
average often translates a little better than any one of them, because it
smooths out the noise of the last updates. Check on the dev set before using it.
"""
import argparse

import torch


def average_checkpoints(paths):
    # Returns the first checkpoint with its weights replaced by the mean of all
    first = torch.load(paths[0], map_location="cpu")
    total = {name: t.double() for name, t in first["model"].items()}
    for path in paths[1:]:
        ckpt = torch.load(path, map_location="cpu")
        if ckpt["config"] != first["config"]:
            raise ValueError(f"{path} has a different model config from {paths[0]}")
        for name, t in ckpt["model"].items():
            total[name] += t.double()
    model = {name: (t / len(paths)).to(first["model"][name].dtype) for name, t in total.items()}
    # Tied weights (the embedding and the output layer) are one tensor in the
    # checkpoints. Keep them one, or the saved file holds the matrix twice.
    shared = {}
    for name, t in first["model"].items():
        model[name] = shared.setdefault(t.data_ptr(), model[name])
    return {"config": first["config"], "model": model, "averaged": [str(p) for p in paths]}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoints", nargs="+")
    parser.add_argument("--out", required=True, help="put it in the checkpoint folder so it finds spm.model")
    args = parser.parse_args()
    torch.save(average_checkpoints(args.checkpoints), args.out)
    print(f"averaged {len(args.checkpoints)} checkpoints -> {args.out}")


if __name__ == "__main__":
    main()
