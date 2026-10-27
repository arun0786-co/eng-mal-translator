"""Translate English to Malayalam with a trained checkpoint.

    python translate.py "The sun rises in the east."
    python translate.py --manglish "The sun rises in the east."   # Malayalam in English letters
    python translate.py --beam 1 "Greedy decoding is faster."
    echo "Good morning." | python translate.py      # one sentence per line on stdin
"""
import argparse
import sys
from pathlib import Path

import torch

from data import Tokenizer
from manglish import to_manglish
from model import Transformer


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_translator(checkpoint, device):
    ckpt = torch.load(checkpoint, map_location="cpu")
    model = Transformer(**ckpt["config"])
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    tok = Tokenizer(Path(checkpoint).parent / "spm.model")
    return model, tok


def translate_sentences(model, tok, sentences, device, beam=4, batch_size=64, max_len=200):
    model.eval()
    out = []
    if beam > 1:
        for ids in tok.encode(sentences):
            src = torch.tensor([ids[:max_len]], device=device)
            out.append(model.beam_search(src, beam_size=beam, max_len=max_len))
    else:
        # Greedy decoding can do a whole batch at once
        encoded = tok.encode(sentences)
        for i in range(0, len(encoded), batch_size):
            chunk = [ids[:max_len] for ids in encoded[i: i + batch_size]]
            src = torch.zeros(len(chunk), max(map(len, chunk)), dtype=torch.long)
            for row, ids in enumerate(chunk):
                src[row, : len(ids)] = torch.tensor(ids)
            out.extend(model.greedy_decode(src.to(device), max_len=max_len))
    return tok.decode(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("text", nargs="*", help="English sentence to translate; reads stdin if empty")
    parser.add_argument("--checkpoint", default="checkpoints/best.pt")
    parser.add_argument("--beam", type=int, default=4, help="beam size, 1 = greedy")
    parser.add_argument("--manglish", action="store_true", help="print Manglish instead of Malayalam script")
    args = parser.parse_args()

    device = get_device()
    model, tok = load_translator(args.checkpoint, device)

    if args.text:
        sentences = [" ".join(args.text)]
    else:
        sentences = [line.strip() for line in sys.stdin if line.strip()]
    for translation in translate_sentences(model, tok, sentences, device, beam=args.beam):
        print(to_manglish(translation) if args.manglish else translation)


if __name__ == "__main__":
    main()
