"""Translate English to Malayalam with a trained checkpoint.

    python translate.py "The sun rises in the east."
    python translate.py --manglish "The sun rises in the east."   # Malayalam in English letters
    python translate.py --both "The sun rises in the east."       # both, one line each
    python translate.py --beam 1 "Greedy decoding is faster."
    echo "Good morning." | python translate.py      # one sentence per line on stdin
    python translate.py --both                      # type sentences one at a time
"""
import argparse
import sys
from pathlib import Path

import torch

from data import Tokenizer, pad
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
    encoded = [ids[:max_len] for ids in tok.encode(sentences)]
    # Batch sentences of similar length together so there is little padding,
    # then put the translations back in the original order
    order = sorted(range(len(encoded)), key=lambda i: len(encoded[i]))
    out = [None] * len(encoded)
    for start in range(0, len(order), batch_size):
        idx = order[start: start + batch_size]
        src = pad([encoded[i] for i in idx]).to(device)
        if beam > 1:
            hyps = model.beam_search(src, beam_size=beam, max_len=max_len)
        else:
            hyps = model.greedy_decode(src, max_len=max_len)
        for i, h in zip(idx, hyps):
            out[i] = h
    return tok.decode(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("text", nargs="*", help="English sentence to translate; reads stdin if empty")
    parser.add_argument("--checkpoint", default="checkpoints/best.pt")
    parser.add_argument("--beam", type=int, default=4, help="beam size, 1 = greedy")
    parser.add_argument("--manglish", action="store_true", help="print Manglish instead of Malayalam script")
    parser.add_argument("--both", action="store_true", help="print the Malayalam and the Manglish")
    args = parser.parse_args()

    device = get_device()
    model, tok = load_translator(args.checkpoint, device)

    def show(translation):
        if args.both or not args.manglish:
            print(translation)
        if args.both or args.manglish:
            print(to_manglish(translation))

    if args.text:
        sentences = [" ".join(args.text)]
    elif sys.stdin.isatty():
        # Nothing piped in: translate each line as it is typed
        import readline  # gives input() arrow keys and history
        print("Type an English sentence and press Enter. Ctrl-D quits.")
        while True:
            try:
                line = input("> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                return
            if line:
                show(translate_sentences(model, tok, [line], device, beam=args.beam)[0])
    else:
        sentences = [line.strip() for line in sys.stdin if line.strip()]
    for translation in translate_sentences(model, tok, sentences, device, beam=args.beam):
        show(translation)


if __name__ == "__main__":
    main()
