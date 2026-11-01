"""Translate English to Malayalam with a trained checkpoint.

    python translate.py "The sun rises in the east."
    python translate.py --manglish "The sun rises in the east."   # Malayalam in English letters
    python translate.py --both "The sun rises in the east."       # both, one line each
    python translate.py --beam 1 "Greedy decoding is faster."
    echo "Good morning." | python translate.py      # each line of stdin
    python translate.py < story.txt > story.ml.txt  # a whole file, blank lines kept
    python translate.py --both                      # type sentences one at a time
"""
import argparse
import re
import sys
from pathlib import Path

import torch

from data import Tokenizer, pad
from manglish import to_manglish
from model import Transformer

# A sentence ends at . ! or ? followed by a space and a capital letter, digit
# or opening quote, unless the word before is a title, an initial (A. P. J.)
# or an abbreviation with dots (U.S.)
SENTENCE_END = re.compile(r"""(?<=[.!?])\s+(?=["“‘'(]?[A-Z0-9])""")
TITLES = {"Mr.", "Mrs.", "Ms.", "Dr.", "Prof.", "St.", "Sri.", "Smt.", "Jr.", "Sr.", "No.", "vs.", "etc."}
INITIALS = re.compile(r"(?:[A-Za-z]\.)+")


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def default_checkpoint(folder="checkpoints"):
    # train.py averages its last snapshots into averaged.pt when it finishes.
    # The average translated at least as well as best.pt in both runs so far,
    # but a run that was stopped early only has best.pt.
    averaged = Path(folder) / "averaged.pt"
    return str(averaged) if averaged.exists() else str(Path(folder) / "best.pt")


def load_translator(checkpoint, device):
    ckpt = torch.load(checkpoint, map_location="cpu")
    model = Transformer(**ckpt["config"])
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    tok = Tokenizer(Path(checkpoint).parent / "spm.model")
    return model, tok


def translate_sentences(model, tok, sentences, device, beam=4, batch_size=64, max_len=200, length_penalty=1.6,
                        no_repeat_ngram=4):
    if not sentences:
        return []
    model.eval()
    encoded = [ids[:max_len] for ids in tok.encode(sentences)]
    # Batch sentences of similar length together so there is little padding,
    # then put the translations back in the original order
    order = sorted(range(len(encoded)), key=lambda i: len(encoded[i]))
    out = [None] * len(encoded)
    for start in range(0, len(order), batch_size):
        idx = order[start: start + batch_size]
        src = pad([encoded[i] for i in idx]).to(device)
        # A length penalty above 1 favours longer translations, and the model's
        # output runs short: chrF on FLORES dev rose from 38.7 at 1.0 to 39.6
        # at 1.6 and changed little above that. Blocking repeated 4-grams stops
        # the loops it sometimes falls into (തരം തരം തരം ...) and raised dev
        # chrF from 39.6 to 39.9 (37.3 to 37.6 with greedy decoding).
        if beam > 1:
            hyps = model.beam_search(src, beam_size=beam, max_len=max_len, length_penalty=length_penalty,
                                     no_repeat_ngram=no_repeat_ngram)
        else:
            hyps = model.greedy_decode(src, max_len=max_len, no_repeat_ngram=no_repeat_ngram)
        for i, h in zip(idx, hyps):
            out[i] = h
    return tok.decode(out)


def split_sentences(text):
    out = []
    for piece in SENTENCE_END.split(text):
        last = out[-1].split()[-1] if out else ""
        if last in TITLES or INITIALS.fullmatch(last):
            out[-1] += " " + piece
        else:
            out.append(piece)
    return out


def translate_text(model, tok, lines, device, beam=4):
    # The model learned from single sentences and tends to drop the end of a
    # line that has several, so translate each sentence and join them back up.
    # Blank lines stay blank, so a translated file lines up with the original.
    pieces = [split_sentences(line) if line.strip() else [] for line in lines]
    flat = translate_sentences(model, tok, [s for p in pieces for s in p], device, beam=beam)
    out, i = [], 0
    for p in pieces:
        out.append(" ".join(flat[i: i + len(p)]))
        i += len(p)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("text", nargs="*", help="English sentence to translate; reads stdin if empty")
    parser.add_argument("--checkpoint", default=default_checkpoint(), help="default: checkpoints/averaged.pt, else best.pt")
    parser.add_argument("--beam", type=int, default=4, help="beam size, 1 = greedy")
    parser.add_argument("--manglish", action="store_true", help="print Manglish instead of Malayalam script")
    parser.add_argument("--both", action="store_true", help="print the Malayalam and the Manglish")
    args = parser.parse_args()
    if not Path(args.checkpoint).exists():
        parser.error(f"no checkpoint at {args.checkpoint}: train one first (see README) or pass --checkpoint")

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
                show(translate_text(model, tok, [line], device, beam=args.beam)[0])
    else:
        sentences = [line.strip() for line in sys.stdin]
    for translation in translate_text(model, tok, sentences, device, beam=args.beam):
        show(translation)


if __name__ == "__main__":
    main()
