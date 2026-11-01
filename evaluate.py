"""Score a checkpoint on the held-out test sets with BLEU and chrF.

    python evaluate.py
    python evaluate.py --checkpoint checkpoints/pmindia/best.pt --beam 1
    python evaluate.py --sets flores_dev     # compare checkpoints on dev, not test
    python evaluate.py --length-penalty 1.0 --no-repeat-ngram 0   # plain beam search

chrF is the more useful number for Malayalam: one Malayalam word often packs
what English says in several, so word-level BLEU stays low even for decent
translations. References get the same normalization as the training data
(chillu letters, zero-width characters).
"""
import argparse
import time
from pathlib import Path

import sacrebleu

from data import normalize, read_lines
from translate import default_checkpoint, get_device, load_translator, translate_sentences

RAW = Path("data/raw")
SETS = {
    "flores_dev": "FLORES-200 dev",
    "flores_test": "FLORES-200 devtest (news/wiki)",
    "tatoeba": "Tatoeba (everyday sentences)",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", default=default_checkpoint(), help="default: checkpoints/averaged.pt, else best.pt")
    parser.add_argument("--beam", type=int, default=4)
    parser.add_argument("--length-penalty", type=float, default=1.6, help="above 1 favours longer translations")
    parser.add_argument("--no-repeat-ngram", type=int, default=4, help="never use the same sequence of this many tokens twice (0 = off)")
    parser.add_argument("--sets", nargs="+", choices=SETS, default=["flores_test", "tatoeba"])
    parser.add_argument("--limit", type=int, default=None, help="only score the first N sentences of each set")
    parser.add_argument("--save", action="store_true", help="write translations next to the checkpoint")
    args = parser.parse_args()
    if not Path(args.checkpoint).exists():
        parser.error(f"no checkpoint at {args.checkpoint}: train one first (see README) or pass --checkpoint")

    device = get_device()
    model, tok = load_translator(args.checkpoint, device)
    settings = f"beam {args.beam}"
    if args.beam > 1:
        settings += f", length penalty {args.length_penalty}"
    if args.no_repeat_ngram:
        settings += f", no repeated {args.no_repeat_ngram}-grams"
    for name in args.sets:
        src = read_lines(RAW / f"{name}.en")[: args.limit]
        refs = [normalize(r) for r in read_lines(RAW / f"{name}.ml")[: args.limit]]
        t0 = time.time()
        hyps = translate_sentences(model, tok, src, device, beam=args.beam, length_penalty=args.length_penalty,
                                   no_repeat_ngram=args.no_repeat_ngram)
        bleu = sacrebleu.corpus_bleu(hyps, [refs])
        chrf = sacrebleu.corpus_chrf(hyps, [refs])
        print(f"{SETS[name]}: {len(src)} sentences, BLEU {bleu.score:.2f}, chrF {chrf.score:.2f} "
              f"({settings}, {time.time() - t0:.0f}s)")
        if args.save:
            ckpt = Path(args.checkpoint)
            out = ckpt.with_name(f"{ckpt.stem}.{name}.beam{args.beam}.hyp.ml")
            out.write_text("".join(h + "\n" for h in hyps), encoding="utf-8")


if __name__ == "__main__":
    main()
