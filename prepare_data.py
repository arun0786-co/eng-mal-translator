"""Clean the raw corpora, train the subword tokenizer and encode everything.

    python prepare_data.py --corpora pmindia
    python prepare_data.py --corpora samanantar --max-pairs 2000000

Writes to data/processed/: spm.model (tokenizer), train.pt, dev.pt and the
cleaned text files.
"""
import argparse
import random
import re
from pathlib import Path

from data import PairDataset, Tokenizer, normalize, read_lines, train_tokenizer

RAW = Path("data/raw")
OUT = Path("data/processed")

MALAYALAM = re.compile(r"[ഀ-ൿ]")
LATIN = re.compile(r"[A-Za-z]")
DOUBLE_QUOTES = re.compile(r'["“”«»]')
NUMBERS = re.compile(r"\d[\d,]*")
LIST_MARKER = re.compile(r"^\(?\d+[.)]\s+")


def numbers(text):
    # 1,800 and 1800, or 07 and 7, are the same number; a list marker at the
    # start of a line ("6. ") is not part of the sentence
    return {n.replace(",", "").lstrip("0") for n in NUMBERS.findall(LIST_MARKER.sub("", text))}


def keep_pair(en, ml, max_words):
    if not en or not ml:
        return False
    if len(en.split()) > max_words or len(ml.split()) > max_words:
        return False
    # Right script on each side: English must be mostly Latin letters and
    # Malayalam mostly Malayalam letters. Drops untranslated or swapped lines.
    en_latin, ml_mal = len(LATIN.findall(en)), len(MALAYALAM.findall(ml))
    if MALAYALAM.search(en) or en_latin < 0.5 * len(en.replace(" ", "")):
        return False
    if ml_mal < 0.5 * len(ml.replace(" ", "")):
        return False
    # Different numbers on the two sides usually mean two related news
    # sentences rather than a translation (iPhone 7 ... 2016 / 2020 ൽ ...).
    # A side with no digits passes: translators often write numbers as words.
    en_numbers, ml_numbers = numbers(en), numbers(ml)
    if en_numbers and ml_numbers and en_numbers != ml_numbers:
        return False
    # Very different lengths usually mean a bad alignment. From 40 English
    # characters on, under 0.5% of FLORES pairs have a Malayalam side under 0.7
    # or over 2 times as long. Samanantar pairs that do are often partial
    # translations, Malayalam that runs on into the next sentence of the
    # article, or unrelated sentences, but some are shortened translations
    # that would have been fine (see README). Short sentences vary more
    # ("Why?" / "എന്തിനുവേണ്ടി ?").
    ratio = len(ml) / len(en)
    if len(en) >= 40:
        return 0.7 <= ratio <= 2.0
    return 0.4 <= ratio <= 3.0


def match_quotes(en, ml):
    # Lines of dialogue from novels often have quote marks on the Malayalam
    # side only (Where are we? / “എവിടെയാ ഉള്ളെ ?). A model trained on them
    # starts plain questions with a stray “, so drop quotes only one side has.
    if DOUBLE_QUOTES.search(en) and not DOUBLE_QUOTES.search(ml):
        en = " ".join(DOUBLE_QUOTES.sub("", en).split())
    elif DOUBLE_QUOTES.search(ml) and not DOUBLE_QUOTES.search(en):
        ml = " ".join(DOUBLE_QUOTES.sub("", ml).split())
    return en, ml


def load_corpus(name):
    return list(zip(read_lines(RAW / f"{name}.en"), read_lines(RAW / f"{name}.ml")))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpora", nargs="+", default=["pmindia"])
    parser.add_argument("--max-pairs", type=int, default=None, help="randomly keep at most this many training pairs")
    parser.add_argument("--max-words", type=int, default=60)
    parser.add_argument("--max-tokens", type=int, default=128, help="drop pairs longer than this after tokenizing")
    parser.add_argument("--vocab-size", type=int, default=16000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.vocab_size > 32767:
        parser.error("--vocab-size must fit in int16 (at most 32767)")
    OUT.mkdir(parents=True, exist_ok=True)

    # Never train on anything that appears in the dev or test sets
    held_out = set()
    for name in ("flores_dev", "flores_test", "tatoeba"):
        for en, ml in load_corpus(name):
            held_out.add(normalize(en).lower())
            held_out.add(normalize(ml))

    pairs, seen = [], set()
    stats = dict(total=0, filtered=0, duplicate=0, held_out=0)
    for name in args.corpora:
        for en, ml in load_corpus(name):
            stats["total"] += 1
            en, ml = normalize(en), normalize(ml)
            if not keep_pair(en, ml, args.max_words):
                stats["filtered"] += 1
                continue
            if en.lower() in held_out or ml in held_out:
                stats["held_out"] += 1
                continue
            en, ml = match_quotes(en, ml)
            if (en, ml) in seen:
                stats["duplicate"] += 1
            else:
                seen.add((en, ml))
                pairs.append((en, ml))
    del seen
    print(f"read {stats['total']} pairs: dropped {stats['filtered']} by filters, "
          f"{stats['duplicate']} duplicates, {stats['held_out']} overlapping test sets")

    random.Random(args.seed).shuffle(pairs)
    if args.max_pairs:
        pairs = pairs[: args.max_pairs]
    print(f"keeping {len(pairs)} training pairs")

    with open(OUT / "train.en", "w", encoding="utf-8") as f:
        f.writelines(en + "\n" for en, _ in pairs)
    with open(OUT / "train.ml", "w", encoding="utf-8") as f:
        f.writelines(ml + "\n" for _, ml in pairs)

    print("training sentencepiece tokenizer...")
    train_tokenizer([OUT / "train.en", OUT / "train.ml"], OUT / "spm", args.vocab_size)
    tok = Tokenizer(OUT / "spm.model")

    def encode_split(en_lines, ml_lines, path, limit_len):
        src, tgt = tok.encode(en_lines), tok.encode(ml_lines)
        if limit_len:
            kept = [(s, t) for s, t in zip(src, tgt) if len(s) <= args.max_tokens and len(t) <= args.max_tokens]
            print(f"  {path.name}: {len(kept)} pairs ({len(src) - len(kept)} longer than {args.max_tokens} tokens dropped)")
            src, tgt = [s for s, _ in kept], [t for _, t in kept]
        else:
            print(f"  {path.name}: {len(src)} pairs")
        PairDataset.save(path, src, tgt)
        return src, tgt

    print("encoding...")
    src, tgt = encode_split([p[0] for p in pairs], [p[1] for p in pairs], OUT / "train.pt", limit_len=True)
    n_tok = sum(map(len, src)) + sum(map(len, tgt))
    print(f"  train tokens: {n_tok:,} (avg {sum(map(len, src)) / len(src):.1f} en / "
          f"{sum(map(len, tgt)) / len(tgt):.1f} ml per sentence)")
    dev = load_corpus("flores_dev")
    encode_split([en for en, _ in dev], [ml for _, ml in dev], OUT / "dev.pt", limit_len=False)


if __name__ == "__main__":
    main()
