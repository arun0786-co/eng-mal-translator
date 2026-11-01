"""Text normalization, the subword tokenizer, and storing and batching the
encoded sentence pairs.
"""
import random
import re
import unicodedata
from array import array

import sentencepiece as spm
import torch

from model import EOS_ID, PAD_ID, SOS_ID, UNK_ID

# Older Malayalam text writes chillu letters as consonant + virama + ZWJ,
# newer text uses single atomic characters. Both look the same on screen,
# so map everything to the atomic form.
CHILLU = {
    "\u0d23\u0d4d\u200d": "\u0d7a",  # NNA + virama + ZWJ -> chillu NNA
    "\u0d28\u0d4d\u200d": "\u0d7b",  # NA + virama + ZWJ -> chillu NA
    "\u0d30\u0d4d\u200d": "\u0d7c",  # RA + virama + ZWJ -> chillu RA
    "\u0d32\u0d4d\u200d": "\u0d7d",  # LA + virama + ZWJ -> chillu LA
    "\u0d33\u0d4d\u200d": "\u0d7e",  # LLA + virama + ZWJ -> chillu LLA
    "\u0d15\u0d4d\u200d": "\u0d7f",  # KA + virama + ZWJ -> chillu KA
}
CHILLU_RE = re.compile("|".join(CHILLU))
# Zero-width space, non-joiner and joiner, and the byte order mark
INVISIBLE = re.compile("[\u200b\u200c\u200d\ufeff]")


def normalize(text):
    text = unicodedata.normalize("NFC", text)
    text = CHILLU_RE.sub(lambda m: CHILLU[m.group()], text)
    # Zero-width spaces and byte order marks carry no meaning, and zero-width
    # joiners only change how letters are drawn. Left in, a non-joiner reads
    # as a word break to sentencepiece and splits words like ഓസ്ട്രേലിയ in two.
    text = INVISIBLE.sub("", text)
    return " ".join(text.split())


class Tokenizer:
    # Thin wrapper around a trained sentencepiece model. It splits words into
    # subword pieces, so unseen Malayalam word forms still get real ids
    # instead of all becoming <UNK>.
    def __init__(self, model_path):
        self.sp = spm.SentencePieceProcessor(model_file=str(model_path))
        assert self.sp.pad_id() == PAD_ID and self.sp.bos_id() == SOS_ID and self.sp.eos_id() == EOS_ID

    def __len__(self):
        return self.sp.get_piece_size()

    def encode(self, texts):
        # Same idea as process_sentence in tokenize_and_pad.py: ids wrapped in
        # <SOS> ... <EOS>. Padding happens later, per batch.
        return [[SOS_ID] + ids + [EOS_ID] for ids in self.sp.encode([normalize(t) for t in texts])]

    def decode(self, ids_list):
        return self.sp.decode(ids_list)


def train_tokenizer(text_files, model_prefix, vocab_size, max_sentences=2_000_000):
    spm.SentencePieceTrainer.train(
        input=[str(f) for f in text_files],
        model_prefix=str(model_prefix),
        vocab_size=vocab_size,
        model_type="unigram",
        character_coverage=1.0,
        input_sentence_size=max_sentences,
        shuffle_input_sentence=True,
        # Same special tokens and ids as vocab.py
        pad_id=PAD_ID, pad_piece="<PAD>",
        bos_id=SOS_ID, bos_piece="<SOS>",
        eos_id=EOS_ID, eos_piece="<EOS>",
        unk_id=UNK_ID, unk_piece="<UNK>",
        num_threads=8,
        minloglevel=2,
    )


class PairDataset:
    # Token ids for every sentence pair, stored as one flat tensor per side
    # plus offsets. Much smaller on disk than a list of a million tensors.
    def __init__(self, path):
        d = torch.load(path)
        self.src, self.src_off = d["src"], d["src_off"]
        self.tgt, self.tgt_off = d["tgt"], d["tgt_off"]
        self.src_len = (self.src_off[1:] - self.src_off[:-1]).tolist()
        self.tgt_len = (self.tgt_off[1:] - self.tgt_off[:-1]).tolist()

    @staticmethod
    def save(path, src_ids, tgt_ids):
        def flatten(seqs):
            # int16 holds ids up to 32767, plenty for a 16k vocabulary
            flat = array("h")
            for s in seqs:
                flat.extend(s)
            lengths = torch.tensor([0] + [len(s) for s in seqs])
            return torch.frombuffer(flat, dtype=torch.int16).clone(), lengths.cumsum(0)

        src, src_off = flatten(src_ids)
        tgt, tgt_off = flatten(tgt_ids)
        torch.save({"src": src, "src_off": src_off, "tgt": tgt, "tgt_off": tgt_off}, path)

    def __len__(self):
        return len(self.src_len)

    def __getitem__(self, i):
        s = self.src[self.src_off[i]: self.src_off[i + 1]]
        t = self.tgt[self.tgt_off[i]: self.tgt_off[i + 1]]
        return s.long(), t.long()


def make_batches(dataset, max_tokens, shuffle=True, seed=0):
    # Group sentences of similar length so batches need little padding.
    # Each batch holds about max_tokens tokens (counting padding).
    idx = list(range(len(dataset)))
    rng = random.Random(seed)
    if shuffle:
        rng.shuffle(idx)
    idx.sort(key=lambda i: max(dataset.src_len[i], dataset.tgt_len[i]))

    batches, batch, longest = [], [], 0
    for i in idx:
        n = max(dataset.src_len[i], dataset.tgt_len[i])
        if batch and max(longest, n) * (len(batch) + 1) > max_tokens:
            batches.append(batch)
            batch, longest = [], 0
        batch.append(i)
        longest = max(longest, n)
    if batch:
        batches.append(batch)
    if shuffle:
        rng.shuffle(batches)
    return batches


def pad(seqs):
    # Fill short sequences with <PAD> so the batch is one rectangle
    out = torch.full((len(seqs), max(len(s) for s in seqs)), PAD_ID, dtype=torch.long)
    for row, s in enumerate(seqs):
        out[row, : len(s)] = torch.as_tensor(s)
    return out


def collate(dataset, batch):
    pairs = [dataset[i] for i in batch]
    return pad([p[0] for p in pairs]), pad([p[1] for p in pairs])


def read_lines(path):
    with open(path, encoding="utf-8") as f:
        return [line.rstrip("\n") for line in f]
