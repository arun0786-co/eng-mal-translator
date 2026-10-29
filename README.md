# eng-mal-translator

An English to Malayalam translator built from scratch in PyTorch: a Transformer
encoder-decoder with hand-written attention, trained on public parallel data.
It can also print its output as Manglish (Malayalam in English letters).

```
python translate.py "The sun rises."              # Malayalam script
python translate.py --manglish "The sun rises."   # Manglish
python translate.py --both                        # type sentences, get both back
```

## Files

The first four scripts are the step-by-step pieces, each one runnable on its own:

| step | file | what it shows |
|---|---|---|
| 1 | `vocab.py` | building a word vocabulary with `<PAD> <SOS> <EOS> <UNK>` |
| 2 | `tokenize_and_pad.py` | turning sentences into fixed-length id sequences |
| 3 | `embed.py` | ids to vectors with `nn.Embedding` |
| 4 | `positional.py` | sine/cosine positional encoding |

The full translator builds on them:

| file | what it does |
|---|---|
| `model.py` | positional encoding, multi-head attention, encoder and decoder layers, the Transformer, greedy and beam search decoding |
| `data.py` | text normalization, subword tokenizer, dataset storage, length-bucketed batching and padding |
| `download_data.py` | downloads training corpora and the FLORES-200 and Tatoeba test sets |
| `prepare_data.py` | cleans pairs, removes test-set overlap, trains the tokenizer, encodes everything |
| `train.py` | training loop with warmup, label smoothing, dev evaluation and checkpoints |
| `translate.py` | command-line translation, `--manglish` or `--both` for romanized output; interactive when nothing is piped in; splits lines into sentences first |
| `evaluate.py` | BLEU and chrF on FLORES-200 devtest and Tatoeba, or the dev set with `--sets flores_dev` |
| `average.py` | averages the weights of the last few checkpoints of a run |
| `manglish.py` | rule-based Malayalam script to Manglish conversion |

Word-level vocabularies like the one in `vocab.py` fall apart for Malayalam:
words join together (ഉദിക്കുന്നു, ഉദിച്ചു, ഉദിക്കും...), so almost every
new sentence would be full of `<UNK>`. The real pipeline uses a sentencepiece
subword vocabulary shared by both languages, keeping the same special ids
(`<PAD>`=0, `<SOS>`=1, `<EOS>`=2, `<UNK>`=3).

## Setup

```
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
source .venv/bin/activate
pytest
```

## Data

| corpus | pairs | use |
|---|---|---|
| PMIndia (original statmt release) | 33k | small, government press releases; good for checking the pipeline |
| Samanantar v0.2 (via OPUS) | 5.9M | main training data, ~410 MB zip |
| FLORES-200 dev / devtest | 997 / 1012 | dev set during training / final test |
| Tatoeba | 802 | second test set of short everyday sentences |

`prepare_data.py` removes test sentences from the training data and drops
pairs that are probably not translations: the wrong script on either side,
very different lengths, or different numbers on the two sides. On 1M
Samanantar pairs the number rule drops 1.25%, mostly two related news
sentences rather than a translation, such as "iPhone 7 ... September 2016"
next to a Malayalam sentence about 2020. It also removes quote marks that only
one side has (3.7% of those pairs), which otherwise teach the model to open
plain questions with a stray “.
The OPUS copy of PMIndia (v1b) has misaligned lines, so `download_data.py`
takes PMIndia from the original release instead. The OPUS server limits each
connection to about 50 KB/s, so files over 50 MB are fetched over 16
connections at once (about 20 minutes for Samanantar here).

## Running

Small check (minutes on a laptop):

```
python download_data.py
python prepare_data.py --corpora pmindia --vocab-size 8000
python train.py --out checkpoints/pmindia --epochs 30 --warmup 800 --eval-every 600
```

Full run on a GPU:

```
python download_data.py --corpora samanantar
python prepare_data.py --corpora samanantar --max-pairs 2000000 --vocab-size 16000
python train.py --d-model 512 --n-heads 8 --n-layers 6 --d-ff 2048 \
    --max-tokens 25000 --lr 5e-4 --warmup 4000 --epochs 10 --amp
python average.py checkpoints/step*.pt --out checkpoints/averaged.pt
python evaluate.py --sets flores_dev --checkpoint checkpoints/best.pt
python evaluate.py --sets flores_dev --checkpoint checkpoints/averaged.pt
python evaluate.py --save            # test sets, with whichever scored higher on dev
python translate.py --manglish "Where is the railway station?"
```

`train.py` keeps `checkpoints/best.pt` (best dev chrF on the first 400 dev
sentences, set with `--dev-decode`), `checkpoints/last.pt`, the weights from
the last 5 evaluations (`step*.pt`, set with `--keep-snapshots`) and
`checkpoints/train.log`. `--resume` continues from `last.pt` at the exact batch
it stopped on. Averaging the `step*.pt` weights with `average.py` often scores
a little higher than any single checkpoint; compare them on the dev set, not
the test sets. A checkpoint folder has its own copy of `spm.model`, so it can
be copied elsewhere and used directly. Multi-GPU training is not implemented.

chrF is the main number to watch. Malayalam packs several English words into
one, so word-level BLEU stays low even for reasonable translations.

## Manglish

`manglish.py` converts the model's Malayalam output with spelling rules
(consonants, vowel signs, chillu letters, common clusters such as ന്റ -> nt,
ണ്ട -> nd, ങ്ങ -> ng). Manglish has no standard spelling, so it follows the
casual style: എന്റെ -> ente, ഉണ്ട് -> undu, ഞങ്ങൾ -> njangal. A few rules
depend on the neighbouring letters: ട after a vowel is d (നിങ്ങളുടെ ->
ningalude, but ഇഷ്ടം -> ishtam), and a consonant followed by ്വ is written
with w (സ്വന്തം -> swantham). Long vowels are doubled (മലയാളം -> malayaalam),
which is clearer than the common "malayalam" but less casual.

```
$ python translate.py --both
> I like tea.
ചായ ഇഷ്ടമാണ്.
chaaya ishtamaanu.
```

## Status

- All code is written and `pytest` passes (45 tests).
- First real run: the default small model (11.5M parameters) on 1M Samanantar
  pairs on an M4 Pro Mac. It was paused at about step 7000 of a planned 12
  epochs. Dev results on the first 400 FLORES dev sentences:

  | step | dev loss | chrF |
  |---|---|---|
  | 2000 | 5.88 | 7.9 |
  | 4000 | 4.75 | 18.4 |
  | 6000 | 4.08 | 24.5 |

  Test scores of the step-6000 checkpoint (`python evaluate.py`):

  | test set | beam 4 BLEU | beam 4 chrF | greedy chrF |
  |---|---|---|---|
  | FLORES-200 devtest (1012) | 1.50 | 23.80 | 23.77 |
  | Tatoeba (802) | 10.11 | 40.89 | 38.59 |

  Short everyday sentences already come out right, for example "Where is the
  railway station?" -> റെയിൽവേ സ്റ്റേഷൻ എവിടെയാണ്? (reyilve steshan
  evideyaanu?). Long news sentences start well and then drift.
  Resume with `python train.py --resume --epochs 12 --warmup 4000 --eval-every 2000`.
- On Apple MPS, PyTorch's allocator cached up to 15 GB of freed memory while
  the model needed under 1 GB, which made the Mac swap. `train.py` now clears
  that cache every 50 steps (about 5 GB, ~10% slower steps).
- Decoding caches each decoder layer's keys and values, and beam search runs
  on whole batches. On 40 FLORES sentences this made greedy 3.2x faster and
  beam 4 5.3x faster with identical output; a full `evaluate.py` run takes
  about 20 s on the M4 Pro.
- `--amp` has not been run (no CUDA GPU used yet).
