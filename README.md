# eng-mal-translator

An English to Malayalam translator built from scratch in PyTorch: a Transformer
encoder-decoder with hand-written attention, trained on public parallel data.
It can also print its output as Manglish (Malayalam in English letters).

```
python translate.py "The sun rises."              # Malayalam script
python translate.py --manglish "The sun rises."   # Manglish
python translate.py --both                        # type sentences, get both back
```

The trained weights are not in the repository. Get them from the `model-v2`
release, or train a model yourself (see Running):

```
gh release download model-v2 --dir checkpoints   # averaged.pt and spm.model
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
| `model.py` | positional encoding, multi-head attention, encoder and decoder layers, the Transformer, greedy and beam search decoding with a key/value cache and repeated n-gram blocking |
| `data.py` | text normalization, subword tokenizer, dataset storage, length-bucketed batching and padding |
| `download_data.py` | downloads training corpora and the FLORES-200 and Tatoeba test sets |
| `prepare_data.py` | cleans pairs, removes test-set overlap, trains the tokenizer, encodes everything |
| `train.py` | training loop with warmup, label smoothing, dev evaluation and checkpoints |
| `translate.py` | command-line translation, `--manglish` or `--both` for romanized output; interactive when nothing is piped in; splits lines into sentences first |
| `evaluate.py` | BLEU and chrF on FLORES-200 devtest and Tatoeba, or the dev set with `--sets flores_dev` |
| `average.py` | averages the weights of the last few checkpoints of a run (`train.py` does it when it finishes) |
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

GitHub Actions runs the same tests on every push (`.github/workflows/tests.yml`).

## Data

| corpus | pairs | use | license |
|---|---|---|---|
| PMIndia (original statmt release) | 33k | small, government press releases; good for checking the pipeline | CC BY 4.0 |
| Samanantar v0.2 (via OPUS) | 5.9M | main training data, ~410 MB zip | CC0 for AI4Bharat's packaging, see below |
| FLORES-200 dev / devtest | 997 / 1012 | dev set during training / final test | CC BY-SA 4.0 |
| Tatoeba | 802 | second test set of short everyday sentences | CC BY 2.0 FR |

Licenses are as stated by [PMIndia](https://data.statmt.org/pmindia/README),
[AI4Bharat](https://indicnlp.ai4bharat.org/samanantar),
[FLORES](https://github.com/facebookresearch/flores) and
[Tatoeba](https://tatoeba.org/en/terms_of_use). AI4Bharat says it does not own
the text Samanantar was extracted from, and the [Hugging Face
copy](https://huggingface.co/datasets/ai4bharat/samanantar) is marked CC BY-NC
4.0, so check before using a model trained on it commercially.

`prepare_data.py` removes test sentences from the training data and drops
pairs that are probably not translations. Shares are for the 1M Samanantar
pairs used here:

- the wrong script on either side;
- very different lengths: from 40 English characters on, a Malayalam side
  under 0.7 or over 2 times as long (0.4 to 3 for shorter sentences). 0.35%
  of FLORES pairs would fail it, and it drops 4.6% of the pairs that a 0.4 to
  3 rule for every length kept. In samples of the Samanantar pairs it drops,
  7 of 10 between 0.4 and 0.6 and 4 of 5 over 2 were partial translations,
  Malayalam that runs on into the next sentence, or unrelated sentences, but
  only 5 of 12 between 0.6 and 0.7 were; the rest were shortened translations
  that would have been fine. It is too strict for PMIndia, whose translations
  are more concise: it drops another 4.6% of PMIndia, and 8 of 12 sampled
  were acceptable;
- different numbers on the two sides (1.25%), mostly two related news
  sentences rather than a translation, such as "iPhone 7 ... September 2016"
  next to a Malayalam sentence about 2020.

It also removes quote marks that only one side has (3.7% of pairs), which
otherwise teach the model to open plain questions with a stray “.

All text first goes through `normalize` in `data.py`: Unicode NFC, one form
for each chillu letter, and no zero-width characters. sentencepiece reads a
zero-width non-joiner as a word break, and 12% of the Malayalam training lines
have one, so leaving them in teaches the model to split words such as
ഓസ്ട്രേലിയ (Australia) in two.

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

The model in Status (training took 3 hours 10 minutes on an M4 Pro Mac):

```
python download_data.py --corpora samanantar
python prepare_data.py --corpora samanantar --max-pairs 1000000 --vocab-size 16000
python train.py --epochs 12 --warmup 4000 --eval-every 2000
python evaluate.py --save
python translate.py --manglish "Where is the railway station?"
```

A bigger model on a GPU (not run yet):

```
python download_data.py --corpora samanantar
python prepare_data.py --corpora samanantar --max-pairs 2000000 --vocab-size 16000
python train.py --d-model 512 --n-heads 8 --n-layers 6 --d-ff 2048 \
    --max-tokens 25000 --lr 5e-4 --warmup 4000 --epochs 10 --amp
python evaluate.py --sets flores_dev --checkpoint checkpoints/best.pt
python evaluate.py --sets flores_dev     # the averaged weights
```

`train.py` keeps `checkpoints/best.pt` (best dev chrF on the first 400 dev
sentences, set with `--dev-decode`), `checkpoints/last.pt`, the weights from
the last 5 evaluations (`step*.pt`, set with `--keep-snapshots`), their
average `checkpoints/averaged.pt` (written when training finishes) and
`checkpoints/train.log`. `translate.py` and `evaluate.py` use `averaged.pt`
when it exists and `best.pt` otherwise. `--resume` continues from `last.pt`
at the exact batch it stopped on. Without it, `train.py` will not start over
in a folder that already holds a run, and it never trains into a folder whose
`spm.model` differs from `data/processed/`. A checkpoint folder has its own
copy of `spm.model`, so it can be copied elsewhere and used directly.
Multi-GPU training is not implemented.

The averaged weights often score a little higher than any single checkpoint
(`average.py` makes the same average by hand); compare them on the dev set,
not the test sets. The same goes for the decoding settings, which were tuned
on dev for the model below: a length penalty of 1.6 in beam search
(`--length-penalty`), and no sequence of 4 subword tokens used twice in a
translation (`--no-repeat-ngram`).

chrF is the main number to watch. Malayalam packs several English words into
one, so word-level BLEU stays low even for reasonable translations.

## Manglish

`manglish.py` converts the model's Malayalam output with spelling rules
(consonants, vowel signs, chillu letters, common clusters such as ന്റ -> nt,
ണ്ട -> nd, ങ്ങ -> ng). Manglish has no standard spelling, so it follows the
casual style: എന്റെ -> ente, ഉണ്ട് -> undu, ഞങ്ങൾ -> njangal. A few rules
depend on the neighbouring letters: ട after a vowel is d (നിങ്ങളുടെ ->
ningalude, but ഇഷ്ടം -> ishtam), a consonant followed by ്വ is written
with w (സ്വന്തം -> swantham), and a word ending in a consonant that native
words rarely end in (സ, ഷ, ഡ, ഗ, ജ and a few more) gets no final u, since it
is nearly always English or a name (ബസ് -> bas, സുരേഷ് -> suresh,
പ്രസിഡന്റ് -> prasidant, but മനസ്സ് -> manassu). Long vowels are doubled
(മലയാളം -> malayaalam), which is clearer than the common "malayalam" but less
casual.

```
$ python translate.py --both
> I like tea.
എനിക്ക് ചായ ഇഷ്ടമാണ്.
enikku chaaya ishtamaanu.
```

## Status

- All code is written and `pytest` passes (72 tests).
- Trained model: the default small model (11.5M parameters) on 1M Samanantar
  pairs for 12 epochs on an M4 Pro Mac. It was trained twice with the same
  settings: the first run's data was prepared before the zero-width, quote,
  number and stricter length rules above, the second run's with all of them.
  The second run is the current model. It took 25,680 steps in 190 minutes,
  about 0.44 s per step while other jobs shared the Mac (the first run took
  about 0.29 s per step). Dev results during training (first 400 FLORES dev
  sentences, greedy):

  | step | dev loss | chrF |
  |---|---|---|
  | 2000 | 5.86 | 7.3 |
  | 6000 | 4.09 | 25.4 |
  | 10000 | 3.40 | 30.7 |
  | 14000 | 3.09 | 33.4 |
  | 18000 | 2.95 | 35.0 |
  | 22000 | 2.84 | 36.6 |
  | 24000 | 2.80 | 38.1 |
  | 25680 | 2.78 | 37.0 |

  On all 997 dev sentences with beam 4 and a length penalty of 1.6, the best
  checkpoint (step 24000) scored chrF 39.95 and the average of the last five
  snapshots (steps 18000 to 25680) 39.55. The best checkpoint was picked on
  the first 400 of those sentences, though, and on the other 597 the average
  was ahead: chrF 39.65 against 39.52 (paired bootstrap p = 0.24) and BLEU
  6.38 against 5.81 (p = 0.02). So the scores below are for the averaged
  weights, as they were for the first run. On dev, the length penalty of 1.6
  raised chrF from 38.69 (at 1.0) to 39.55, and 2.0 added only 0.11.
  Blocking repeated 4-grams on top of that gave 39.89 (p = 0.001); blocking
  3-, 5- or 6-grams gave 39.68 to 39.71.

  Test scores, BLEU / chrF (`python evaluate.py`: beam 4 with a length
  penalty of 1.6, and no repeated 4-grams in beam search or greedy):

  | model | FLORES-200 devtest (1012) | Tatoeba (802) |
  |---|---|---|
  | first run, beam 4 | 5.90 / 38.96 | 13.64 / 48.44 |
  | second run, beam 4 | 5.84 / 39.37 | 13.44 / 47.72 |
  | first run, greedy | 4.56 / 36.36 | 12.31 / 46.05 |
  | second run, greedy | 4.91 / 37.00 | 11.99 / 46.44 |

  So the cleaning barely moved the scores: the second run is ahead on FLORES
  (chrF +0.41 with beam search, p = 0.07; +0.64 greedy, p = 0.02) and behind
  on Tatoeba with beam search (-0.72, p = 0.08; +0.39 greedy, p = 0.16).
  Without the repeat blocking the second run scores 5.86 / 39.00 and
  13.44 / 47.75. The cleaning did fix what it was aimed at, judging by the
  FLORES devtest translations with beam search:

  | | first run | second run |
  |---|---|---|
  | translations under half as long as the reference | 52 | 23 |
  | words split in two (a lone സ്) | 41 | 0 |
  | translations with the same numbers as the English (of 196 with numbers; references: 183) | 164 | 172 |
  | translations repeating a word 3-gram, without / with repeat blocking | 33 / 1 | 42 / 3 |

  Everyday sentences mostly come out right. Of ten tried, eight were right,
  one lost "on Monday" (the first run kept it) and one was wrong:

  | English | Malayalam | Manglish |
  |---|---|---|
  | I like tea. | എനിക്ക് ചായ ഇഷ്ടമാണ്. | enikku chaaya ishtamaanu. |
  | We will meet tomorrow at the bus stand. | നാളെ ഞങ്ങൾ ബസ് സ്റ്റാൻഡിൽ കാണും. | naale njangal bas staandil kaanum. |
  | I went to the market. I bought some fish. Then I came home. | ഞാൻ മാർക്കറ്റിലേക്ക് പോയി. ഞാൻ കുറച്ച് മീൻ വാങ്ങി. പിന്നെ ഞാൻ വീട്ടിൽ വന്നു. | njaan maarkkattilekku poyi. njaan kurachu meen vaangi. pinne njaan veettil vannu. |
  | The police arrested two people in Kochi on Monday. | കൊച്ചിയിൽ രണ്ട് പേരെ പൊലീസ് അറസ്റ്റ് ചെയ്തു. ("on Monday" is missing) | kochiyil randu pere polees arast cheythu. |
  | How much does this cost? | എത്ര ചെലവാണ് ഈ വില? ("how much expense is this price?") | ethra chelavaanu ee vila? |

- Known problems of this model:
  - Translations run short, more so for long sentences: on FLORES dev the
    median length of a translation relative to its reference is 0.87 for
    sentences under 15 words and 0.74 for 35 words or more (0.84 and 0.71
    for the first run).
  - On Tatoeba it leaves out more than the first run (14 translations under
    half as long as the reference, against 9), such as ദയവായി ("please") or
    an object, and sometimes the meaning changes: "I challenged him to a
    game" became ഞാനവനെ കളിയാക്കി ("I mocked him").
  - Repeat blocking still lets a word come out three or four times in a row
    (ബസ് ബസ് ബസ് ബസ് സ്റ്റേഷൻ), in 9 of 1012 FLORES devtest translations.
    Also banning a third copy of the same token in a row removed these on dev
    (chrF +0.04), but it breaks an ellipsis after a word, which the tokenizer
    splits into three "." tokens.
- On Apple MPS, PyTorch's allocator cached up to 15 GB of freed memory while
  the model needed under 1 GB, which made the Mac swap. `train.py` now clears
  that cache every 50 steps (about 5 GB, ~10% slower steps).
- Decoding caches each decoder layer's keys and values, and beam search runs
  on whole batches. On 40 FLORES sentences this made greedy 3.2x faster and
  beam 4 5.3x faster with identical output; a full `evaluate.py` run takes
  about 20 s on the M4 Pro.
- `--amp` has not been run (no CUDA GPU used yet).

## Credits

- Samanantar: Ramesh et al., "Samanantar: The Largest Publicly Available
  Parallel Corpora Collection for 11 Indic Languages", TACL 10 (2022).
- PMIndia: Haddow and Kirefu, "PMIndia -- A Collection of Parallel Corpora of
  Languages of India", arXiv:2001.09907 (2020).
- FLORES-200: NLLB Team, "No Language Left Behind: Scaling Human-Centered
  Machine Translation" (2022).
- Tatoeba: sentences from [tatoeba.org](https://tatoeba.org), through
  [OPUS](https://opus.nlpl.eu).
- The model follows Vaswani et al., "Attention Is All You Need" (2017).
