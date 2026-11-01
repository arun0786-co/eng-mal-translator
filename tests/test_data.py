from pathlib import Path

import pytest
import torch

from data import PairDataset, collate, make_batches, normalize, pad
from model import EOS_ID, PAD_ID, SOS_ID
from prepare_data import keep_pair, match_quotes

SPM = Path("data/processed/spm.model")


def test_normalize_chillu_and_spaces():
    old_style = "\u0d05\u0d35\u0d28\u0d4d\u200d  \u0d35\u0d28\u0d4d\u0d28\u0d41 "  # old-style chillu
    assert normalize(old_style) == "\u0d05\u0d35\u0d7b \u0d35\u0d28\u0d4d\u0d28\u0d41"  # അവൻ വന്നു


def test_normalize_drops_zero_width_joiners():
    # They only change how letters are drawn. sentencepiece reads a non-joiner
    # as a word break, which split ഓസ്ട്രേലിയ (Australia) in two.
    assert normalize("\u0d13\u0d38\u0d4d\u200c\u0d1f\u0d4d\u0d30\u0d47\u0d32\u0d3f\u0d2f") == "\u0d13\u0d38\u0d4d\u0d1f\u0d4d\u0d30\u0d47\u0d32\u0d3f\u0d2f"
    assert normalize("\u0d05\u0d35\u0d7e\u200d") == "\u0d05\u0d35\u0d7e"  # ZWJ after an atomic chillu


def test_pad_matches_tokenize_and_pad():
    # Same output as process_sentence in tokenize_and_pad.py, padded to the longest row
    out = pad([[1, 4, 5, 6, 2], [1, 7, 8, 2]])
    assert out.tolist() == [[1, 4, 5, 6, 2], [1, 7, 8, 2, 0]]


def test_keep_pair_filters():
    assert keep_pair("The sun rises.", "സൂര്യൻ ഉദിക്കുന്നു.", 60)
    assert not keep_pair("The sun rises.", "The sun rises.", 60)  # untranslated
    assert not keep_pair("സൂര്യൻ", "സൂര്യൻ", 60)  # wrong script on the English side
    assert not keep_pair("Hi", "സൂര്യൻ ഉദിക്കുന്നു ഉദിക്കുന്നു ഉദിക്കുന്നു", 60)  # length mismatch
    assert not keep_pair("", "സൂര്യൻ", 60)
    assert not keep_pair("Rates were cut to 7.75 per cent.", "പലിശ 6.75% ആയി കുറച്ചു.", 60)  # different numbers
    assert keep_pair("The CBI registered 1800 cases.", "സി.ബി.ഐ 1,800 കേസുകൾ രജിസ്റ്റർ ചെയ്തു.", 60)
    assert keep_pair("Farmers pay only 4% interest.", "കർഷകർ നാലു ശതമാനം പലിശ മാത്രം നൽകണം.", 60)  # number as a word
    assert keep_pair("Immediate protection of victims.", "6. ഇരകൾക്ക് ഉടനടി സംരക്ഷണം.", 60)  # list marker
    # From 40 English characters on, the lengths must be closer: a much shorter
    # Malayalam side is usually a partial translation, a much longer one runs on
    # into the next sentence of the article. Short sentences vary more.
    assert not keep_pair("If you live in an area where the response is limited, focus on the good you do.",
                         "ശുശ്രൂഷയിൽ ചെയ്യുന്ന നന്മയിൽ ശ്രദ്ധിക്കുക.", 60)
    assert not keep_pair("BJP had managed to win just three seats.",
                         "അതേ സമയം ബംഗാൾ സ്വന്തമാക്കുകയെന്ന ലക്ഷ്യവുമായി ഇറങ്ങിയ ബിജെപിക്ക് മൂന്ന് സീറ്റിൽ മാത്രമാണ് ജയിക്കാൻ സാധിച്ചത്.", 60)
    assert keep_pair("The woman surrendered to the police after committing the crime.",
                     "കുറ്റകൃത്യം ചെയ്ത ശേഷം യുവതി പൊലീസിൽ കീഴടങ്ങുകയായിരുന്നു.", 60)
    assert keep_pair("I can get you fired.", "എനിക്ക് നിങ്ങളെ ജോലിയിൽ നിന്നും പുറത്താക്കാൻ കഴിയും.", 60)


def test_match_quotes_drops_one_sided_quotes():
    assert match_quotes("Where are we?", "“എവിടെയാ ഉള്ളെ ?") == ("Where are we?", "എവിടെയാ ഉള്ളെ ?")
    assert match_quotes('He said "no" again.', "അവൻ വീണ്ടും ഇല്ല എന്ന് പറഞ്ഞു.") == (
        "He said no again.", "അവൻ വീണ്ടും ഇല്ല എന്ന് പറഞ്ഞു.")
    # Quotes on both sides stay, and so do apostrophes
    both = ('"Yes," she said.', "“അതെ,” അവൾ പറഞ്ഞു.")
    assert match_quotes(*both) == both
    assert match_quotes("Don't go.", "പോകരുത്.") == ("Don't go.", "പോകരുത്.")


@pytest.fixture
def dataset(tmp_path):
    src = [[1, 4, 2], [1, 4, 5, 6, 2], [1, 5, 2], [1, 4, 5, 5, 5, 5, 2]]
    tgt = [[1, 7, 2], [1, 7, 8, 2], [1, 8, 2], [1, 7, 7, 2]]
    PairDataset.save(tmp_path / "d.pt", src, tgt)
    return PairDataset(tmp_path / "d.pt"), src, tgt


def test_dataset_roundtrip(dataset):
    ds, src, tgt = dataset
    assert len(ds) == 4
    for i in range(4):
        s, t = ds[i]
        assert s.tolist() == src[i] and t.tolist() == tgt[i]


def test_batches_cover_everything_within_budget(dataset):
    ds, _, _ = dataset
    batches = make_batches(ds, max_tokens=10)
    assert sorted(i for b in batches for i in b) == [0, 1, 2, 3]
    for b in batches:
        longest = max(max(ds.src_len[i], ds.tgt_len[i]) for i in b)
        assert len(b) == 1 or longest * len(b) <= 10
    src, tgt = collate(ds, batches[0])
    assert src.shape[0] == tgt.shape[0] == len(batches[0])


@pytest.mark.skipif(not SPM.exists(), reason="run prepare_data.py first")
def test_tokenizer_special_ids_and_roundtrip():
    from data import Tokenizer
    tok = Tokenizer(SPM)
    ids = tok.encode(["The sun rises"])[0]
    assert ids[0] == SOS_ID and ids[-1] == EOS_ID and PAD_ID not in ids
    assert tok.sp.id_to_piece(PAD_ID) == "<PAD>"
    assert tok.decode([ids[1:-1]]) == ["The sun rises"]
    assert tok.decode(tok.encode(["സൂര്യൻ ഉദിക്കുന്നു"]))[0] == "സൂര്യൻ ഉദിക്കുന്നു"
