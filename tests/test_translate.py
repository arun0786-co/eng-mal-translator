import pytest
import torch

from model import EOS_ID, SOS_ID, Transformer
from translate import default_checkpoint, split_sentences, translate_sentences, translate_text


class WordTokenizer:
    # One id per word, enough to drive translate_sentences without sentencepiece
    def __init__(self, words):
        self.ids = {w: i + 4 for i, w in enumerate(words)}
        self.words = {i: w for w, i in self.ids.items()}

    def encode(self, sentences):
        return [[SOS_ID] + [self.ids[w] for w in s.split()] + [EOS_ID] for s in sentences]

    def decode(self, batch):
        return [" ".join(self.words[i] for i in ids if i in self.words) for ids in batch]


@pytest.mark.parametrize("beam", [1, 3])
def test_translations_keep_the_input_order(beam):
    # translate_sentences sorts by length into batches; the results must
    # still line up with the input, and match translating one at a time
    torch.manual_seed(0)
    words = "a b c d e f g h".split()
    model = Transformer(len(words) + 4, d_model=32, n_heads=4, n_layers=2, d_ff=64, dropout=0.0).eval()
    with torch.no_grad():
        model.embedding.weight[[SOS_ID, EOS_ID]] = 0.0  # see test_greedy_decode_does_not_depend_on_batch
    tok = WordTokenizer(words)
    sentences = ["a b c d e f g", "b", "c d e", "h g", "a", "f f f f"]
    cpu = torch.device("cpu")
    one_by_one = [translate_sentences(model, tok, [s], cpu, beam=beam)[0] for s in sentences]
    assert len(set(one_by_one)) > 2
    assert translate_sentences(model, tok, sentences, cpu, beam=beam, batch_size=2) == one_by_one


class NoBlankTokenizer(WordTokenizer):
    def encode(self, sentences):
        assert all(s.strip() for s in sentences), "a blank line reached the model"
        return super().encode(sentences)


def test_blank_lines_stay_blank():
    # The model would make something up for an empty line, so it never sees one
    torch.manual_seed(0)
    words = "a b c".split()
    model = Transformer(len(words) + 4, d_model=32, n_heads=4, n_layers=2, d_ff=64, dropout=0.0).eval()
    tok = NoBlankTokenizer(words)
    cpu = torch.device("cpu")
    expected = translate_sentences(model, tok, ["a b", "c"], cpu, beam=1)
    assert translate_text(model, tok, ["a b", "", "c"], cpu, beam=1) == [expected[0], "", expected[1]]
    assert translate_text(model, tok, ["", " "], cpu, beam=1) == ["", ""]


def test_default_checkpoint(tmp_path):
    # averaged.pt only exists once a run has finished
    assert default_checkpoint(tmp_path) == str(tmp_path / "best.pt")
    (tmp_path / "averaged.pt").touch()
    assert default_checkpoint(tmp_path) == str(tmp_path / "averaged.pt")


@pytest.mark.parametrize("text, sentences", [
    ("Hi. How are you? I am fine.", ["Hi.", "How are you?", "I am fine."]),
    ("It costs 3.5 lakh. That is a lot!", ["It costs 3.5 lakh.", "That is a lot!"]),
    ('"Come here," he said. "Now!"', ['"Come here," he said.', '"Now!"']),
    ("Dr. Rao met A. P. J. Abdul Kalam at a U.S. Army camp.", ["Dr. Rao met A. P. J. Abdul Kalam at a U.S. Army camp."]),
    ("Wait... what?", ["Wait... what?"]),
])
def test_split_sentences(text, sentences):
    assert split_sentences(text) == sentences
