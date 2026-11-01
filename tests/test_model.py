import math

import pytest
import torch

from model import (EOS_ID, PAD_ID, SOS_ID, PositionalEncoding, Transformer, make_tgt_mask,
                   repeated_ngram_mask, strip_special)


def tiny_model(vocab_size=9):
    torch.manual_seed(0)
    return Transformer(vocab_size, d_model=32, n_heads=4, n_layers=2, d_ff=64, dropout=0.0)


def test_positional_encoding_matches_positional_py():
    # Values printed by positional.py for 6 positions and 4 dimensions
    pe = PositionalEncoding(4, max_len=6).pe
    assert torch.allclose(pe[1], torch.tensor([math.sin(1), math.cos(1), math.sin(0.01), math.cos(0.01)]), atol=1e-6)
    assert torch.allclose(pe[0], torch.tensor([0.0, 1.0, 0.0, 1.0]))


def test_output_shape():
    model = tiny_model()
    src = torch.tensor([[1, 4, 5, 6, 2, 0]])
    tgt = torch.tensor([[1, 7, 8]])
    assert model(src, tgt).shape == (1, 3, 9)


def test_decoder_cannot_see_future_tokens():
    model = tiny_model().eval()
    src = torch.tensor([[1, 4, 5, 6, 2]])
    a = model(src, torch.tensor([[1, 7, 8, 2]]))
    b = model(src, torch.tensor([[1, 7, 5, 5]]))
    # Positions 0 and 1 only depend on tokens 0..1, which are the same
    assert torch.allclose(a[:, :2], b[:, :2], atol=1e-5)
    assert not torch.allclose(a[:, 2:], b[:, 2:], atol=1e-5)


def test_source_padding_is_ignored():
    model = tiny_model().eval()
    tgt = torch.tensor([[1, 7, 8]])
    a = model(torch.tensor([[1, 4, 5, 6, 2]]), tgt)
    b = model(torch.tensor([[1, 4, 5, 6, 2, PAD_ID, PAD_ID]]), tgt)
    assert torch.allclose(a, b, atol=1e-5)


def test_tgt_mask_blocks_future_and_padding():
    mask = make_tgt_mask(torch.tensor([[1, 7, 0]]))[0, 0]
    expected = torch.tensor([[True, False, False], [True, True, False], [True, True, False]])
    assert torch.equal(mask, expected)


def test_learns_the_sun_rises():
    # The two sentences from vocab.py: "The sun rises" -> "സൂര്യൻ ഉദിക്കുന്നു"
    model = tiny_model()
    src = torch.tensor([[1, 4, 5, 6, 2]])
    tgt = torch.tensor([[1, 7, 8, 2]])
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    for _ in range(100):
        logits = model(src, tgt[:, :-1])
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, 9), tgt[:, 1:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    assert model.greedy_decode(src) == [[7, 8]]
    assert model.beam_search(src, beam_size=3) == [[7, 8]]


def test_greedy_decode_batch_handles_different_lengths():
    model = tiny_model().eval()
    src = torch.tensor([[1, 4, 5, 6, 2], [1, 4, 2, 0, 0]])
    out = model.greedy_decode(src, max_len=5)
    assert len(out) == 2
    assert all(SOS_ID not in row and EOS_ID not in row and PAD_ID not in row for row in out)


def test_greedy_decode_does_not_depend_on_batch():
    # A short sentence has to stop at its own length limit, even when it is
    # padded to the length of a much longer sentence in the same batch
    torch.manual_seed(0)
    model = Transformer(30, d_model=32, n_heads=4, n_layers=2, d_ff=64, dropout=0.0).eval()
    with torch.no_grad():
        # Random models tend to repeat <SOS>; with these rows at zero the
        # output is ordinary tokens and never <EOS>
        model.embedding.weight[[SOS_ID, EOS_ID]] = 0.0
    short = torch.tensor([[1, 5, 6, 2]])
    batch = torch.zeros(2, 15, dtype=torch.long)
    batch[0, :4] = short[0]
    batch[1] = torch.randint(4, 30, (15,))
    alone = model.greedy_decode(short)[0]
    assert len(alone) == 2 * 4 + 10
    assert model.greedy_decode(batch)[0] == alone


def test_cached_decode_step_matches_full_decode():
    model = tiny_model(vocab_size=20).eval()
    src = torch.tensor([[1, 4, 5, 6, 2], [1, 7, 2, 0, 0]])
    tgt = torch.tensor([[1, 9, 12, 15, 3], [1, 11, 10, 8, 17]])
    memory, src_mask = model.encode(src)
    full = model.decode(tgt, memory, src_mask)
    cache = model.new_cache()
    for t in range(tgt.size(1)):
        step = model.decode_step(tgt[:, t: t + 1], memory, src_mask, cache, t)
        assert torch.allclose(step, full[:, t], atol=1e-5)


def test_greedy_decode_matches_full_recompute():
    # Reference: the slow version that re-runs the decoder over the whole prefix
    torch.manual_seed(1)
    model = Transformer(30, d_model=32, n_heads=4, n_layers=2, d_ff=64, dropout=0.0).eval()
    src = torch.randint(4, 30, (3, 7))
    src[2, 4:] = PAD_ID
    memory, src_mask = model.encode(src)
    out = torch.full((3, 1), SOS_ID)
    done = torch.zeros(3, dtype=torch.bool)
    for _ in range(12):
        next_id = model.decode(out, memory, src_mask)[:, -1].argmax(-1).masked_fill(done, PAD_ID)
        out = torch.cat([out, next_id[:, None]], dim=1)
        done |= next_id == EOS_ID
    expected = [strip_special(row) for row in out[:, 1:].tolist()]
    assert model.greedy_decode(src, max_len=12) == expected


def reference_beam_search(model, src, beam_size, max_len=128, length_penalty=1.0):
    # The simple one-sentence version: re-runs the decoder over every prefix
    # and handles candidates one by one. src: (1, src_len), no padding.
    max_len = min(max_len, 2 * src.size(1) + 10)
    memory, src_mask = model.encode(src)
    beams = torch.full((1, 1), SOS_ID)
    scores = torch.zeros(1)
    finished = []
    for step in range(1, max_len + 1):
        n = beams.size(0)
        logits = model.decode(beams, memory.expand(n, -1, -1), src_mask.expand(n, -1, -1, -1))[:, -1]
        log_probs = torch.log_softmax(logits, dim=-1)
        top_scores, top_idx = (scores[:, None] + log_probs).view(-1).topk(2 * beam_size)
        new_beams, new_scores = [], []
        for score, idx in zip(top_scores.tolist(), top_idx.tolist()):
            beam_id, token = divmod(idx, log_probs.size(-1))
            if token == EOS_ID:
                finished.append((score / step ** length_penalty, beams[beam_id, 1:].tolist()))
            else:
                new_beams.append(torch.cat([beams[beam_id], torch.tensor([token])]))
                new_scores.append(score)
            if len(new_beams) == beam_size:
                break
        if len(finished) >= beam_size:
            break
        beams = torch.stack(new_beams)
        scores = torch.tensor(new_scores)
    if not finished:
        finished = [(s / max_len ** length_penalty, b[1:].tolist()) for s, b in zip(scores.tolist(), beams)]
    return strip_special(max(finished, key=lambda f: f[0])[1])


@pytest.mark.parametrize("length_penalty", [1.0, 1.6])
def test_batched_beam_search_matches_reference(length_penalty):
    # Small vocab with a boosted <EOS> so some beams end early and others run
    # to the length limit, covering both ways a sentence can finish
    for seed in range(5):
        torch.manual_seed(seed)
        model = Transformer(12, d_model=32, n_heads=4, n_layers=2, d_ff=64, dropout=0.0).eval()
        with torch.no_grad():
            model.embedding.weight[EOS_ID] *= 1.5 + seed * 0.3
        sentences = [torch.randint(4, 12, (n,)).tolist() for n in (5, 3, 7, 2)]
        batch = torch.zeros(len(sentences), 7, dtype=torch.long)
        for row, ids in enumerate(sentences):
            batch[row, : len(ids)] = torch.tensor(ids)
        expected = [reference_beam_search(model, torch.tensor([ids]), beam_size=3, length_penalty=length_penalty)
                    for ids in sentences]
        assert model.beam_search(batch, beam_size=3, length_penalty=length_penalty) == expected


def test_repeated_ngram_mask():
    tokens = torch.tensor([[1, 5, 6, 5], [1, 7, 7, 7]])
    banned = lambda mask: [row.nonzero().flatten().tolist() for row in mask]
    assert banned(repeated_ngram_mask(tokens, 2, 8)) == [[6], [7]]  # 5 6 and 7 7 were seen
    assert banned(repeated_ngram_mask(tokens, 3, 8)) == [[], [7]]  # 6 5 was not
    assert not repeated_ngram_mask(tokens, 5, 8).any()  # shorter than n


class FixedPreference(Transformer):
    # Always prefers token 4, then 5, then 6 ..., whatever came before, so on
    # its own it writes 4 4 4 ... and never <EOS>
    def decode_step(self, *args):
        logits = super().decode_step(*args)  # still fills the cache
        fixed = torch.full_like(logits, float("-inf"))
        fixed[:, 4:] = -torch.arange(logits.size(1) - 4, dtype=logits.dtype)
        return fixed


def blocked_greedy(length, n, vocab_size):
    # The same choice made the slow way: the most preferred token whose
    # n-gram with the tokens before it has not appeared yet
    seq = [SOS_ID]
    for _ in range(length):
        tail = seq[len(seq) - n + 1:]
        banned = {seq[i + n - 1] for i in range(len(seq) - n + 1) if seq[i: i + n - 1] == tail}
        seq.append(min(t for t in range(4, vocab_size) if t not in banned))
    return seq[1:]


@pytest.mark.parametrize("n", [2, 3])
def test_no_repeat_ngram(n):
    torch.manual_seed(0)
    model = FixedPreference(40, d_model=16, n_heads=2, n_layers=1, d_ff=32, dropout=0.0).eval()
    src = torch.randint(4, 40, (3, 6))  # 6 tokens: outputs run to the limit of 22
    assert model.greedy_decode(src) == [[4] * 22] * 3
    assert model.greedy_decode(src, no_repeat_ngram=n) == [blocked_greedy(22, n, 40)] * 3

    def repeats(ids):
        grams = list(zip(*(ids[i:] for i in range(n))))
        return len(set(grams)) < len(grams)

    beams = model.beam_search(src, beam_size=3, no_repeat_ngram=n)
    assert repeats(model.beam_search(src, beam_size=3)[0])
    assert not any(repeats(ids) for ids in beams)
    assert beams == [model.beam_search(row[None], beam_size=3, no_repeat_ngram=n)[0] for row in src]


def test_strip_special():
    assert strip_special([7, 8, EOS_ID, 5, PAD_ID]) == [7, 8]
    assert strip_special([7, PAD_ID]) == [7]
