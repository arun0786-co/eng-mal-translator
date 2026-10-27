import math

import torch

from model import EOS_ID, PAD_ID, SOS_ID, PositionalEncoding, Transformer, make_tgt_mask, strip_special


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
    assert model.beam_search(src, beam_size=3) == [7, 8]


def test_greedy_decode_batch_handles_different_lengths():
    model = tiny_model().eval()
    src = torch.tensor([[1, 4, 5, 6, 2], [1, 4, 2, 0, 0]])
    out = model.greedy_decode(src, max_len=5)
    assert len(out) == 2
    assert all(SOS_ID not in row and EOS_ID not in row and PAD_ID not in row for row in out)


def test_strip_special():
    assert strip_special([7, 8, EOS_ID, 5, PAD_ID]) == [7, 8]
    assert strip_special([7, PAD_ID]) == [7]
