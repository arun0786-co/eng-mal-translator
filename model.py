"""The Transformer encoder-decoder, written out by hand.

Positional encoding, multi-head attention, pre-norm encoder and decoder
layers, and greedy and beam search decoding that cache each layer's keys and
values. The first four scripts (vocab.py ... positional.py) build up to it.
"""
import math

import torch
import torch.nn as nn

# Same special token ids as vocab.py. The sentencepiece tokenizer is trained
# to use these exact ids too.
PAD_ID = 0
SOS_ID = 1
EOS_ID = 2
UNK_ID = 3


class PositionalEncoding(nn.Module):
    # The sine/cosine table from positional.py, built once for every position
    # up to max_len and added to a whole batch of embeddings.
    def __init__(self, d_model, max_len=512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        # A buffer moves with .to(device) but is not trained. persistent=False
        # keeps it out of checkpoints, since it is rebuilt here anyway.
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x, offset=0):
        # x: (batch, seq_len, d_model). offset is the position of the first
        # token, used when decoding feeds in one new token at a time.
        return x + self.pe[offset: offset + x.size(1)]


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must divide evenly into heads"
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def split_heads(self, x):
        # (batch, seq, d_model) -> (batch, heads, seq, d_head)
        b, s, _ = x.shape
        return x.view(b, s, self.n_heads, self.d_head).transpose(1, 2)

    def forward(self, query, key, value, mask=None, cache=None, static=False):
        # cache (only while decoding) is a dict that keeps the keys and values
        # of earlier steps, so each new token is projected once instead of
        # re-running the whole sentence. static=True means key/value never
        # change (cross-attention to the encoder output): project them once.
        q = self.split_heads(self.q_proj(query))
        if cache is not None and static and "k" in cache:
            k, v = cache["k"], cache["v"]
        else:
            k = self.split_heads(self.k_proj(key))
            v = self.split_heads(self.v_proj(value))
            if cache is not None:
                if not static and "k" in cache:
                    k = torch.cat([cache["k"], k], dim=2)
                    v = torch.cat([cache["v"], v], dim=2)
                cache["k"], cache["v"] = k, v

        # Scaled dot-product attention: how much each query word looks at each key word
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.d_head)
        if mask is not None:
            # mask is True where attention is allowed
            scores = scores.masked_fill(~mask, float("-inf"))
        weights = self.dropout(torch.softmax(scores, dim=-1))
        out = weights @ v

        # (batch, heads, seq, d_head) -> (batch, seq, d_model)
        b, _, s, _ = out.shape
        out = out.transpose(1, 2).reshape(b, s, self.n_heads * self.d_head)
        return self.out_proj(out)


class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x):
        return self.net(x)


# Both layer types use pre-norm (LayerNorm before each sublayer). The original
# paper puts it after, but pre-norm trains more reliably on small setups.
class EncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ff = FeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, src_mask):
        h = self.norm1(x)
        x = x + self.dropout(self.self_attn(h, h, h, src_mask))
        x = x + self.dropout(self.ff(self.norm2(x)))
        return x


class DecoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ff = FeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, memory, src_mask, tgt_mask, cache=None):
        self_cache = cross_cache = None
        if cache is not None:
            self_cache, cross_cache = cache["self"], cache["cross"]
        # 1. Look at the Malayalam words written so far (never the future ones)
        h = self.norm1(x)
        x = x + self.dropout(self.self_attn(h, h, h, tgt_mask, cache=self_cache))
        # 2. Look at the encoded English sentence
        h = self.norm2(x)
        x = x + self.dropout(self.cross_attn(h, memory, memory, src_mask, cache=cross_cache, static=True))
        x = x + self.dropout(self.ff(self.norm3(x)))
        return x


def make_src_mask(src):
    # (batch, src_len) -> (batch, 1, 1, src_len), True for real tokens
    return (src != PAD_ID)[:, None, None, :]


def make_tgt_mask(tgt):
    # Padding mask combined with a lower-triangular "no peeking ahead" mask
    # -> (batch, 1, tgt_len, tgt_len)
    t = tgt.size(1)
    causal = torch.tril(torch.ones(t, t, dtype=torch.bool, device=tgt.device))
    return (tgt != PAD_ID)[:, None, None, :] & causal[None, None]


class Transformer(nn.Module):
    def __init__(self, vocab_size, d_model=256, n_heads=4, n_layers=4, d_ff=1024, dropout=0.1, max_len=512):
        super().__init__()
        self.config = dict(
            vocab_size=vocab_size, d_model=d_model, n_heads=n_heads,
            n_layers=n_layers, d_ff=d_ff, dropout=dropout, max_len=max_len,
        )
        self.d_model = d_model
        # English and Malayalam share one subword vocabulary, so one embedding
        # table serves the encoder, the decoder and the output layer.
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=PAD_ID)
        self.pos = PositionalEncoding(d_model, max_len)
        self.dropout = nn.Dropout(dropout)
        self.encoder_layers = nn.ModuleList(EncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers))
        self.decoder_layers = nn.ModuleList(DecoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers))
        self.encoder_norm = nn.LayerNorm(d_model)
        self.decoder_norm = nn.LayerNorm(d_model)
        self.out_proj = nn.Linear(d_model, vocab_size, bias=False)
        self.out_proj.weight = self.embedding.weight

        nn.init.normal_(self.embedding.weight, mean=0.0, std=d_model ** -0.5)
        with torch.no_grad():
            self.embedding.weight[PAD_ID].zero_()

    def embed(self, ids, offset=0):
        return self.dropout(self.pos(self.embedding(ids) * math.sqrt(self.d_model), offset))

    def encode(self, src):
        src_mask = make_src_mask(src)
        x = self.embed(src)
        for layer in self.encoder_layers:
            x = layer(x, src_mask)
        return self.encoder_norm(x), src_mask

    def decode(self, tgt, memory, src_mask):
        tgt_mask = make_tgt_mask(tgt)
        x = self.embed(tgt)
        for layer in self.decoder_layers:
            x = layer(x, memory, src_mask, tgt_mask)
        return self.out_proj(self.decoder_norm(x))

    def forward(self, src, tgt):
        # src: English ids (batch, src_len)
        # tgt: Malayalam ids starting with <SOS> (batch, tgt_len)
        # returns scores for the next word at every position (batch, tgt_len, vocab)
        memory, src_mask = self.encode(src)
        return self.decode(tgt, memory, src_mask)

    def new_cache(self):
        return [{"self": {}, "cross": {}} for _ in self.decoder_layers]

    def decode_step(self, last_ids, memory, src_mask, cache, step):
        # Same result as decode(...)[:, -1], but only the newest token
        # (batch, 1) goes in; earlier tokens come from the cache. No causal
        # mask is needed because the cache only holds past tokens.
        x = self.embed(last_ids, offset=step)
        for layer, layer_cache in zip(self.decoder_layers, cache):
            x = layer(x, memory, src_mask, None, layer_cache)
        return self.out_proj(self.decoder_norm(x))[:, -1]

    @torch.no_grad()
    def greedy_decode(self, src, max_len=128, no_repeat_ngram=0):
        # Translate a batch by repeatedly picking the most likely next word.
        # A translation is rarely more than twice as long as its source.
        limits = torch.clamp(2 * (src != PAD_ID).sum(1) + 10, max=max_len)
        memory, src_mask = self.encode(src)
        b = src.size(0)
        cache = self.new_cache()
        tokens = torch.full((b, 1), SOS_ID, dtype=torch.long, device=src.device)
        done = torch.zeros(b, dtype=torch.bool, device=src.device)
        for step in range(int(limits.max())):
            logits = self.decode_step(tokens[:, -1:], memory, src_mask, cache, step)
            if no_repeat_ngram:
                logits = logits.masked_fill(repeated_ngram_mask(tokens, no_repeat_ngram, logits.size(-1)), float("-inf"))
            # Sentences that already finished just get padding
            next_id = logits.argmax(-1).masked_fill(done, PAD_ID)
            tokens = torch.cat([tokens, next_id[:, None]], dim=1)
            done |= (next_id == EOS_ID) | (step + 1 >= limits)
            if done.all():
                break
        return [strip_special(row) for row in tokens.tolist()]

    @torch.no_grad()
    def beam_search(self, src, beam_size=4, max_len=128, length_penalty=1.0, no_repeat_ngram=0):
        # Translate a batch, keeping the beam_size best partial translations of
        # each sentence at every step instead of only the single best one.
        # Each sentence gets k rows, so the decoder runs on (batch * k) rows.
        b, k, device = src.size(0), beam_size, src.device
        limits = torch.clamp(2 * (src != PAD_ID).sum(1) + 10, max=max_len).tolist()
        memory, src_mask = self.encode(src)
        memory = memory.repeat_interleave(k, dim=0)
        src_mask = src_mask.repeat_interleave(k, dim=0)
        cache = self.new_cache()
        tokens = torch.full((b * k, 1), SOS_ID, dtype=torch.long, device=device)
        # Only beam 0 is alive at the start, otherwise the first step would
        # pick the same word k times
        scores = torch.full((b, k), float("-inf"), device=device)
        scores[:, 0] = 0.0
        offsets = torch.arange(b, device=device)[:, None] * k
        rank = torch.arange(2 * k, device=device)
        finished = [[] for _ in range(b)]  # per sentence: (normalised score, ids)
        done = [False] * b

        for step in range(1, max(limits) + 1):
            log_probs = torch.log_softmax(self.decode_step(tokens[:, -1:], memory, src_mask, cache, step - 1), dim=-1)
            vocab = log_probs.size(-1)
            if no_repeat_ngram:
                log_probs = log_probs.masked_fill(repeated_ngram_mask(tokens, no_repeat_ngram, vocab), float("-inf"))
            candidates = (scores.view(-1, 1) + log_probs).view(b, k * vocab)
            # 2k candidates per sentence: at most k of them can be <EOS>, so
            # at least k are left to continue
            top_scores, top_idx = candidates.topk(2 * k, dim=1)
            beam_id, token = top_idx // vocab, top_idx % vocab
            is_eos = token == EOS_ID

            # An <EOS> candidate ends a translation if it ranks above the k-th
            # candidate that continues
            continuing_before = torch.cumsum(~is_eos, dim=1) - (~is_eos).long()
            ends = (is_eos & (continuing_before < k)).nonzero().tolist()
            if ends:
                end_scores, end_beams = top_scores.tolist(), beam_id.tolist()
                for i, j in ends:
                    if not done[i]:
                        ids = tokens[i * k + end_beams[i][j], 1:].tolist()
                        finished[i].append((end_scores[i][j] / step ** length_penalty, ids))

            # The best k candidates that do not end become the new beams
            keep = (is_eos.long() * 2 * k + rank).argsort(dim=1)[:, :k]
            scores = top_scores.gather(1, keep)
            parents = (beam_id.gather(1, keep) + offsets).view(-1)
            tokens = torch.cat([tokens[parents], token.gather(1, keep).view(-1, 1)], dim=1)
            # Each beam continues from its parent's cached keys/values
            for layer_cache in cache:
                for part in layer_cache.values():
                    part["k"], part["v"] = part["k"][parents], part["v"][parents]

            for i in range(b):
                if done[i]:
                    continue
                if len(finished[i]) >= k:
                    done[i] = True
                elif step == limits[i]:
                    # Out of room: fall back to the unfinished beams if nothing ended
                    if not finished[i]:
                        alive = scores[i].tolist()
                        finished[i] = [(s / step ** length_penalty, tokens[i * k + j, 1:].tolist())
                                       for j, s in enumerate(alive)]
                    done[i] = True
            if all(done):
                break

        return [strip_special(max(f, key=lambda x: x[0])[1]) for f in finished]


def repeated_ngram_mask(tokens, n, vocab_size):
    # True for each next token that would repeat an n-gram already in its row:
    # wherever the last n-1 tokens appeared before, the token that followed
    # them then is banned now. tokens: (rows, length) -> (rows, vocab_size)
    rows, length = tokens.shape
    mask = torch.zeros(rows, vocab_size, dtype=torch.bool, device=tokens.device)
    if length < n:
        return mask
    grams = tokens.unfold(1, n, 1)  # (rows, length - n + 1, n)
    hit = (grams[:, :, :-1] == tokens[:, None, length - n + 1:]).all(-1)
    row, pos = hit.nonzero(as_tuple=True)
    mask[row, grams[row, pos, -1]] = True
    return mask


def strip_special(ids):
    # Cut at <EOS> and drop padding
    if EOS_ID in ids:
        ids = ids[: ids.index(EOS_ID)]
    return [i for i in ids if i not in (PAD_ID, SOS_ID)]
