"""Batched decode for the Qwen3.8 stack: B sequences share every decode step.

One decode step at batch 1 reads all the weights to produce a few tokens of one
sequence. Here each row of the static caches is its own sequence, with its own length,
so the same read serves B of them. A prompt is prefilled into a free row on its own
(prompts differ in length, and prefill is compute bound anyway); when a row's answer
ends the next prompt takes the row, so the rows stay full for the whole run.

Greedy, like Qwen38Generator, and the same MTP speculative step with a per-row
acceptance count. In fp32 the tokens are the ones Qwen38Generator writes; in bf16 the
larger GEMMs round differently, which moves some near-tied tokens.
"""

from collections import deque
from typing import Iterable, Iterator, List, Optional, Tuple

import torch

from .qwen38_model import DecodeCtx, LayerCache, Qwen38Cache, Qwen38Generator
# decode steps queued ahead of a prefill: a prefill is host bound (about half its time
# the GPU waits for the next kernel), and these run in the gaps
PREFILL_STEPS = 2
# most steps in flight (launched, result not read yet)
MAX_IN_FLIGHT = 8


class _Row:
    __slots__ = ("tag", "out", "skip")

    def __init__(self, tag, first: int, skip: int):
        self.tag = tag
        self.out = [first]
        # results of steps launched before the row was filled belong to the previous sequence
        self.skip = skip


class Qwen38BatchGenerator(Qwen38Generator):
    def __init__(self, model, batch: int, use_cuda_graph: bool = True, draft_vocab: int = 0):
        super().__init__(model, use_cuda_graph=use_cuda_graph, draft_vocab=draft_vocab)
        self.batch = int(batch)
        self._step_fn = None
        self.row_caches: List[Tuple[Qwen38Cache, Optional[Qwen38Cache]]] = []

    # ---------------- buffers

    def _ensure(self, max_len: int, batch: Optional[int] = None):
        """Caches of at least max_len slots. Growing keeps what the rows hold."""
        if self.cache is not None and self.max_len >= max_len:
            return
        b, device, dtype = self.batch, self.device, self.dtype
        old, old_mtp, old_len = self.cache, self.mtp_cache, self.max_len
        if old is not None:
            # the graphs dropped below may still be replaying
            torch.cuda.current_stream().synchronize()
        max_len = -(-max_len // 1024) * 1024
        self.max_len = max_len
        self.cache = Qwen38Cache(self.cfg, b, max_len, device, dtype)
        # from 1: slot 0 of the draft cache is never attended, and a row nothing was
        # filled into still has to find a key
        self.cache.pos = torch.ones(b, dtype=torch.long, device=device)
        if self.model.mtp is not None:
            self.mtp_cache = Qwen38Cache(self.cfg, b, max_len, device, dtype, layer_types=["full_attention"], with_linear=False)
        for new, prev in ((self.cache, old), (self.mtp_cache, old_mtp)):
            if new is None or prev is None:
                continue
            new.pos.copy_(prev.pos)
            for lc, plc in zip(new.layers, prev.layers):
                if lc.k is not None:
                    lc.k[:, :, :old_len].copy_(plc.k)
                    lc.v[:, :, :old_len].copy_(plc.v)
                else:
                    lc.conv.copy_(plc.conv)
                    lc.rec.copy_(plc.rec)
        self.rope_table = self.model.model.language_model.rotary.table(max_len + 64, dtype)
        if old is None:
            hs = self.cfg.hidden_size
            self.rope_delta = torch.zeros(b, dtype=torch.long, device=device)
            self.active = torch.zeros(b, dtype=torch.long, device=device)
            self.nt_buf = torch.zeros(b, 1, dtype=torch.long, device=device)
            self.h_buf = torch.zeros(b, 1, hs, dtype=dtype, device=device)
            # per row: accepted drafts, then the committed tokens
            self.out_buf = torch.zeros(b, 1 + 16, dtype=torch.long, device=device)
        self.graphs = {}
        self._step_fn = None
        self.row_caches = [(self._row_view(self.cache, i), self._row_view(self.mtp_cache, i)) for i in range(b)]

    @staticmethod
    def _row_view(cache: Optional[Qwen38Cache], row: int) -> Optional[Qwen38Cache]:
        """One row of the caches as a batch-1 cache: a prefill through it writes the row."""
        if cache is None:
            return None
        view = Qwen38Cache.__new__(Qwen38Cache)
        view.max_len, view.batch, view.pos, view.layers = cache.max_len, 1, None, []
        for lc in cache.layers:
            row_lc = LayerCache()
            for name in ("k", "v", "conv", "rec"):
                t = getattr(lc, name)
                setattr(row_lc, name, None if t is None else t[row : row + 1])
            view.layers.append(row_lc)
        return view

    def _cos_sin(self, positions: torch.Tensor):
        """positions [B, M] -> cos, sin [B, M, R]."""
        cos, sin = self.rope_table
        idx = (positions + self.rope_delta[:, None]).clamp_(min=0)
        b, m = idx.shape
        return cos.index_select(0, idx.reshape(-1)).view(b, m, -1), sin.index_select(0, idx.reshape(-1)).view(b, m, -1)

    def _ctx(self, positions: torch.Tensor, **kwargs) -> DecodeCtx:
        cos, sin = self._cos_sin(positions)
        return DecodeCtx(pos_idx=positions, qpos=positions, cos=cos, sin=sin, **kwargs)

    # ---------------- step bodies (graph-capturable: no host syncs)

    def _plain_step(self):
        cache = self.cache
        pos = cache.pos
        ctx = self._ctx(pos[:, None], commit=True)
        hidden = self.model.model.language_model(self._embed(self.nt_buf), ctx.cos, ctx.sin, cache=cache, ctx=ctx)
        nt = self._lm_head_argmax(hidden)  # [B, 1]
        self.out_buf[:, 0].fill_(0)
        self.out_buf[:, 1].copy_(nt[:, 0])
        self.nt_buf.copy_(nt)
        self.h_buf.copy_(hidden)
        # a row with no sequence stays where it is
        pos.add_(self.active)

    def _mtp_step(self, depth: int):
        model, cache, mtp_cache = self.model, self.cache, self.mtp_cache
        lm = model.model.language_model
        pos = cache.pos
        ar = torch.arange(depth + 1, device=self.device)
        tok_in, hid_in = self.nt_buf, self.h_buf
        drafts = []
        for k in range(depth):
            ctx = self._ctx((pos + k)[:, None], min_key=1)
            normed, pre = model.mtp(self._embed(tok_in), hid_in, ctx.cos, ctx.sin, mtp_cache.layers[0], ctx)
            tok_in = self._draft_argmax(normed)
            hid_in = pre
            drafts.append(tok_in)
        drafts = torch.cat(drafts, dim=1)  # [B, D]
        tokens = torch.cat([self.nt_buf, drafts], dim=1)  # [B, D+1]
        positions = pos[:, None] + ar  # [B, D+1]
        ctx = self._ctx(positions, commit=False)
        hidden = lm(self._embed(tokens), ctx.cos, ctx.sin, cache=cache, ctx=ctx)  # [B, D+1, H]
        pred = self._lm_head_argmax(hidden)  # [B, D+1]
        match = (pred[:, :depth] == drafts).long()
        accepted = match.cumprod(dim=1).sum(dim=1)  # [B], each in [0, D]
        keep = (ar[None] <= accepted[:, None]).long()  # [B, D+1]
        lm.commit_speculative(cache, keep, accepted)
        # refresh the draft cache from the verified hidden states: pair (token_p, hidden_{p-1})
        prev_hidden = torch.cat([self.h_buf, hidden[:, :depth]], dim=1)
        rctx = DecodeCtx(pos_idx=positions, qpos=positions, cos=ctx.cos, sin=ctx.sin, min_key=1)
        model.mtp(self._embed(tokens), prev_hidden, rctx.cos, rctx.sin, mtp_cache.layers[0], rctx)
        # committed tokens of a row: drafts[:a] then pred[a]; report [a, tok_0..tok_D]
        drafts_ext = torch.cat([drafts, pred[:, -1:]], dim=1)
        committed = torch.where(ar[None] < accepted[:, None], drafts_ext, pred)
        self.out_buf[:, 0].copy_(accepted)
        self.out_buf[:, 1 : depth + 2].copy_(committed)
        a_idx = accepted[:, None]
        self.nt_buf.copy_(pred.gather(1, a_idx))
        self.h_buf.copy_(hidden.gather(1, a_idx[:, :, None].expand(-1, 1, hidden.shape[-1])))
        pos.add_((accepted + 1) * self.active)

    def _snapshot_state(self):
        # taken with a step in flight (caches that grew mid-run): the warm-up on its side
        # stream must not start before the copies are made
        torch.cuda.current_stream().synchronize()
        snap = super()._snapshot_state()
        torch.cuda.current_stream().synchronize()
        return snap

    # ---------------- prefill + loop

    def _fill_row(self, row: int, inputs_embeds, input_ids, position_ids, rope_delta: int, depth: int) -> int:
        """Prefill one prompt into a row (eager, batch 1). Returns its first token."""
        model = self.model
        lm = model.model.language_model
        cache, mtp_cache = self.row_caches[row]
        t = inputs_embeds.shape[1]
        cos, sin = lm.rotary(position_ids, inputs_embeds.dtype)
        hidden = lm(inputs_embeds, cos, sin, cache=cache)  # [1, T, H]
        nt = self._lm_head_argmax(hidden[:, -1:])  # [1, 1]
        if depth > 0:
            # draft cache over the prompt: slot p = (token_p, hidden_{p-1}), p = 1..T-1
            model.mtp(self._embed(input_ids[:, 1:]), hidden[:, :-1], cos[:, 1:], sin[:, 1:], mtp_cache.layers[0], None, start=1)
        self.nt_buf[row].copy_(nt[0])
        self.h_buf[row].copy_(hidden[0, -1:])
        self.cache.pos[row].fill_(t)
        self.rope_delta[row].fill_(rope_delta)
        self.active[row].fill_(1)
        return int(nt.item())

    @torch.no_grad()
    def generate_stream(self, feed: Iterable, max_new_tokens: int, eos_ids, mtp_depth: int = 0) -> Iterator[Tuple[object, List[int]]]:
        """feed yields (tag, inputs_embeds [1, T, H], input_ids [1, T], position_ids
        [3, 1, T], rope_delta); it is read only when a row is free. Yields (tag, token
        ids, eos included) as each sequence ends, in no fixed order."""
        if mtp_depth > 0 and self.model.mtp is None:
            mtp_depth = 0
        depth, span = mtp_depth, mtp_depth + 1
        eos = set(int(e) for e in eos_ids)
        feed = iter(feed)
        rows: List[Optional[_Row]] = [None] * self.batch
        done: List[Tuple[object, List[int]]] = []
        state = {"launched": 0, "more": True, "steps": 0, "tokens": 0}
        in_flight = deque()
        host, events = [], []
        # the adapters a captured step bakes in can differ from the last call's
        self._step_fn = None

        def fill(row: int):
            while state["more"]:
                item = next(feed, None)
                if item is None:
                    state["more"] = False
                    break
                tag, embeds, ids, position_ids, delta = item
                t = embeds.shape[1]
                # steps launched before a result is read can run past the budget
                self._ensure(t + max_new_tokens + (MAX_IN_FLIGHT + 1) * span + 2)
                if any(seq is not None for i, seq in enumerate(rows) if i != row):
                    for _ in range(PREFILL_STEPS):
                        launch()
                first = self._fill_row(row, embeds, ids, position_ids, delta, depth)
                if first in eos or max_new_tokens <= 1:
                    done.append((tag, [first]))
                    continue
                rows[row] = _Row(tag, first, state["launched"])
                return
            rows[row] = None
            if self.cache is not None:
                self.active[row].fill_(0)

        def launch():
            if not host or len(in_flight) >= MAX_IN_FLIGHT:
                return
            if self._step_fn is None:
                # first step, or the caches grew for a longer prompt
                self._step_fn = self._get_step(depth)
            self._step_fn()
            state["launched"] += 1
            slot = state["launched"] % MAX_IN_FLIGHT
            host[slot].copy_(self.out_buf, non_blocking=True)
            events[slot].record()
            in_flight.append(state["launched"])

        def read(step_index: int):
            events[step_index % MAX_IN_FLIGHT].synchronize()
            results = host[step_index % MAX_IN_FLIGHT].tolist()
            state["steps"] += 1
            for row, seq in enumerate(rows):
                if seq is None or seq.skip >= step_index:
                    continue
                accepted = results[row][0]
                for tok in results[row][1 : accepted + 2]:
                    seq.out.append(tok)
                    if tok in eos or len(seq.out) >= max_new_tokens:
                        state["tokens"] += len(seq.out)
                        done.append((seq.tag, seq.out))
                        fill(row)
                        break

        for row in range(self.batch):
            fill(row)
        yield from done
        done.clear()
        if self.cache is None:
            return
        host.extend(torch.empty_like(self.out_buf, device="cpu", pin_memory=True) for _ in range(MAX_IN_FLIGHT))
        events.extend(torch.cuda.Event() for _ in range(MAX_IN_FLIGHT))
        # pipelined like Qwen38Generator.generate: a step is queued before the previous
        # one's result is read, so the host bookkeeping overlaps the GPU
        while any(seq is not None for seq in rows):
            launch()
            while len(in_flight) > 1:
                read(in_flight.popleft())
            yield from done
            done.clear()
        torch.cuda.current_stream().synchronize()
        self.last_stats = {"steps": state["steps"], "tokens": state["tokens"]}
