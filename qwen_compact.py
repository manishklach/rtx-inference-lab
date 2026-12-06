"""Continuous-batch Qwen3 decoder with packed prefill and reusable dense KV slots."""

from collections import deque
from dataclasses import dataclass
from itertools import accumulate

import torch
import torch.nn.functional as F
from flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache
from transformers import AutoModelForCausalLM
from rtx_benchmark import TokenEvent


@dataclass
class Row:
    req: object
    slot: int
    length: int
    token: int = 0
    emitted: int = 0


class CompactQwen:
    """One scheduling thread. A finished request returns its slot immediately."""

    @torch.inference_mode()
    def __init__(
        self, capacity=64, context=1280, prefill_budget=2048, fused=False, bucket_step=0, capture_fused_decode=False, fine_buckets=False, decode_splits=0, suppress_eos=False
    ):
        if min(capacity, context, prefill_budget) < 1:
            raise ValueError("Capacity, context and prefill budget must be positive")
        self.decode_splits = decode_splits
        self.indexed_prefill = False
        self.prefix_cache = None
        self.single_upload = False
        self.early_budget = 0
        self.tail_projection = False
        self.fast_store = False
        self.fuse_updates = False
        self.fused = fused
        if fused:
            import qwen_kernels

            self.kernels = qwen_kernels
        lm = (
            AutoModelForCausalLM.from_pretrained(
                "Qwen/Qwen3-0.6B",
                revision="c1899de289a04d12100db370d81485cdf75e47ca",
                dtype=torch.bfloat16,
            )
            .eval()
            .cuda()
        )
        self.core, self.head = lm.model, lm.lm_head
        self.eos = set(lm.generation_config.eos_token_id)
        self.suppressed_ids = tuple(sorted(self.eos)) if suppress_eos else ()
        self.context, self.budget = context, prefill_budget
        self.waiting, self.live = deque(), []
        self.free = list(reversed(range(capacity)))
        self.just_prefilled = False
        self.mixed = False
        c = lm.config
        self.d = c.head_dim
        self.widths = [
            n * self.d
            for n in (
                c.num_attention_heads,
                c.num_key_value_heads,
                c.num_key_value_heads,
            )
        ]
        self.cache = self.head.weight.new_zeros(
            (c.num_hidden_layers, 2, capacity, context, c.num_key_value_heads, self.d)
        )
        self.qkv, self.gate_up = [], []
        for block in self.core.layers:
            att, mlp = block.self_attn, block.mlp
            self.qkv.append(
                torch.cat(
                    [proj.weight for proj in (att.q_proj, att.k_proj, att.v_proj)]
                )
            )
            self.gate_up.append(torch.cat([mlp.gate_proj.weight, mlp.up_proj.weight]))
        buckets = {x for x in (1, 2, 4, 8, 16, 32, 64, capacity) if x <= capacity}
        if bucket_step > 0:
            buckets.update(range(bucket_step, capacity, bucket_step))
        self.standard_buckets = sorted(buckets)
        if fine_buckets:
            buckets.update(range(4, capacity, 4))
        self.fine_buckets = False
        self.graphs = self._capture_graphs(buckets)
        self.decode_fusion = False
        self.fused_graphs = {}
        if capture_fused_decode:
            self.fuse_updates = True
            self.fused_graphs = self._capture_graphs(buckets)
            self.fuse_updates = False

    def _capture_graphs(self, buckets):
        graphs = {}
        for size in sorted(buckets):
            inputs = torch.zeros((3, size), device="cuda", dtype=torch.int32)
            inputs[1] = torch.arange(size)
            self._forward(*inputs)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                output = self._forward(*inputs)
            graphs[size] = graph, inputs, output
        return graphs

    def _forward(self, ids, slots, positions, cu=None, maxlen=0, decode_count=0, history=None, verify_sequence=False):
        hidden = self.core.embed_tokens(ids)
        cos, sin = self.core.rotary_emb(hidden, positions.long()[None])
        cos, sin = cos[0, :, None], sin[0, :, None]

        def rotate(x):
            a, b = x.chunk(2, dim=-1)
            return x * cos + torch.cat((-b, a), dim=-1) * sin

        if cu is not None:
            last = cu[1:].long() - 1
            if decode_count:
                last = torch.cat((last, torch.arange(ids.numel()-decode_count, ids.numel(),
                                                     device=ids.device)))
        combine = self.fuse_updates
        for i, block in enumerate(self.core.layers):
            att = block.self_attn
            if self.fused:
                if not combine or i == 0:
                    norm = self.kernels.rms(hidden, block.input_layernorm)
                projected = F.linear(norm, self.qkv[i])
                q, k, v = self.kernels.qkv_rope(
                    projected, att, cos, sin, self.widths, self.d
                )
            else:
                parts = F.linear(block.input_layernorm(hidden), self.qkv[i]).split(
                    self.widths, -1
                )
                q, k, v = [part.reshape(ids.numel(), -1, self.d) for part in parts]
                q, k = rotate(att.q_norm(q)), rotate(att.k_norm(k))
            keys, values = self.cache[i].unbind()
            if verify_sequence:
                out = flash_attn_with_kvcache(
                    q[None], keys, values, k=k[None], v=v[None],
                    cache_seqlens=positions[:1], cache_batch_idx=slots[:1], causal=True,
                )[0]
            elif cu is None:
                out = flash_attn_with_kvcache(
                    q[:, None],
                    keys,
                    values,
                    k=k[:, None],
                    v=v[:, None],
                    cache_seqlens=positions,
                    cache_batch_idx=slots,
                    num_splits=self.decode_splits,
                )
            else:
                end = ids.numel() - decode_count
                if self.fast_store:
                    self.kernels.store_prompt_kv(keys, values, slots[:end], positions[:end], k, v)
                else:
                    keys[slots[:end], positions[:end]] = k[:end]
                    values[slots[:end], positions[:end]] = v[:end]
                if history is None:
                    att_k, att_v, key_offsets, max_keys = k[:end], v[:end], cu, maxlen
                elif self.indexed_prefill:
                    key_indices, key_offsets, max_keys = history
                    att_k = keys.flatten(0, 1).index_select(0, key_indices)
                    att_v = values.flatten(0, 1).index_select(0, key_indices)
                else:
                    key_slots, key_positions, key_offsets, max_keys = history
                    att_k = keys[key_slots, key_positions]
                    att_v = values[key_slots, key_positions]
                out = flash_attn_varlen_func(
                    q[:end], att_k, att_v, cu, key_offsets, maxlen, max_keys, causal=True
                )
                if decode_count:
                    decoded = flash_attn_with_kvcache(
                        q[end:, None], keys, values, k=k[end:, None], v=v[end:, None],
                        cache_seqlens=positions[end:], cache_batch_idx=slots[end:])
                    out = torch.cat((out, decoded[:, 0]))
            out = out.flatten(1)
            if cu is not None and self.tail_projection and i == len(self.core.layers) - 1:
                # All K/V rows are already stored. Only emitted rows reach the head.
                out, hidden = out[last], hidden[last]
            update = att.o_proj(out)
            if combine:
                hidden, norm = self.kernels.residual_rms(hidden, update, block.post_attention_layernorm)
            else:
                hidden = hidden + update
            if self.fused:
                if not combine:
                    norm = self.kernels.rms(hidden, block.post_attention_layernorm)
                intermediate = self.kernels.swiglu(F.linear(norm, self.gate_up[i]))
            else:
                g, u = F.linear(
                    block.post_attention_layernorm(hidden), self.gate_up[i]
                ).chunk(2, -1)
                intermediate = F.silu(g) * u
            update = block.mlp.down_proj(intermediate)
            if combine and i + 1 < len(self.core.layers):
                hidden, norm = self.kernels.residual_rms(hidden, update, self.core.layers[i+1].input_layernorm)
            else:
                hidden = hidden + update
        if cu is not None and not self.tail_projection:
            hidden = hidden[last]
        logits = self.head(self.core.norm(hidden))
        for token_id in self.suppressed_ids:
            logits[..., token_id] = -torch.inf
        return logits.argmax(-1)

    def add_request(self, req):
        if (
            not req.prompt_ids
            or req.max_tokens < 1
            or len(req.prompt_ids) + req.max_tokens > self.context
        ):
            raise ValueError("Request outside configured context or empty input/output")
        self.waiting.append(req)

    def has_unfinished(self):
        return bool(self.live or self.waiting)

    @torch.inference_mode()
    def step(self):
        if self.waiting and self.free and (self.mixed or not self.live or not self.just_prefilled):
            batch, lengths = [], []
            ids, slots, positions = [], [], []
            budget = self.budget
            if self.early_budget and len(self.live) <= 24:
                budget = max(budget, self.early_budget)
            cache = self.prefix_cache
            pending = {}
            restored = []
            while self.free and self.waiting:
                req = self.waiting[0]
                n = len(req.prompt_ids)
                if batch and len(ids) + n > budget:
                    break
                key = cache.key(req.prompt_ids) if cache is not None else None
                if key in pending:
                    # Finish the first producer before admitting a matching request.
                    break
                slot = self.free.pop()
                offset = cache.restore(key, self.cache[:, :, slot], n) if cache is not None else 0
                if key is not None and not offset:
                    pending[key] = slot
                restored.append(offset)
                batch.append(Row(self.waiting.popleft(), slot, n))
                lengths.append(n - offset)
                ids.extend(req.prompt_ids[offset:])
                slots.extend([slot] * (n - offset))
                positions.extend(range(offset, n))

            def gpu(x):
                return torch.tensor(x, device=self.cache.device, dtype=torch.int32)

            # Prompt tokens and live rows share projections and the MLP. The live rows
            # attend to their existing KV history and produce a token on this same step.
            history = None
            if any(restored):
                full = [r.length for r in batch]
                key_offsets = gpu([0, *accumulate(full)])
                if self.indexed_prefill:
                    indices = gpu([r.slot*self.context + pos for r in batch for pos in range(r.length)])
                    history = (indices, key_offsets, max(full))
                else:
                    history = (gpu([r.slot for r in batch for _ in range(r.length)]),
                               gpu([pos for n in full for pos in range(n)]), key_offsets, max(full))
            decoding = self.live if self.mixed else []
            if decoding:
                ids.extend(r.token for r in decoding)
                slots.extend(r.slot for r in decoding)
                positions.extend(r.length for r in decoding)
                self.live = []
                batch.extend(decoding)
            offsets = [0, *accumulate(lengths)]
            if self.single_upload:
                n = len(ids)
                packed = gpu(ids + slots + positions + offsets)
                arguments = packed.split([n, n, n, len(offsets)])
            else:
                arguments = tuple(gpu(part) for part in (ids, slots, positions, offsets))
            tokens = self._forward(
                *arguments,
                max(lengths),
                len(decoding), history,
            ).tolist()
            for key, slot in pending.items():
                cache.publish(key, self.cache[:, :, slot])
            for r in decoding:
                r.length += 1
            self.just_prefilled = True
        elif self.live:
            batch, self.live = self.live, []
            graphs = self.fused_graphs if self.decode_fusion else self.graphs
            buckets = graphs if self.fine_buckets else self.standard_buckets
            size = next(n for n in buckets if n >= len(batch))
            graph, inputs, output = graphs[size]
            pad = size - len(batch)
            # Padding lanes write to distinct free slots so live histories remain intact.
            data = [
                [r.token for r in batch] + [0] * pad,
                [r.slot for r in batch] + self.free[:pad],
                [r.length for r in batch] + [0] * pad,
            ]
            inputs.copy_(torch.tensor(data, dtype=torch.int32))
            graph.replay()
            tokens = output[: len(batch)].tolist()
            for r in batch:
                r.length += 1
            self.just_prefilled = False
        else:
            return []
        events = []
        for row, token in zip(batch, tokens, strict=True):
            row.emitted += 1
            row.token = token
            done = token in self.eos or row.emitted == row.req.max_tokens
            events.append(TokenEvent(row.req.req_id, token, done))
            if done:
                self.free.append(row.slot)
            else:
                self.live.append(row)
        return events
