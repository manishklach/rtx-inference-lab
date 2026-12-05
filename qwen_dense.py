"""Qwen3 port of the dense, statically batched decoder from bench.py."""
from collections import deque
import torch
from torch.nn.functional import scaled_dot_product_attention
from transformers import AutoModelForCausalLM
from rtx_benchmark import TokenEvent


class DenseQwen:
    def __init__(self):
        self.lm = AutoModelForCausalLM.from_pretrained(
            "Qwen/Qwen3-0.6B", revision="c1899de289a04d12100db370d81485cdf75e47ca",
            dtype=torch.bfloat16).eval().cuda()
        self.core = self.lm.model
        self.stop = set(self.lm.generation_config.eos_token_id)
        self.queue = deque()
        self.rows = []
        self.batch = 32

    def add_request(self, request):
        self.queue.append(request)

    def has_unfinished(self):
        return bool(self.rows or self.queue)

    @torch.inference_mode()
    def forward(self, ids, positions, mask, offset):
        hidden = self.core.embed_tokens(ids)
        cos, sin = self.core.rotary_emb(hidden, positions)
        def rotate(tensor):
            left, right = tensor.chunk(2, dim=-1)
            return tensor * cos[:, None] + torch.cat((-right, left), -1) * sin[:, None]
        for i, block in enumerate(self.core.layers):
            att = block.self_attn
            norm = block.input_layernorm(hidden)
            shape = (*ids.shape, -1, att.head_dim)
            q = rotate(att.q_norm(att.q_proj(norm).view(shape)).transpose(1, 2))
            k = rotate(att.k_norm(att.k_proj(norm).view(shape)).transpose(1, 2))
            v = att.v_proj(norm).view(shape).transpose(1, 2)
            keys, values = self.cache[i]
            end = offset + ids.size(1)
            keys[:, :, offset:end].copy_(k)
            values[:, :, offset:end].copy_(v)
            out = scaled_dot_product_attention(q, keys[:, :, :end], values[:, :, :end],
                                                attn_mask=mask, enable_gqa=True)
            hidden = hidden + att.o_proj(out.transpose(1, 2).reshape(*ids.shape, -1))
            hidden = hidden + block.mlp(block.post_attention_layernorm(hidden))
        return self.lm.lm_head(self.core.norm(hidden[:, -1])).argmax(-1)

    @torch.inference_mode()
    def step(self):
        if not self.rows:
            self.rows = [self.queue.popleft() for _ in range(min(self.batch, len(self.queue)))]
            self.active = set(range(len(self.rows)))
            self.step_count = 0
            lengths = [len(r.prompt_ids) for r in self.rows]
            width = max(lengths)
            self.padding = torch.tensor([width - n for n in lengths], device="cuda")
            ids = torch.tensor([[0] * (width - n) + r.prompt_ids
                                for n, r in zip(lengths, self.rows)], device="cuda")
            ar = torch.arange(width, device="cuda")
            positions = (ar - self.padding[:, None]).clamp_min(0)
            visible = ar[None, :] >= self.padding[:, None]
            mask = visible[:, None, None, :] & (ar[:, None] >= ar)[None, None]
            cfg = self.lm.config
            self.cache = self.core.embed_tokens.weight.new_empty(
                (cfg.num_hidden_layers, 2, len(lengths), cfg.num_key_value_heads,
                 width + max(r.max_tokens for r in self.rows), cfg.head_dim))
            self.offset = 0
        else:
            ids = self.tokens[:, None]
            positions = (self.offset - self.padding)[:, None]
            mask = (torch.arange(self.offset + 1, device="cuda") >=
                    self.padding[:, None])[:, None, None, :]
        self.tokens = self.forward(ids, positions, mask, self.offset)
        self.offset += ids.size(1)
        self.step_count += 1
        values = self.tokens.tolist()
        events = []
        for row in sorted(self.active):
            req = self.rows[row]
            done = self.step_count == req.max_tokens or values[row] in self.stop
            events.append(TokenEvent(req.req_id, values[row], done))
            if done:
                self.active.remove(row)
        if not self.active:
            self.rows = []
            self.cache = None
        return events
