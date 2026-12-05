"""Prefix lookup, private KV isolation, and suffix-prefill equivalence on CPU."""
import sys
import types
import unittest
from collections import deque
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn.functional import scaled_dot_product_attention
from transformers import Qwen3Config, Qwen3ForCausalLM

from prefix_cache import PrefixCache

ROOT = Path(__file__).resolve().parents[1]
with patch.dict(sys.modules), patch.object(sys, "path", [str(ROOT / "huang-reference"), *sys.path]):
    sys.modules.pop("bench", None)
    from bench.datasets import shared_prefix_dataset
    from bench.types import Request
    flash = types.ModuleType("flash_attn")
    def reference(q, k, v, cq, ck, mq, mk, causal):
        outputs = []
        for a,b,c,d in zip(cq[:-1],cq[1:],ck[:-1],ck[1:]):
            query, keys, values = (x.transpose(0,1) for x in (q[a:b], k[c:d], v[c:d]))
            mask = torch.ones((b-a,d-c), dtype=torch.bool).tril(int((d-c)-(b-a)))
            outputs.append(scaled_dot_product_attention(query,keys,values,attn_mask=mask).transpose(0,1))
        return torch.cat(outputs)
    flash.flash_attn_varlen_func = reference
    def cached(q, keys, values, k, v, cache_seqlens, cache_batch_idx):
        keys[cache_batch_idx,cache_seqlens] = k[:,0]
        values[cache_batch_idx,cache_seqlens] = v[:,0]
        out = []
        for i,(slot,pos) in enumerate(zip(cache_batch_idx,cache_seqlens)):
            key, val = (t[slot,:pos+1].transpose(0,1) for t in (keys,values))
            out.append(scaled_dot_product_attention(q[i].transpose(0,1),key,val).transpose(0,1))
        return torch.stack(out)
    flash.flash_attn_with_kvcache = cached
    with patch.dict(sys.modules, flash_attn=flash):
        from qwen_compact import CompactQwen


class PrefixTests(unittest.TestCase):
    def test_private_snapshot_and_eviction(self):
        c = PrefixCache(2, 1)
        src = torch.arange(12).reshape(1,2,3,2)
        key = c.key([7,8,9])
        self.assertIsNone(c.key([7,8]))
        c.publish(key,src)
        original = src.clone()
        src.zero_()
        self.assertEqual(c.restore(key,src,3),2)
        torch.testing.assert_close(src[:,:,:2], original[:,:,:2])
        self.assertTrue((src[:,:,2]==0).all())
        c.publish(c.key([7,9,8]),src)
        self.assertEqual(c.restore(key,src,3),0)
        self.assertEqual(c.stats()["evictions"],1)

    @torch.inference_mode()
    def test_full_shared_burst(self):
        torch.manual_seed(19)
        old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, old_threads)
        rows = shared_prefix_dataset(100,384,128,128,0.8,0)
        cfg = Qwen3Config(vocab_size=151936,hidden_size=16,intermediate_size=32,
            num_hidden_layers=2,num_attention_heads=2,num_key_value_heads=2,head_dim=8)
        lm = Qwen3ForCausalLM(cfg).eval()
        e = CompactQwen.__new__(CompactQwen)
        e.core,e.head,e.d = lm.model,lm.lm_head,8
        e.widths = [16,16,16]
        e.qkv = [torch.cat([a.weight for a in (b.self_attn.q_proj,b.self_attn.k_proj,
                 b.self_attn.v_proj)]) for b in e.core.layers]
        e.gate_up = [torch.cat([b.mlp.gate_proj.weight,b.mlp.up_proj.weight]) for b in e.core.layers]
        e.context,e.budget = 800,4096
        e.fused=e.tail_projection=e.fast_store=e.fuse_updates=False
        e.mixed=e.single_upload=True
        e.early_budget=0
        e.eos=set()
        # Replay the real pure-decode forward on CPU in place of a CUDA graph.
        e.standard_buckets=[16]
        e.fine_buckets=e.decode_fusion=False
        inputs=torch.zeros(3,16,dtype=torch.int32)
        output=torch.zeros(16,dtype=torch.long)
        e.graphs={16:(types.SimpleNamespace(replay=lambda: output.copy_(e._forward(*inputs))), inputs, output)}
        results=[]
        for mode in ('off','cold','warm'):
            e.free,e.waiting,e.live = list(range(16)),deque(),[]
            e.cache=torch.zeros(2,2,16,800,2,8)
            e.just_prefilled=False
            e.prefix_cache=PrefixCache() if mode != 'off' else None
            if mode == 'warm':
                e.add_request(Request(0,rows[0].prompt_ids[:384]+[42,43],1))
                e.step()
                e.prefix_cache.reset_counts()
            for row in rows:
                e.add_request(Request(row.req_id,row.prompt_ids,3))
            by_id={}
            while e.has_unfinished():
                for event in e.step():
                    by_id.setdefault(event.req_id,[]).append(event.token_id)
            results.append(by_id)
            if e.prefix_cache is not None:
                hits = 99 if mode == 'cold' else 100
                self.assertEqual((e.prefix_cache.requests,e.prefix_cache.hits,e.prefix_cache.reused,
                                  e.prefix_cache.prompt_tokens),(100,hits,384*hits,51443))
        self.assertEqual(results[0],results[1])
        self.assertEqual(len(results[1]),100)
        self.assertEqual(results[0],results[2])
        self.assertTrue(all(len(ids)==3 for ids in results[0].values()))
