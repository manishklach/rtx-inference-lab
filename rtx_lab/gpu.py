"""One serial GPU worker with the same Qwen prefill and decode settings as v0.11."""

MODEL = "Qwen/Qwen3-0.6B"
SUFFIX = MODEL + "-suffix"
REV = "c1899de289a04d12100db370d81485cdf75e47ca"


class Decoder:
    def __init__(self, enable_suffix):
        import torch
        from transformers import AutoTokenizer
        from qwen_compact import CompactQwen
        from experiments.v11.suffix_verify import SuffixVerifier

        self.tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REV)
        self.engine = CompactQwen(
            capacity=1, context=10240, prefill_budget=10240, fused=True
        )
        self.engine.single_upload = self.engine.fast_store = True
        self.engine.fuse_updates = self.engine.tail_projection = True
        with torch.inference_mode():
            self.verifier = SuffixVerifier(self.engine) if enable_suffix else None
        self.generate(
            self.prepare(
                [{"role": "user", "content": "Write a greeting in one sentence."}], 8
            ),
            8,
            False,
            lambda *_: None,
        )

    def prepare(self, messages, limit):
        ids = self.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, enable_thinking=False
        )
        ids = list(getattr(ids, "input_ids", ids))
        if not ids or len(ids) + limit > self.engine.context:
            raise ValueError("Input and output exceed the 10,240-token context")
        return ids

    def generate(self, prompt, limit, use_suffix, emit):
        try:
            return self._generate(prompt, limit, use_suffix, emit)
        except BaseException:
            # A failed request may still own the only KV slot. The next prefill
            # overwrites it and masks positions beyond the new prompt length.
            self.engine.waiting.clear()
            self.engine.live.clear()
            self.engine.free[:] = [0]
            self.engine.just_prefilled = False
            raise

    def _generate(self, prompt, limit, use_suffix, emit):
        from tokenizers.decoders import DecodeStream
        from rtx_benchmark import Request

        stream = DecodeStream(skip_special_tokens=True)
        tokens = []
        pieces = []
        reason = "length"
        self.engine.add_request(Request(0, prompt, limit))
        verifier = self.verifier if use_suffix else None
        if verifier:
            verifier.begin()
        count = 0
        while self.engine.has_unfinished():
            group = verifier.advance(tokens) if verifier else []
            if not group:
                group = [e.token_id for e in self.engine.step()]
            for token in group:
                count += 1
                if token in self.engine.eos:
                    reason = "stop"
                    continue
                tokens.append(token)
                piece = stream.step(self.tokenizer.backend_tokenizer, token) or ""
                pieces.append(piece)
                emit(token, piece)
        full = self.tokenizer.decode(
            tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        prefix = "".join(pieces)
        if not full.startswith(prefix):
            raise RuntimeError("Incremental detokenization disagrees with final text")
        if len(full) > len(prefix):
            emit(None, full[len(prefix) :])
        return reason, count
