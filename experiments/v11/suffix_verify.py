"""Single-stream suffix drafting with batched, causal verification by the target."""
import torch


class SuffixVerifier:
    def __init__(self, engine, width=4, suffix=5, start=6800):
        self.engine = engine
        self.width = width
        self.suffix = suffix
        self.start = start
        self.data = torch.zeros((3, width), dtype=torch.int32, device="cuda")
        self.data[2] = torch.arange(width)
        self.graph = torch.cuda.CUDAGraph()
        def forward():
            return engine._forward(*self.data, verify_sequence=True)
        forward()
        with torch.cuda.graph(self.graph):
            self.output = forward()

    def begin(self):
        self.index = {}
        self.indexed = 0
        self.calls = 0
        self.accepted = 0

    @torch.inference_mode()
    def advance(self, tokens):
        n = len(tokens)
        if n < self.start or not self.engine.live:
            return []
        row, = self.engine.live
        if row.req.max_tokens - row.emitted < self.width or row.length + self.width > self.engine.context:
            return []
        while self.indexed < n:
            end = self.indexed
            if end >= self.suffix:
                self.index[tuple(tokens[end-self.suffix:end])] = end
            self.indexed += 1
        prev = self.index.get(tuple(tokens[-self.suffix:]))
        if prev is None or prev + self.width - 1 > n:
            return []
        draft = tokens[prev:prev+self.width-1]
        data = [[row.token, *draft], [row.slot]*self.width,
                list(range(row.length, row.length+self.width))]
        self.data.copy_(torch.tensor(data, dtype=torch.int32))
        self.graph.replay()
        predictions = self.output.tolist()
        self.calls += 1
        committed = []
        for i, token in enumerate(predictions):
            committed.append(token)
            row.length += 1
            row.emitted += 1
            row.token = token
            if token in self.engine.eos or row.emitted == row.req.max_tokens:
                self.engine.live.clear()
                self.engine.free.append(row.slot)
                break
            if i < len(draft) and token != draft[i]:
                break
        self.accepted += len(committed)
        return committed
