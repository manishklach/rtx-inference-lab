import json
import unittest

from fastapi.testclient import TestClient

from rtx_lab.gpu import MODEL, SUFFIX
from rtx_lab.replay import replay
from rtx_lab.serving import create_app


class FixtureDecoder:
    def prepare(self, messages, limit):
        if limit > 1000:
            raise ValueError("context limit")
        return [1, 2]

    def generate(self, prompt, limit, use_suffix, emit):
        emit(3, "hello")
        emit(4, " world")
        return "stop", 3


class PackagedLabTests(unittest.TestCase):
    def test_failed_decode_releases_single_slot(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from rtx_lab.gpu import Decoder

        decoder = Decoder.__new__(Decoder)
        decoder.engine = SimpleNamespace(
            waiting=[1], live=[2], free=[], just_prefilled=True
        )
        decoder._generate = Mock(side_effect=RuntimeError("interrupted"))
        with self.assertRaises(RuntimeError):
            decoder.generate([], 8, False, None)
        self.assertEqual(decoder.engine.free, [0])
        self.assertFalse(
            decoder.engine.waiting
            or decoder.engine.live
            or decoder.engine.just_prefilled
        )

    def test_power_window_interpolation(self):
        import numpy as np
        from rtx_lab.energy import energy

        samples = np.array([[10.0, 11.0, 12.0], [100.0, 200.0, 300.0]])
        self.assertEqual(energy(samples, 10.5, 11.5), 200.0)
        with self.assertRaises(ValueError):
            energy(samples, 9.0, 11.0)

    def test_archived_pairs(self):
        result = replay()
        self.assertEqual(
            (result["pairs"], result["exact_pairs"], result["joint_passes"]), (4, 4, 1)
        )
        self.assertEqual(round(result["control"]["last_1000_tps"], 1), 242.0)
        self.assertEqual(round(result["candidate"]["last_1000_tps"], 1), 646.4)

    def test_chat_stream_and_model_selection(self):
        payload = dict(model=MODEL, messages=[{"role": "user", "content": "hi"}])
        with TestClient(create_app(FixtureDecoder)) as client:
            self.assertEqual(
                [x["id"] for x in client.get("/v1/models").json()["data"]], [MODEL]
            )
            result = client.post("/v1/chat/completions", json=payload).json()
            self.assertEqual(result["choices"][0]["message"]["content"], "hello world")
            self.assertEqual(result["usage"]["total_tokens"], 5)
            self.assertEqual(
                client.post(
                    "/v1/chat/completions", json=dict(payload, model=SUFFIX)
                ).status_code,
                404,
            )
            self.assertEqual(
                client.post(
                    "/v1/chat/completions", json=dict(payload, max_tokens=2000)
                ).status_code,
                400,
            )
            stream = client.post(
                "/v1/chat/completions",
                json=dict(
                    payload,
                    stream=True,
                    stream_options={"include_usage": True, "token_ids": True},
                ),
            )
            frames = [
                line[6:]
                for line in stream.text.splitlines()
                if line.startswith("data: ")
            ]
            self.assertEqual(frames.pop(), "[DONE]")
            chunks = [json.loads(x) for x in frames]
            self.assertEqual(chunks[-1]["usage"], result["usage"])
            self.assertEqual(
                [
                    c["choices"][0]["delta"]["token_id"]
                    for c in chunks
                    if c["choices"] and "token_id" in c["choices"][0]["delta"]
                ],
                [3, 4],
            )
            self.assertEqual(chunks[-2]["choices"][0]["finish_reason"], "stop")
