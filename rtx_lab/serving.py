"""OpenAI Chat Completions subset for deterministic single-stream benchmarks."""

import asyncio
import json
import time
import uuid
from concurrent.futures import CancelledError, ThreadPoolExecutor
from threading import Event
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from .gpu import MODEL, SUFFIX


class Options(BaseModel):
    model_config = ConfigDict(extra="forbid")
    include_usage: bool = False
    token_ids: bool = False


class Message(BaseModel):
    model_config = ConfigDict(extra="forbid")
    role: Literal["system", "user", "assistant"]
    content: str


class Completion(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model: str
    messages: list[Message] = Field(min_length=1)
    max_tokens: int = Field(default=128, ge=1, le=8192)
    temperature: Literal[0] = 0
    stream: bool = False
    stream_options: Options = Field(default_factory=Options)


def create_app(factory, enable_suffix=False):
    @asynccontextmanager
    async def lifespan(app):
        with ThreadPoolExecutor(max_workers=1) as pool:
            app.state.pool = pool
            app.state.decoder = await asyncio.get_running_loop().run_in_executor(
                pool, factory
            )
            yield

    app = FastAPI(lifespan=lifespan)
    models = [MODEL, SUFFIX] if enable_suffix else [MODEL]

    @app.exception_handler(HTTPException)
    async def api_error(request, exc):
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": {"message": str(exc.detail), "type": "invalid_request_error"}
            },
        )

    @app.exception_handler(RequestValidationError)
    async def invalid_parameters(request, exc):
        errors = exc.errors()
        message = "; ".join(f"{e['loc'][-1]}: {e['msg']}" for e in errors)
        return JSONResponse(
            status_code=400,
            content={"error": {"message": message, "type": "invalid_request_error"}},
        )

    @app.get("/v1/models")
    def list_models():
        return {
            "object": "list",
            "data": [
                {"id": m, "object": "model", "created": 0, "owned_by": "rtx-lab"}
                for m in models
            ],
        }

    @app.post("/v1/chat/completions")
    async def complete(req: Completion):
        if req.model not in models:
            raise HTTPException(404, "Unknown or disabled model")
        decoder = app.state.decoder
        try:
            prompt = decoder.prepare(
                [m.model_dump() for m in req.messages], req.max_tokens
            )
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        loop = asyncio.get_running_loop()
        common = dict(
            id="chatcmpl-" + uuid.uuid4().hex, created=int(time.time()), model=req.model
        )

        def usage(count):
            return dict(
                prompt_tokens=len(prompt),
                completion_tokens=count,
                total_tokens=len(prompt) + count,
            )

        def generate(emit):
            return decoder.generate(prompt, req.max_tokens, req.model == SUFFIX, emit)

        if not req.stream:
            pieces = []
            reason, count = await loop.run_in_executor(
                app.state.pool, generate, lambda _, s: pieces.append(s)
            )
            return dict(
                **common,
                object="chat.completion",
                usage=usage(count),
                choices=[
                    dict(
                        index=0,
                        message=dict(role="assistant", content="".join(pieces)),
                        finish_reason=reason,
                    )
                ],
            )

        async def events():
            queue = asyncio.Queue()
            disconnected = Event()

            def publish(value):
                if disconnected.is_set():
                    raise CancelledError()
                loop.call_soon_threadsafe(queue.put_nowait, value)

            def producer():
                try:
                    start = time.time()
                    result = generate(lambda token, s: publish(("token", (token, s))))
                    publish(("done", (*result, start, time.time())))
                except CancelledError:
                    return
                except Exception as exc:
                    publish(("error", str(exc)))

            def frame(choices, **extra):
                data = dict(
                    **common, object="chat.completion.chunk", choices=choices, **extra
                )
                return "data: " + json.dumps(data) + "\n\n"

            def choice(delta, finish=None):
                return [dict(index=0, delta=delta, finish_reason=finish)]

            future = loop.run_in_executor(app.state.pool, producer)
            try:
                yield frame(choice({"role": "assistant"}))
                while True:
                    kind, value = await queue.get()
                    if kind == "error":
                        yield "data: " + json.dumps(
                            {"error": {"message": value}}
                        ) + "\n\n"
                        break
                    if kind == "done":
                        reason, count, start, end = value
                        yield frame(choice({}, reason))
                        if req.stream_options.include_usage:
                            extension = (
                                {"lab_worker_window": [start, end]}
                                if req.stream_options.token_ids
                                else {}
                            )
                            yield frame([], usage=usage(count), **extension)
                        break
                    token, piece = value
                    delta = {"content": piece}
                    if req.stream_options.token_ids and token is not None:
                        delta["token_id"] = token
                    yield frame(choice(delta))
                yield "data: [DONE]\n\n"
            finally:
                disconnected.set()
                future.cancel()

        return StreamingResponse(
            events(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return app
