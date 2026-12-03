"""Mock OpenAI-compatible server for verifying harness request formation locally, so adapter changes
can be checked on a laptop before they spend GPU time. Nothing on the measurement path imports this
module and no results file is ever produced against it. Two behaviours are deliberately hostile
because a friendly mock hides bugs: a request carrying no output cap gets roughly 2,000 completion
tokens, mimicking a real model generating to EOS so a cap-propagation bug shows up locally as a
conspicuously wrong output_per_request, and MOCK_FAIL_EVERY=N returns HTTP 500 for every Nth
request per worker, deterministically rather than randomly, so a check can break a run on purpose
and prove the success-floor exclusion fires. Both /v1/chat/completions and /v1/completions are
served, mirroring the two BENCH_ENDPOINT values a protocol can pin, and usage figures are real word
counts so TOKEN_SHAPE parsing sees plausible server-side accounting.

Knobs, all read from the environment, each defaulting to the plain single-server behaviour:

- MOCK_PORT (default 8199) and MOCK_HOST (default 127.0.0.1) set the listening address.
- MOCK_REQUEST_S (default 0.05) is the fixed service time each request sleeps before answering.
- MOCK_MAX_SEQS (default 0, no cap) admits at most that many requests at once, like vLLM's
  --max-num-seqs; the rest wait for a slot. A slot is held for the whole request, stream included.
- GET /metrics serves vllm:generation_tokens_total and vllm:request_success_total by
  finished_reason, with engine and model_name labels and the matching _created series. Only
  successful responses count; an injected failure adds nothing.
- MOCK_PROXY_BACKENDS=host:port,... runs a TCP proxy instead of a server. It picks one backend per
  accepted connection with random.Random(MOCK_PROXY_SEED) (default seed 0) and pipes bytes both
  ways, which reproduces kube-proxy's iptables routing of a ClusterIP Service on a laptop."""
import asyncio
import contextlib
import itertools
import json
import os
import random
import time

from aiohttp import web

MODEL_ID = os.environ.get("MOCK_MODEL_ID", "mock-model")
PORT = int(os.environ.get("MOCK_PORT", "8199"))
HOST = os.environ.get("MOCK_HOST", "127.0.0.1")
FAIL_EVERY = int(os.environ.get("MOCK_FAIL_EVERY", "0"))
REQUEST_S = float(os.environ.get("MOCK_REQUEST_S", "0.05"))
MAX_SEQS = int(os.environ.get("MOCK_MAX_SEQS", "0"))
PROXY_BACKENDS = os.environ.get("MOCK_PROXY_BACKENDS", "")
PROXY_SEED = int(os.environ.get("MOCK_PROXY_SEED", "0"))

# Long enough that an uncapped request yields far more tokens than any profile's output budget.
COMPLETION = "The answer, considered carefully, is that it depends on the workload. " * 182

FINISHED_REASONS = ("length", "stop", "abort")
ADMISSION = web.AppKey("admission", contextlib.AbstractAsyncContextManager)

_request_counter = itertools.count(1)
_created = time.time()
_generation_tokens = 0
_request_success = dict.fromkeys(FINISHED_REASONS, 0)


def _completion_tokens(body: dict) -> int:
    """Resolve the effective output length the way a real server would.

    vLLM honors `max_completion_tokens` (current OpenAI name) and `max_tokens`
    (legacy name); absence of both means generate to EOS — here, the full canned
    completion.
    """
    cap = body.get("max_completion_tokens", body.get("max_tokens"))
    words = COMPLETION.split()
    return min(int(cap), len(words)) if cap else len(words)


def _should_fail() -> bool:
    """True on every FAIL_EVERY-th request when failure injection is enabled."""
    return FAIL_EVERY > 0 and next(_request_counter) % FAIL_EVERY == 0


def _count_success(ctok: int, finished_reason: str = "length") -> None:
    """Add one finished request and its completion tokens to the /metrics counters."""
    global _generation_tokens
    _generation_tokens += ctok
    _request_success[finished_reason] += 1


def _metric_lines(name: str, help_text: str, samples: list[tuple[str, float]]) -> list[str]:
    """One counter in Prometheus text format: HELP, TYPE, each sample, then its _created series."""
    lines = [f"# HELP {name}_total {help_text}", f"# TYPE {name}_total counter"]
    lines += [f"{name}_total{{{labels}}} {float(value)}" for labels, value in samples]
    lines += [f"{name}_created{{{labels}}} {_created}" for labels, _ in samples]
    return lines


def metrics_text() -> str:
    """Render the two vLLM counters the per-pod accounting reads."""
    base = f'engine="0",model_name={json.dumps(MODEL_ID)}'
    lines = _metric_lines("vllm:generation_tokens", "Number of generation tokens processed.",
                          [(base, _generation_tokens)])
    lines += _metric_lines("vllm:request_success", "Count of successfully processed requests.",
                           [(f'{base},finished_reason="{reason}"', _request_success[reason])
                            for reason in FINISHED_REASONS])
    return "\n".join(lines) + "\n"


async def metrics(_request):
    return web.Response(text=metrics_text(), content_type="text/plain", charset="utf-8")


async def models(_request):
    return web.json_response({"object": "list", "data": [
        {"id": MODEL_ID, "object": "model", "created": 0, "owned_by": "mock"}]})


async def _stream_chat(request, body: dict, ptok: int, ctok: int) -> web.StreamResponse:
    """SSE streaming response, shaped like vLLM's: delta chunks, then a final chunk
    carrying usage, then [DONE]. Exists so streaming harness modes (trace replay) have
    wire-level coverage locally instead of meeting their first real stream in-cluster.
    """
    response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
    await response.prepare(request)
    words = COMPLETION.split()[:ctok]
    base = {"id": "chatcmpl-mock", "object": "chat.completion.chunk",
            "created": int(time.time()), "model": body.get("model", MODEL_ID)}
    for start in range(0, len(words), 8):  # a few tokens per chunk, like a real server
        chunk = dict(base, choices=[{"index": 0, "finish_reason": None,
                     "delta": {"content": " ".join(words[start:start + 8]) + " "}}])
        await response.write(f"data: {json.dumps(chunk)}\n\n".encode())
        await asyncio.sleep(0.002)
    final = dict(base,
                 choices=[{"index": 0, "delta": {}, "finish_reason": "length"}],
                 usage={"prompt_tokens": ptok, "completion_tokens": ctok,
                        "total_tokens": ptok + ctok})
    await response.write(f"data: {json.dumps(final)}\n\ndata: [DONE]\n\n".encode())
    await response.write_eof()
    return response


async def chat(request):
    body = await request.json()
    if _should_fail():
        return web.json_response({"error": "injected failure (MOCK_FAIL_EVERY)"},
                                 status=500)
    async with request.app[ADMISSION]:
        await asyncio.sleep(REQUEST_S)
        prompt = " ".join(str(m.get("content", "")) for m in body.get("messages", []))
        ptok = max(1, len(prompt.split()))
        ctok = _completion_tokens(body)
        if body.get("stream"):
            response = await _stream_chat(request, body, ptok, ctok)
        else:
            response = web.json_response({
                "id": "chatcmpl-mock", "object": "chat.completion", "created": int(time.time()),
                "model": body.get("model", MODEL_ID),
                "choices": [{"index": 0, "message": {"role": "assistant",
                             "content": " ".join(COMPLETION.split()[:ctok])},
                             "finish_reason": "length"}],
                "usage": {"prompt_tokens": ptok, "completion_tokens": ctok,
                          "total_tokens": ptok + ctok},
            })
    _count_success(ctok)
    return response


async def completions(request):
    body = await request.json()
    if _should_fail():
        return web.json_response({"error": "injected failure (MOCK_FAIL_EVERY)"},
                                 status=500)
    async with request.app[ADMISSION]:
        await asyncio.sleep(REQUEST_S)
    ptok = max(1, len(str(body.get("prompt", "")).split()))
    ctok = _completion_tokens(body)
    _count_success(ctok)
    return web.json_response({
        "id": "cmpl-mock", "object": "text_completion", "created": int(time.time()),
        "model": body.get("model", MODEL_ID),
        "choices": [{"index": 0, "text": " ".join(COMPLETION.split()[:ctok]),
                     "finish_reason": "length"}],
        "usage": {"prompt_tokens": ptok, "completion_tokens": ctok,
                  "total_tokens": ptok + ctok},
    })


async def _create_admission(app: web.Application) -> None:
    """Create the MOCK_MAX_SEQS admission slots on the running loop; 0 means no cap."""
    app[ADMISSION] = contextlib.nullcontext() if MAX_SEQS == 0 else asyncio.Semaphore(MAX_SEQS)


def build_app() -> web.Application:
    """Assemble the route table; separated from run for in-process test use."""
    app = web.Application()
    app.on_startup.append(_create_admission)
    app.router.add_get("/v1/models", models)
    app.router.add_get("/metrics", metrics)
    app.router.add_post("/v1/chat/completions", chat)
    app.router.add_post("/v1/completions", completions)
    return app


def parse_backends(csv: str) -> list[tuple[str, int]]:
    """Split MOCK_PROXY_BACKENDS into (host, port) pairs; a malformed entry raises ValueError."""
    backends = []
    for entry in csv.split(","):
        host, sep, port = entry.strip().rpartition(":")
        if not sep or not host:
            raise ValueError(f"MOCK_PROXY_BACKENDS entry {entry!r} is not host:port")
        backends.append((host, int(port)))
    return backends


async def _pipe(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    """Copy bytes from reader to writer until EOF, then close the writer."""
    try:
        while data := await reader.read(65536):
            writer.write(data)
            await writer.drain()
    finally:
        writer.close()


async def _open_backend(host: str, port: int):
    """Connect to one backend, or return None when it refuses."""
    try:
        return await asyncio.open_connection(host, port)
    except OSError:
        return None


async def _proxy_connection(client_reader, client_writer, backends, rng: random.Random) -> None:
    """Route one accepted connection to one randomly chosen backend for its whole life."""
    host, port = rng.choice(backends)
    backend = await _open_backend(host, port)
    if backend is None:
        client_writer.close()
        return
    backend_reader, backend_writer = backend
    await asyncio.gather(_pipe(client_reader, backend_writer),
                         _pipe(backend_reader, client_writer), return_exceptions=True)


async def run_proxy(backends: list[tuple[str, int]]) -> None:
    """Serve the TCP proxy on MOCK_HOST:MOCK_PORT until the process is stopped."""
    rng = random.Random(PROXY_SEED)
    server = await asyncio.start_server(
        lambda r, w: _proxy_connection(r, w, backends, rng), HOST, PORT)
    async with server:
        await server.serve_forever()


if __name__ == "__main__":
    if PROXY_BACKENDS:
        asyncio.run(run_proxy(parse_backends(PROXY_BACKENDS)))
    else:
        web.run_app(build_app(), host=HOST, port=PORT, print=None)
