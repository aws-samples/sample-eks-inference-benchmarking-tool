"""Mock OpenAI-compatible vLLM server for testing the benchmark harness on a laptop, with no GPU.
Nothing on the measurement path imports it. It serves /v1/chat/completions, with streaming,
/v1/completions, /v1/models and /metrics, and reports usage as real word counts. Two behaviours
are hostile on purpose: a request with no output cap returns about 2,000 completion tokens, so a
lost max_tokens shows up as a wrong output_per_request, and MOCK_FAIL_EVERY=N returns HTTP 500 on
every Nth request, so a check can prove the success-floor exclusion fires. Chat content may be a
list of text and image_url parts: text parts count as words, and each PNG data URI adds
round(height/32) * round(width/32) + 2 image tokens, 194 for 512x384, while any other image URL is
refused with HTTP 400. /metrics exposes vllm:generation_tokens_total and
vllm:request_success_total and counts successful requests only, plus mock:image_requests_total and
mock:distinct_images_total once an image request has arrived.

Environment knobs, each defaulting to one plain server: MOCK_HOST and MOCK_PORT (127.0.0.1:8199)
set the address, MOCK_MODEL_ID names the model, MOCK_REQUEST_S (0.05) is each request's service
time, and MOCK_MAX_SEQS (0, no cap) admits that many requests at once, like vLLM's --max-num-seqs.
MOCK_IMAGE_LIMIT=N refuses a request carrying more than N images with HTTP 400 in vLLM's error
shape, so N=0 stands in for --language-model-only, and MOCK_DROP_IMAGES=K counts no image tokens
after the first K image requests, so K=0 drops every image the way a server ignoring them would.
MOCK_MAX_MODEL_LEN=N adds max_model_len N to the /v1/models card, which otherwise carries none.
MOCK_PROXY_BACKENDS=host:port,... runs a TCP proxy instead of a server: each new connection goes
to one backend picked by random.Random(MOCK_PROXY_SEED) for its whole life, the way kube-proxy's
iptables mode routes a ClusterIP Service."""
import asyncio
import base64
import binascii
import contextlib
import hashlib
import itertools
import json
import random
import struct
import time
import zlib

from aiohttp import web

import config

MODEL_ID = config.MOCK_MODEL_ID
PORT = config.MOCK_PORT
HOST = config.MOCK_HOST
FAIL_EVERY = config.MOCK_FAIL_EVERY
REQUEST_S = config.MOCK_REQUEST_S
MAX_SEQS = config.MOCK_MAX_SEQS
PROXY_BACKENDS = config.MOCK_PROXY_BACKENDS
PROXY_SEED = config.MOCK_PROXY_SEED
IMAGE_LIMIT = config.MOCK_IMAGE_LIMIT
DROP_IMAGES = config.MOCK_DROP_IMAGES
MAX_MODEL_LEN = config.MOCK_MAX_MODEL_LEN

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
# One image token per 32x32 pixel block, plus the vision start and end markers.
IMAGE_BLOCK = 32
IMAGE_MARKERS = 2

# Long enough that an uncapped request yields far more tokens than any profile's output budget.
COMPLETION = "The answer, considered carefully, is that it depends on the workload. " * 182

FINISHED_REASONS = ("length", "stop", "abort")
ADMISSION = web.AppKey("admission", contextlib.AbstractAsyncContextManager)

_request_counter = itertools.count(1)
_created = time.time()
_generation_tokens = 0
_request_success = dict.fromkeys(FINISHED_REASONS, 0)
_image_requests = 0
_image_digests: set[str] = set()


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
    """Render the two vLLM counters the per-pod accounting reads, then any image counters."""
    base = f'engine="0",model_name={json.dumps(MODEL_ID)}'
    lines = _metric_lines("vllm:generation_tokens", "Number of generation tokens processed.",
                          [(base, _generation_tokens)])
    lines += _metric_lines("vllm:request_success", "Count of successfully processed requests.",
                           [(f'{base},finished_reason="{reason}"', _request_success[reason])
                            for reason in FINISHED_REASONS])
    if _image_requests:
        lines += _metric_lines("mock:image_requests", "Accepted requests carrying an image.",
                               [(base, _image_requests)])
        lines += _metric_lines("mock:distinct_images", "Distinct images by decompressed pixels.",
                               [(base, len(_image_digests))])
    return "\n".join(lines) + "\n"


def _message_words(message: dict) -> str:
    """A message's countable text: string content as is, or a list content's text parts joined."""
    content = message.get("content", "")
    if isinstance(content, list):
        return " ".join(str(part.get("text", "")) for part in content
                        if isinstance(part, dict) and part.get("type") == "text")
    return str(content)


def _image_urls(messages: list) -> list[str]:
    """The URL of every image_url part across the messages."""
    return [str((part.get("image_url") or {}).get("url", ""))
            for message in messages if isinstance(message.get("content"), list)
            for part in message["content"]
            if isinstance(part, dict) and part.get("type") == "image_url"]


def _png(url: str) -> tuple[bytes, str]:
    """Decode a PNG data URI, returning (bytes, "") or (b"", why it was refused)."""
    if not url.startswith("data:"):
        return b"", f"only data: image URLs are accepted, got {url[:40]!r}"
    try:
        png = base64.b64decode(url.partition(",")[2], validate=True)
    except binascii.Error:
        return b"", "image data URI is not valid base64"
    if len(png) < 24 or png[:8] != PNG_SIGNATURE or png[12:16] != b"IHDR":
        return b"", "image data URI does not hold a PNG"
    return png, ""


def _scanlines(png: bytes) -> tuple[bytes, str]:
    """Decompress a PNG's IDAT data, returning (scanlines, "") or (b"", why it failed)."""
    data, at = [], len(PNG_SIGNATURE)
    while at + 8 <= len(png):
        length, kind = struct.unpack(">I4s", png[at:at + 8])
        if kind == b"IDAT":
            data.append(png[at + 8:at + 8 + length])
        at += 12 + length
    try:
        return zlib.decompress(b"".join(data)), ""
    except zlib.error:
        return b"", "image PNG data does not decompress"


def _image_tokens(url: str) -> tuple[int, str, str]:
    """(image tokens, sha256 of its scanlines, "") for one image, or (0, "", why it was refused)."""
    png, reason = _png(url)
    scanlines, reason = _scanlines(png) if png else (b"", reason)
    if reason:
        return 0, "", reason
    width, height = struct.unpack(">II", png[16:24])
    tokens = round(height / IMAGE_BLOCK) * round(width / IMAGE_BLOCK) + IMAGE_MARKERS
    return tokens, hashlib.sha256(scanlines).hexdigest(), ""


def _count_images(digests: list[str]) -> bool:
    """Count one accepted image request and its images; True when MOCK_DROP_IMAGES drops them."""
    global _image_requests
    _image_requests += 1
    _image_digests.update(digests)
    return DROP_IMAGES is not None and _image_requests > DROP_IMAGES


def _prompt_tokens(messages: list) -> tuple[int, str]:
    """(prompt tokens, "") for a chat request, or (0, why it was refused)."""
    words = max(1, len(" ".join(_message_words(m) for m in messages).split()))
    urls = _image_urls(messages)
    if not urls:
        return words, ""
    if IMAGE_LIMIT is not None and len(urls) > IMAGE_LIMIT:
        return 0, (f"At most {IMAGE_LIMIT} image(s) may be provided in one prompt; "
                   f"this request has {len(urls)} (MOCK_IMAGE_LIMIT)")
    images = [_image_tokens(url) for url in urls]
    reasons = [reason for _, _, reason in images if reason]
    if reasons:
        return 0, reasons[0]
    dropped = _count_images([digest for _, digest, _ in images])
    return words + (0 if dropped else sum(tokens for tokens, _, _ in images)), ""


def _rejection(reason: str) -> web.Response:
    """HTTP 400 in vLLM's error shape, counted as no success."""
    return web.json_response({"error": {"message": reason, "type": "BadRequestError",
                                        "code": 400}}, status=400)


async def metrics(_request):
    return web.Response(text=metrics_text(), content_type="text/plain", charset="utf-8")


async def models(_request):
    card = {"id": MODEL_ID, "object": "model", "created": 0, "owned_by": "mock"}
    if MAX_MODEL_LEN is not None:
        card["max_model_len"] = MAX_MODEL_LEN
    return web.json_response({"object": "list", "data": [card]})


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
    ptok, reason = _prompt_tokens(body.get("messages", []))
    if reason:
        return _rejection(reason)
    async with request.app[ADMISSION]:
        await asyncio.sleep(REQUEST_S)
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
