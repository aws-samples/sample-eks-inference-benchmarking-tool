"""Regression checks for image prompts, runnable without a GPU or a cluster. The synthetic PNGs must
render deterministically, decode to their declared size, and keep their last row as a stored block,
because the per-request stamp swaps that row in place; a thousand stamps of one image must keep its
size and dimensions and give a thousand distinct pixel digests, or a server's image cache could
serve a repeat and understate vision cost. A malformed image profile must fail validation with a
named problem, and the per-level drop check must fail a level whose input lost its image in any
rep. An image prompt must become a system message and a user message of text and image
parts with a fresh stamp per request, and a string prompt must build a one-message body. The
offline token counter must count an image profile's text alone and say so, and the AIPerf
converter must refuse an image profile rather than write its prompts as text. The committed
image_chat profile must load and validate, keep its prompts distinct from the first line, keep the
launcher payload under the ConfigMap limit, and be refused on an AIPerf protocol by both the suite
and the launcher.

The mock wire checks start mock_server.py on a free port and POST to it: text parts count as
words, a 512x384 image adds 194 tokens, MOCK_IMAGE_LIMIT and MOCK_DROP_IMAGES refuse and drop
images, and the image counters appear only after an image request and count stamped copies apart.
The harness wire checks run throughput, latency and, when mlcommons-loadgen is installed,
arrival_rate with image_chat against a fresh mock: every request must succeed, carry its image
tokens and reach the mock as a distinct image, and the completions endpoint must be refused. The
suite wire checks run main.py suite with image_chat: a corpus and a latency run pass the probe and
report IMAGE INPUT with every level ok, in lines no result-file reader can mistake for its own; a
server refusing images, or dropping them all, stops the run before rep 1 with no file; and one
dropping them mid-run writes the file with IMAGE_DROPPED and exits 1. They talk only to the local
mock."""
import copy
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import zlib
from pathlib import Path

WIDTH, HEIGHT = 512, 384
SEED = "verify-images::0"
IMAGE_TOKENS = 194
PROFILE = "image_chat"
MAIN = Path(__file__).parent / "main.py"
# The identity flags a suite dry run needs, with no server, cluster or provenance.
SUITE_DRY_RUN = ["--instance", "mock.xlarge", "--config", "c", "--model-tag", "mock",
                 "--quant", "q", "--model-id", "mock-model", "--no-provenance", "--dry-run"]
SUITE_RUN = ["--reps", "1", "--no-latency", "--skip-accuracy", "--no-provenance",
             "--allow-loopback-latency", "--profile", PROFILE, "--instance", "mock.xlarge",
             "--config", "c", "--model-tag", "mock", "--quant", "q", "--model-id", "mock-model"]
ROW_REGEXES = ("ROW_THROUGHPUT", "ROW_LATENCY", "ROW_QPS", "ROW_TRACE", "ROW_SHAPE", "ROW_FILL",
               "ROW_SUCCESS", "ROW_POD_LEVEL", "ROW_POD_BALANCE")
LAUNCH_DRY_RUN = ["--context", "x", "--namespace", "y", "--service", "z", "--instance",
                  "g7e.2xlarge", "--model-tag", "mock", "--config", "c", "--quant", "q",
                  "--model-id", "m", "--dry-run"]
# Deterministic, set before importing config, which freezes its environment.
CHECK_ENV = {
    "MODEL_ID": "mock-model",
    "BENCH_ENDPOINT": "chat",
    "VLLM_API_URL": "http://127.0.0.1:9/v1",
}

_passed = 0
_failed = 0


def check(name: str, condition: bool, detail: str = "") -> None:
    """Record and print one check result; failures accumulate rather than abort."""
    global _passed, _failed
    if condition:
        _passed += 1
        print(f"  PASS  {name}")
    else:
        _failed += 1
        print(f"  FAIL  {name}" + (f" — {detail}" if detail else ""))


def raises(error: type, fn, *args) -> bool:
    """True when fn(*args) raises `error`."""
    try:
        fn(*args)
    except error:
        return True
    return False


def png_checks() -> None:
    """Rendering, decoding, the stored last row, stamping and corrupted-URI rejection."""
    import synthetic_images as si

    png = si.render_image(SEED, WIDTH, HEIGHT)
    uri = si.data_uri(png)
    check("the same seed renders the same bytes", png == si.render_image(SEED, WIDTH, HEIGHT))
    check("a different seed renders different bytes",
          png != si.render_image(SEED + "x", WIDTH, HEIGHT))
    check(f"the PNG signature and IHDR read {WIDTH}x{HEIGHT}",
          png.startswith(si.SIGNATURE) and si.png_info(uri) == (WIDTH, HEIGHT),
          str(si.png_info(uri)))
    scanlines = zlib.decompress(si.idat_data(png))
    check(f"the image data decompresses to {HEIGHT} * {WIDTH + 1} bytes",
          len(scanlines) == HEIGHT * (WIDTH + 1), f"{len(scanlines)} bytes")
    check("the last zlib block is stored", si.stamp_base(uri).deflate_head[-5:-4] == b"\x01")
    print(f"        (for the record: {len(png)} bytes per {WIDTH}x{HEIGHT} image)")

    stamped = [si.stamp_uri(uri, f"verify:{n}") for n in range(1000)]
    check("1,000 stamps keep the URI length",
          all(len(s) == len(uri) for s in stamped), str({len(s) for s in stamped}))
    check(f"1,000 stamps keep {WIDTH}x{HEIGHT}",
          all(si.png_info(s) == (WIDTH, HEIGHT) for s in stamped))
    digests = {si.pixel_digest(s) for s in stamped}
    check("1,000 stamps give 1,000 distinct pixel digests", len(digests) == 1000,
          f"{len(digests)} distinct")
    check("a stamp leaves every row but the last unchanged",
          zlib.decompress(si.idat_data(si.png_bytes(stamped[0])))[:-(WIDTH + 1)]
          == scanlines[:-(WIDTH + 1)])

    body = uri[len(si.DATA_URI_PREFIX):]
    check("a URI with a broken base64 body raises ValueError",
          raises(ValueError, si.png_info, si.DATA_URI_PREFIX + "!" + body[1:]))
    check("a URI with a corrupted signature raises ValueError",
          raises(ValueError, si.png_info, si.data_uri(b"\x00" + png[1:])))
    check("a URI with a truncated IHDR raises ValueError",
          raises(ValueError, si.png_info, si.data_uri(png[:20])))


def image_profile(count: int = 2) -> dict:
    """An in-memory schema v3 profile of `count` prompts, each with one 512x384 image."""
    import synthetic_images as si
    return {
        "schema": "prompt-profile/v3", "name": "verify_images", "prompt_count": count,
        "distinct_prompt_count": count, "target_input_tokens": 8, "output_tokens": 16,
        "images": {"per_prompt": 1, "width": WIDTH, "height": HEIGHT, "format": "png",
                   "source": "synthetic", "stamp": "last pixel row, per request", "note": ""},
        "prompts": [{"system": f"system guidelines {i}", "text": f"describe image number {i}",
                     "images": [si.data_uri(si.render_image(f"{SEED}::{i}", WIDTH, HEIGHT))]}
                    for i in range(count)],
    }


def tampered(change) -> dict:
    """A copy of the in-memory profile with `change` applied to it."""
    doc = copy.deepcopy(image_profile())
    change(doc)
    return doc


def names_problem(doc: dict, phrase: str) -> tuple[bool, str]:
    """(True when one of the profile's problems contains phrase, every problem joined)."""
    import image_input
    problems = image_input.profile_problems(doc)
    return any(phrase in problem for problem in problems), "; ".join(problems)


def profile_checks() -> None:
    """A good profile validates, and each tampered copy fails with a named problem."""
    import image_input
    import synthetic_images as si

    good = image_profile()
    check("the in-memory image profile has no problems", image_input.profile_problems(good) == [],
          str(image_input.profile_problems(good)))
    small = si.data_uri(si.render_image(SEED, 256, 256))
    cases = [
        ("a dict prompt under schema v2", "prompt-profile/v3",
         lambda d: d.update(schema="prompt-profile/v2")),
        ("a prompt with no text", "has no text", lambda d: d["prompts"][0].pop("text")),
        ("two images where one is declared", "has 2 images",
         lambda d: d["prompts"][1]["images"].append(d["prompts"][1]["images"][0])),
        ("an https image URL", "not a data:image/png;base64,",
         lambda d: d["prompts"][0].update(images=["https://example.com/a.png"])),
        ("a 256x256 image in a 512x384 profile", "256x256",
         lambda d: d["prompts"][1].update(images=[small])),
    ]
    for label, phrase, change in cases:
        named, detail = names_problem(tampered(change), phrase)
        check(f"{label} is a named problem", named, detail)
    check("an image profile on the completions endpoint names the chat endpoint",
          "BENCH_ENDPOINT=chat" in image_input.endpoint_problem(good, "completions"),
          image_input.endpoint_problem(good, "completions"))
    check("an image profile on the chat endpoint has no endpoint problem",
          image_input.endpoint_problem(good, "chat") == "")


def verdict_checks() -> None:
    """A closed-loop level fails when any one rep's input_min lost its image."""
    import image_input

    summary = {"total": {"min": 4199}}
    shapes = [{8: {"input_min": 4005}, 32: {"input_min": 4199}},
              {8: {"input_min": 4199}, 32: {"input_min": 4210}}]
    verdicts = {v["level"]: v for v in
                image_input.level_verdicts("throughput", shapes, [{}, {}], summary)}
    check("a drop in rep 1 of 2 fails its level with rep 1's input_min",
          verdicts["8"]["verdict"] == image_input.DROPPED and verdicts["8"]["value"] == 4005,
          str(verdicts["8"]))
    check("a level with no drop in either rep stays ok",
          verdicts["32"]["verdict"] == "ok" and verdicts["32"]["value"] == 4199,
          str(verdicts["32"]))


def request_checks() -> None:
    """Image requests carry system, text and stamped image parts; string requests are unchanged."""
    import client
    import config
    import synthetic_images as si

    item = image_profile()["prompts"][0]
    _, body = client.build_request(item, 7)
    messages = body["messages"]
    roles = [m["role"] for m in messages]
    parts = [part["type"] for part in messages[-1]["content"]] if roles[-1:] == ["user"] else []
    check("an image prompt is a system message, then a user message of text then image_url",
          roles == ["system", "user"] and parts == ["text", "image_url"], f"{roles} {parts}")
    first, second = client.build_request(item, 7)[1], client.build_request(item, 7)[1]
    urls = [b["messages"][-1]["content"][1]["image_url"]["url"] for b in (first, second)]
    texts = [b["messages"][-1]["content"][0]["text"] for b in (first, second)]
    check("two requests for one item keep the text and stamp different images",
          texts[0] == texts[1] == item["text"] and urls[0] != urls[1]
          and si.pixel_digest(urls[0]) != si.pixel_digest(urls[1]))
    check(f"both stamped images stay {WIDTH}x{HEIGHT}",
          [si.png_info(url) for url in urls] == [(WIDTH, HEIGHT)] * 2)
    check("the profile item itself is not modified by stamping",
          item["images"] == image_profile()["prompts"][0]["images"])
    expected = ("http://127.0.0.1:9/v1/chat/completions",
                {"messages": [{"role": "user", "content": "p"}], "model": config.MODEL_ID,
                 "max_tokens": 7, "temperature": config.BENCH_TEMPERATURE})
    check("a string prompt builds one user message whose content is the string",
          client.build_request("p", 7) == expected, str(client.build_request("p", 7)))
    config.BENCH_ENDPOINT = "completions"
    refused = raises(TypeError, client.build_request, item, 7)
    config.BENCH_ENDPOINT = "chat"
    check("an image prompt on the completions route raises TypeError", refused)


class WordTokenizer:
    """A tokenizer stand-in that counts words and records every chat it templates."""

    def __init__(self, chat_template: str | None = None) -> None:
        self.chat_template = chat_template
        self.chats: list[list[dict]] = []

    def encode(self, text: str) -> list[str]:
        return text.split()

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True):
        self.chats.append(messages)
        return " ".join(f"<{m['role']}> {m['content']}" for m in messages).split()


def consumer_checks() -> None:
    """Offline counts cover text only for an image profile; the AIPerf converter refuses it."""
    import aiperf_profiles
    import verify_profiles
    import workload

    doc = image_profile()
    words = len("system guidelines 0".split()) + len("describe image number 0".split())
    tokenizer = WordTokenizer(chat_template="stub")
    measured = verify_profiles.measure_profile(tokenizer, doc)
    check("measure_profile counts an image profile's system and user text, raw",
          measured["raw_min"] == words and measured.get("images_excluded") is True, str(measured))
    contents = [m["content"] for chat in tokenizer.chats for m in chat]
    check("measure_profile templates [system, user] string messages with no image",
          [m["role"] for m in tokenizer.chats[0]] == ["system", "user"]
          and all(isinstance(c, str) and "data:" not in c for c in contents),
          str([m["role"] for m in tokenizer.chats[0]]))
    text = {"prompts": ["one two three", "four five"], "target_input_tokens": 3}
    plain = verify_profiles.measure_profile(WordTokenizer(), text)
    check("measure_profile adds no key for a text profile",
          "images_excluded" not in plain and plain["raw_median"] == 2, str(plain))

    real_load = workload.load_profile
    workload.load_profile = lambda name=None: doc
    try:
        refused = raises(ValueError, aiperf_profiles.profile_to_jsonl, "verify_images", 4, 16,
                         Path("/nonexistent/verify-images.jsonl"))
    finally:
        workload.load_profile = real_load
    check("profile_to_jsonl refuses an image profile with ValueError", refused)


def run_main(*args: str) -> tuple[int, str]:
    """Run main.py with the given arguments: (exit code, stdout and stderr together)."""
    done = subprocess.run([sys.executable, str(MAIN), *args], capture_output=True, text=True,
                          timeout=300, env={**os.environ, **CHECK_ENV})
    return done.returncode, done.stdout + done.stderr


def leading_overlap(first: str, second: str) -> int:
    """How many leading characters two strings share."""
    return len(os.path.commonprefix([first, second]))


def disk_profile_checks(scratch: Path) -> None:
    """The committed profile validates, stays distinct and shippable, and AIPerf refuses it."""
    import config
    import launcher
    import workload

    doc = workload.load_profile(PROFILE)
    prompts = doc["prompts"]
    distinct = list({json.dumps(p, sort_keys=True): p for p in prompts}.values())
    check(f"{PROFILE} loads and validates with 16 prompts, 15 distinct",
          len(prompts) == 16 and len(distinct) == 15 == doc["distinct_prompt_count"],
          f"{len(prompts)} prompts, {len(distinct)} distinct")
    overlap = max(leading_overlap(a["system"], b["system"])
                  for i, a in enumerate(distinct) for b in distinct[i + 1:])
    check("no two distinct prompts share more than 200 leading characters of system text",
          overlap <= 200, f"{overlap} shared")
    payload = len(launcher.pack_harness(config.PROJECT_ROOT))
    print(f"        (for the record: payload {payload // 1024} KiB base64, "
          f"limit {launcher.PAYLOAD_LIMIT_B // 1024} KiB)")
    check("the launcher payload stays under PAYLOAD_LIMIT_B", payload < launcher.PAYLOAD_LIMIT_B,
          f"{payload} >= {launcher.PAYLOAD_LIMIT_B}")
    refusal = "sends images, which the AIPerf adapter cannot carry"
    code, out = run_main("suite", "--protocol", "corpus_aiperf", "--profile", PROFILE,
                         "--out-dir", str(scratch), *SUITE_DRY_RUN)
    check("measure-local refuses image_chat on corpus_aiperf with exit 2",
          code == 2 and refusal in out, f"exit {code}: {out[-300:]}")
    code, out = run_main("launch", "--protocol", "corpus_aiperf", "--profile", PROFILE,
                         "--out-dir", str(scratch), *LAUNCH_DRY_RUN)
    check("measure refuses image_chat on corpus_aiperf with exit 1",
          code == 1 and refusal in out and "=== preflight ===" not in out,
          f"exit {code}: {out[-300:]}")
    code, out = run_main("suite", "--protocol", "corpus", "--profile", PROFILE,
                         "--out-dir", str(scratch), *SUITE_DRY_RUN)
    check("measure-local accepts image_chat on corpus in a dry run and names the probe",
          code == 0 and "image probe sends each of 15 distinct prompts" in out,
          f"exit {code}: {out[-300:]}")


def smallest_prompt_words() -> int:
    """The fewest words the mock counts for any image_chat prompt, text only."""
    import workload
    return min(len(f"{p['system']} {p['text']}".split())
               for p in workload.load_profile(PROFILE)["prompts"])


def run_harness(harness: str, port: int, **env: str) -> tuple[int, str]:
    """Run main.py <harness> with image_chat against the mock on port: (exit code, output)."""
    done = subprocess.run(
        [sys.executable, str(MAIN), harness],
        env={**os.environ, **CHECK_ENV, "VLLM_API_URL": f"http://127.0.0.1:{port}/v1",
             "PROMPT_PROFILE": PROFILE, "MAX_TOKENS": "16", **env},
        capture_output=True, text=True, timeout=600)
    return done.returncode, done.stdout + done.stderr


def kv_lines(output: str, kind: str) -> list[dict[str, str]]:
    """Every `kind key=value ...` line of a harness run, split into dicts."""
    return [dict(token.split("=", 1) for token in line.split()[1:] if "=" in token)
            for line in output.splitlines() if line.startswith(kind + " ")]


def closed_loop_checks(harness: str, sweep: str, requests: int, floor: int, **env: str) -> None:
    """One closed-loop harness: all requests succeed, carry image tokens and distinct images."""
    port = free_port()
    mock = start_mock(port)
    try:
        code, out = run_harness(harness, port, CONCURRENCY_SWEEP=sweep,
                                NUM_REQUESTS=str(requests), **env)
        text = metrics(port)
    finally:
        stop(mock)
    success = kv_lines(out, "REQUEST_SUCCESS")
    shapes = kv_lines(out, "TOKEN_SHAPE")
    check(f"{harness}: exits 0 and every request succeeds at {sweep}",
          code == 0 and len(success) == len(sweep.split(","))
          and all(s["ok"] == s["total"] for s in success), f"exit {code} {success} {out[-300:]}")
    check(f"{harness}: every level's input_min is at least {floor} (text plus {IMAGE_TOKENS})",
          len(shapes) == len(sweep.split(",")) and all(int(s["input_min"]) >= floor
                                                       for s in shapes), str(shapes))
    images = counter(text, "mock:image_requests_total")
    check(f"{harness}: every image request reached the mock as a distinct image",
          images > 0 and counter(text, "mock:distinct_images_total") == images,
          f"requests={images} distinct={counter(text, 'mock:distinct_images_total')}")


def open_loop_checks(floor: int, scratch: Path) -> None:
    """arrival_rate at a low rate: no failures, and the median input carries the image."""
    port = free_port()
    mock = start_mock(port)
    try:
        code, out = run_harness("arrival_rate", port, SERVER_TARGET_QPS="20",
                                MIN_QUERY_COUNT="60", WARMUP_REQUESTS="2", MIN_DURATION_S="1",
                                LOADGEN_OUTDIR=str(scratch / "loadgen"))
    finally:
        stop(mock)
    rows = kv_lines(out, "QPS_ROW")
    row = rows[0] if len(rows) == 1 else {}
    check("arrival_rate: QPS_ROW shows failed=0", code == 0 and row.get("failed") == "0",
          f"exit {code} {row} {out[-300:]}")
    check(f"arrival_rate: input_tokens_median is at least {floor} (text plus {IMAGE_TOKENS})",
          int(row.get("input_tokens_median") or 0) >= floor, str(row))


def harness_checks(scratch: Path) -> None:
    """Drive the three request-building harnesses with image_chat, and refuse completions."""
    floor = smallest_prompt_words() + IMAGE_TOKENS
    closed_loop_checks("throughput", "8,32", 64, floor, MIN_DURATION_S="0")
    closed_loop_checks("latency", "1,8", 16, floor)
    try:
        import mlperf_loadgen  # noqa: F401
        has_loadgen = True
    except ImportError:
        has_loadgen = False
    if has_loadgen:
        open_loop_checks(floor, scratch)
    else:
        print("  arrival_rate: SKIPPED — mlcommons-loadgen not installed.")
    code, out = run_harness("throughput", free_port(), BENCH_ENDPOINT="completions",
                            CONCURRENCY_SWEEP="1", NUM_REQUESTS="1")
    check("throughput with BENCH_ENDPOINT=completions exits non-zero naming the chat endpoint",
          code != 0 and "BENCH_ENDPOINT=chat" in out, f"exit {code}: {out[-300:]}")


def run_suite(protocol: str, out_dir: Path, **mock_env: str) -> tuple[int, str, str]:
    """Run main.py suite with image_chat against a fresh mock: (exit code, output, result file)."""
    port = free_port()
    mock = start_mock(port, **mock_env)
    try:
        code, out = run_main("suite", "--protocol", protocol, "--endpoint",
                             f"http://127.0.0.1:{port}/v1", "--out-dir", str(out_dir), *SUITE_RUN)
    finally:
        stop(mock)
    files = sorted(out_dir.glob("*.txt"))
    return code, out, files[0].read_text() if len(files) == 1 else ""


def section(text: str, heading: str) -> list[str]:
    """The lines of one result-file section, from its heading to the next blank line."""
    lines = text.splitlines()
    start = next((i for i, line in enumerate(lines) if line.startswith(heading)), len(lines))
    end = next((i for i in range(start, len(lines)) if not lines[i]), len(lines))
    return lines[start:end]


def verdicts(text: str) -> list[str]:
    """The verdict of every level row in the IMAGE INPUT section."""
    return [line.rsplit("verdict=", 1)[1] for line in section(text, "IMAGE INPUT")
            if line.startswith("  conc=") and "verdict=" in line]


def bench_recap():
    """Import scripts/bench_recap.py, the one reader of result-file content."""
    import config
    scripts = str(config.PROJECT_ROOT / "scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    import bench_recap as module
    return module


def reader_checks(text: str) -> None:
    """bench_recap reads the total input, and no IMAGE INPUT line parses as any reader's row."""
    import suite

    image_lines = section(text, "IMAGE INPUT")
    shape = re.search(r"(?m)^\s+512\s+(\d+)\s+\d+\s+\d+\s+\d+$",
                      text.split("MEASURED TOKEN SHAPE", 1)[-1])
    recap = bench_recap()
    check("bench_recap.input_tokens() reads the 512 row's input median, image included",
          shape is not None and recap.input_tokens(text) == int(shape.group(1)),
          f"{recap.input_tokens(text)} vs {shape and shape.group(1)}")
    check("bench_recap.c512_row() still reads a row", recap.c512_row(text) is not None)
    matched = [f"{name}: {line}" for line in image_lines for name in ROW_REGEXES
               if getattr(suite, name).search(line)]
    check(f"{len(image_lines)} IMAGE INPUT lines match none of the {len(ROW_REGEXES)} row regexes",
          bool(image_lines) and not matched, "; ".join(matched))
    check("no IMAGE INPUT line starts with spaces and a digit",
          not any(re.match(r"\s+\d", line) for line in image_lines))


def corpus_suite_checks(scratch: Path) -> None:
    """A passing corpus run: the probe lock line, IMAGE INPUT and the readers."""
    code, out, text = run_suite("corpus", scratch / "corpus")
    image = section(text, "IMAGE INPUT")
    check("corpus: exits 0 and the lock says image probe   : PASSED",
          code == 0 and "  image probe   : PASSED" in text, f"exit {code}: {out[-300:]}")
    check("corpus: IMAGE INPUT reports text, image and total tokens",
          all(any(line.startswith(f"  {kind} tokens") for line in image)
              for kind in ("text", "image", "total")), "\n".join(image))
    check(f"corpus: the image tokens median is {IMAGE_TOKENS}",
          any(line.startswith(f"  image tokens  : median {IMAGE_TOKENS},") for line in image))
    check("corpus: verdict=ok at all six levels", verdicts(text) == ["ok"] * 6, str(verdicts(text)))
    reader_checks(text)


def failing_suite_checks(scratch: Path) -> None:
    """Refused and dropped images stop the run before rep 1; a mid-run drop writes and fails."""
    code, out, text = run_suite("latency", scratch / "latency")
    check("latency: exits 0 with verdict=ok at every level",
          code == 0 and bool(verdicts(text)) and set(verdicts(text)) == {"ok"},
          f"exit {code} {verdicts(text)} {out[-300:]}")
    code, out, text = run_suite("corpus", scratch / "refused", MOCK_IMAGE_LIMIT="0")
    check("MOCK_IMAGE_LIMIT=0: exit 1 with the server's reason and the recipe hint, no file",
          code == 1 and "SERVER REJECTED IMAGE INPUT: HTTP 400" in out
          and "At most 0 image(s)" in out and "--limit-mm-per-prompt" in out and not text,
          f"exit {code}: {out[-400:]}")
    code, out, text = run_suite("corpus", scratch / "ignored", MOCK_DROP_IMAGES="0")
    check("MOCK_DROP_IMAGES=0: exit 1 naming image tokens below the floor of 64, no file",
          code == 1 and "0 image tokens" in out and "below the floor of 64" in out and not text,
          f"exit {code}: {out[-400:]}")
    code, out, text = run_suite("corpus", scratch / "midrun", MOCK_DROP_IMAGES="20")
    check("MOCK_DROP_IMAGES=20: the file is written with IMAGE_DROPPED and the run exits 1",
          code == 1 and "IMAGE_DROPPED" in verdicts(text) and "images were dropped" in out,
          f"exit {code} {verdicts(text)} {out[-300:]}")


def free_port() -> int:
    """Ask the OS for an unused port, so a check never collides with a dev server."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def start_mock(port: int, **env: str) -> subprocess.Popen:
    """Launch mock_server.py as a child and wait until it answers /v1/models."""
    proc = subprocess.Popen(
        [sys.executable, str(Path(__file__).parent / "mock_server.py")],
        env={**os.environ, "MOCK_PORT": str(port), "MOCK_MODEL_ID": "mock-model",
             "MOCK_REQUEST_S": "0.01", **env},
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=1):
                return proc
        except OSError:
            if proc.poll() is not None:
                raise RuntimeError("mock server exited during startup")
            time.sleep(0.2)
    proc.kill()
    raise RuntimeError("mock server did not become ready within 15s")


def stop(proc: subprocess.Popen) -> None:
    """Kill a child mock and reap it."""
    proc.kill()
    proc.wait()


def post_chat(port: int, messages: list[dict]) -> tuple[int, dict]:
    """POST one chat request to the mock: (HTTP status, decoded JSON body)."""
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps({"model": "mock-model", "max_tokens": 1, "messages": messages}).encode(),
        headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read())


def prompt_tokens(port: int, messages: list[dict]) -> int:
    """The mock's usage.prompt_tokens for one chat request, or -1 when it is refused."""
    status, body = post_chat(port, messages)
    return body["usage"]["prompt_tokens"] if status == 200 else -1


def metrics(port: int) -> str:
    """The mock's /metrics text."""
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=5) as response:
        return response.read().decode()


def user_parts(text: str, *uris: str) -> list[dict]:
    """One user message of a text part and an image_url part per URI."""
    return [{"role": "user", "content": [{"type": "text", "text": text}]
             + [{"type": "image_url", "image_url": {"url": uri}} for uri in uris]}]


def counter(text: str, name: str) -> float:
    """The value of one mock counter in a /metrics text, or -1 when it is absent."""
    for line in text.splitlines():
        if line.startswith(name + "{"):
            return float(line.rsplit(" ", 1)[1])
    return -1


def mock_counting_checks(uri: str) -> None:
    """Text parts count as words, each image adds 194, and the counters appear on first use."""
    import synthetic_images as si

    port = free_port()
    mock = start_mock(port)
    try:
        check("/metrics has no image lines before the first image request",
              "mock:" not in metrics(port))
        words = prompt_tokens(port, user_parts("five words of text here"))
        check("list content with only a text part counts its words", words == 5, str(words))
        with_image = prompt_tokens(port, user_parts("five words of text here", uri))
        check(f"one {WIDTH}x{HEIGHT} image adds {IMAGE_TOKENS} tokens",
              with_image == 5 + IMAGE_TOKENS, str(with_image))
        status, body = post_chat(port, user_parts("text", "https://example.com/a.png"))
        check("an https image URL is refused with HTTP 400",
              status == 400 and "data:" in body.get("error", {}).get("message", ""),
              f"{status} {body}")
        prompt_tokens(port, user_parts("text", si.stamp_uri(uri, "copy:2")))
        text = metrics(port)
        check("two stamped copies of one image count as 2 distinct images",
              counter(text, "mock:distinct_images_total") == 2
              and counter(text, "mock:image_requests_total") == 2, text[-400:])
    finally:
        stop(mock)


def mock_knob_checks(uri: str) -> None:
    """MOCK_IMAGE_LIMIT=0 refuses images in vLLM's error shape; MOCK_DROP_IMAGES=0 drops them."""
    port = free_port()
    mock = start_mock(port, MOCK_IMAGE_LIMIT="0")
    try:
        status, body = post_chat(port, user_parts("text", uri))
        message = body.get("error", {}).get("message", "")
        check("MOCK_IMAGE_LIMIT=0 gives HTTP 400 with error.message",
              status == 400 and "At most 0 image(s)" in message, f"{status} {body}")
    finally:
        stop(mock)
    port = free_port()
    mock = start_mock(port, MOCK_DROP_IMAGES="0")
    try:
        dropped = prompt_tokens(port, user_parts("five words of text here", uri))
        check("MOCK_DROP_IMAGES=0 adds no image tokens", dropped == 5, str(dropped))
    finally:
        stop(mock)


def mock_checks() -> None:
    """Image counting, refusal and the counters on the local mock."""
    import synthetic_images as si

    uri = si.stamp_uri(si.data_uri(si.render_image(SEED, WIDTH, HEIGHT)), "copy:1")
    mock_counting_checks(uri)
    mock_knob_checks(uri)


def main() -> int:
    """Run all checks; exit nonzero if any FAILED."""
    os.environ.update(CHECK_ENV)
    print("PNG checks:")
    png_checks()
    print("profile and request checks:")
    profile_checks()
    verdict_checks()
    request_checks()
    print("consumer checks:")
    consumer_checks()
    print("mock wire checks:")
    mock_checks()
    print(f"{PROFILE} profile checks:")
    with tempfile.TemporaryDirectory(prefix="verify-images-") as scratch:
        disk_profile_checks(Path(scratch))
        print("harness wire checks:")
        harness_checks(Path(scratch))
        print("suite wire checks:")
        corpus_suite_checks(Path(scratch))
        failing_suite_checks(Path(scratch))
    print(f"\n{_passed} passed, {_failed} failed")
    return 1 if _failed else 0


if __name__ == "__main__":
    sys.exit(main())
