"""Image prompt support: the --images N --image-size WxH flags, which turn a pinned text profile into
an image profile at load, and naming its images in run headers. with_images renders N images per
prompt from a seed derived from the prompt's text, so a declared duplicate stays an exact duplicate,
and returns schema prompt-profile/v3, whose `images` object declares how many images each prompt
carries and their size, and whose prompt items are {"text", "images"} with each image a PNG data
URI. with_images validates its own output and fails with every problem listed, because a run that
silently sends fewer or different images than its profile declares would be labelled with a
workload it never measured.

Before rep 1 the suite probes the server: each distinct prompt goes once with its image and once
as its text twin, and usage.prompt_tokens of the two gives the server's own text and image token
counts. A rejected request or an image counted below config.IMAGE_MIN_TOKENS stops the run, and a
level whose server-counted input falls below the probe's smallest total reads IMAGE_DROPPED,
because a request reached the model without its image."""
import hashlib
import json
import math
import re
import statistics
import urllib.error
import urllib.request
from typing import NamedTuple

import client
import config
import synthetic_images

IMAGE_SCHEMA = "prompt-profile/v3"
IMAGE_FORMAT = "png"
# Harnesses that hand AIPerf a text-only dataset instead of building requests through client.py.
AIPERF_HARNESSES = ("aiperf", "aiperf_trace")
IMAGE_PROTOCOLS = ("corpus", "reasoning", "latency", "server_qps")
PROBE_TIMEOUT_S = 120
DROPPED = "IMAGE_DROPPED"
DEFAULT_IMAGE_SIZE = "512x384"
SIZE_PATTERN = re.compile(r"(\d+)x(\d+)")
SETTING_PATTERN = re.compile(r"(\d+)x(\d+)x(\d+)")


class ProbeResult(NamedTuple):
    """The server's prompt_tokens for one prompt sent as its text twin and with its images."""
    text_tokens: int
    total_tokens: int


def has_images(doc: dict) -> bool:
    """True for a profile that declares images or carries any non-string prompt."""
    return "images" in doc or any(not isinstance(p, str) for p in doc.get("prompts", []))


def image_spec(doc: dict) -> dict:
    """The profile's `images` object, or {} when it declares none."""
    spec = doc.get("images")
    return spec if isinstance(spec, dict) else {}


def describe_images(doc: dict) -> str:
    """The images each prompt carries, as a phrase such as `1 image 512x384 png per prompt`."""
    spec = image_spec(doc)
    count = spec.get("per_prompt", 0)
    noun = "image" if count == 1 else "images"
    return (f"{count} {noun} {spec.get('width')}x{spec.get('height')} "
            f"{spec.get('format', IMAGE_FORMAT)} per prompt")


def text_twin(item: dict) -> dict:
    """The same prompt item with its images removed, so the server counts its text alone."""
    return {**item, "images": []}


def endpoint_problem(doc: dict, endpoint: str) -> str:
    """Why an image profile cannot run on this endpoint, or "" when it can."""
    if not has_images(doc) or endpoint == "chat":
        return ""
    return (f"prompt profile {doc.get('name')!r} sends images, which need BENCH_ENDPOINT=chat "
            f"(/v1/chat/completions); BENCH_ENDPOINT={endpoint} cannot carry them")


def aiperf_refusal(name: str) -> str:
    """Why an image profile cannot run on an AIPerf protocol, naming the protocols that can."""
    return (f"profile {name!r} sends images, which the AIPerf adapter cannot carry. Run it with "
            f"--protocol {', '.join(IMAGE_PROTOCOLS[:-1])} or {IMAGE_PROTOCOLS[-1]}.")


def committed_problem(doc: dict) -> str:
    """Why a committed profile cannot load because it carries images, or "" for a text profile."""
    if not has_images(doc):
        return ""
    return (f"prompt profile {doc.get('name')!r} carries images, but committed profiles must be "
            f"text. Add images to a text profile with --images N.")


def _schema_problems(doc: dict) -> list[str]:
    """An image profile must declare schema v3."""
    if doc.get("schema") == IMAGE_SCHEMA:
        return []
    return [f"schema is {doc.get('schema')!r}, but image prompts need {IMAGE_SCHEMA!r}"]


def _spec_problems(spec: dict) -> list[str]:
    """The `images` object must give a positive count, a size and the png format."""
    problems = []
    for key in ("per_prompt", "width", "height"):
        if not isinstance(spec.get(key), int) or spec[key] < 1:
            problems.append(f"images.{key} must be a positive integer, got {spec.get(key)!r}")
    if spec.get("format") != IMAGE_FORMAT:
        problems.append(f"images.format must be {IMAGE_FORMAT!r}, got {spec.get('format')!r}")
    return problems


def _text_problems(index: int, item: dict) -> list[str]:
    """A prompt item needs string text."""
    if isinstance(item.get("text"), str) and item["text"]:
        return []
    return [f"prompt {index} has no text"]


def _uri_problem(index: int, uri: object, spec: dict) -> str:
    """Why one image is not a stamp-ready PNG data URI of the declared size, or ""."""
    if not isinstance(uri, str) or not uri.startswith(synthetic_images.DATA_URI_PREFIX):
        return f"prompt {index} has an image that is not a {synthetic_images.DATA_URI_PREFIX} URI"
    try:
        size = synthetic_images.png_info(uri)
        synthetic_images.stamp_base(uri)
    except ValueError as exc:
        return f"prompt {index} has an image that does not decode: {exc}"
    if size != (spec.get("width"), spec.get("height")):
        return (f"prompt {index} has a {size[0]}x{size[1]} image where the profile declares "
                f"{spec.get('width')}x{spec.get('height')}")
    return ""


def _item_problems(index: int, item: object, spec: dict) -> list[str]:
    """Every problem with one prompt item: its shape, its text, its image count and each image."""
    if not isinstance(item, dict):
        return [f"prompt {index} is a {type(item).__name__}, not an image prompt item"]
    problems = _text_problems(index, item)
    images = item.get("images")
    if not isinstance(images, list) or len(images) != spec.get("per_prompt"):
        found = len(images) if isinstance(images, list) else images
        problems.append(f"prompt {index} has {found} images where the profile declares "
                        f"{spec.get('per_prompt')}")
        images = images if isinstance(images, list) else []
    problems += [p for p in (_uri_problem(index, uri, spec) for uri in images) if p]
    return problems


def profile_problems(doc: dict) -> list[str]:
    """Every problem that makes an image profile unusable; [] for a text profile or a valid one."""
    if not has_images(doc):
        return []
    spec = image_spec(doc)
    problems = _schema_problems(doc)
    problems += _spec_problems(spec) if spec else ["the profile has no images object"]
    for index, item in enumerate(doc.get("prompts", [])):
        problems += _item_problems(index, item, spec)
    return problems


# ---------------------------------------------------------------------------- #
#                          IMAGES ON A TEXT PROFILE                            #
# ---------------------------------------------------------------------------- #

def parse_image_size(text: str) -> tuple[int, int]:
    """Read --image-size WxH as (width, height), raising ValueError when it is not that form."""
    match = SIZE_PATTERN.fullmatch(text)
    if not match:
        raise ValueError(f"--image-size must be WxH, e.g. {DEFAULT_IMAGE_SIZE}, got {text!r}")
    return int(match[1]), int(match[2])


def _count_problems(count: int) -> list[str]:
    """--images must lie between 0 and config.MAX_IMAGES_PER_PROMPT."""
    if 0 <= count <= config.MAX_IMAGES_PER_PROMPT:
        return []
    return [f"--images must be between 0 and {config.MAX_IMAGES_PER_PROMPT}, got {count}"]


def _side_problems(width: int, height: int) -> list[str]:
    """Each side must lie between 1 and config.MAX_IMAGE_SIDE pixels."""
    if all(1 <= side <= config.MAX_IMAGE_SIDE for side in (width, height)):
        return []
    return [f"--image-size {width}x{height}: each side must be 1 to {config.MAX_IMAGE_SIDE} "
            f"pixels"]


def _pixel_problems(width: int, height: int) -> list[str]:
    """The image must hold config.MIN_IMAGE_PIXELS, or the probe's token floor would fail it."""
    if width * height >= config.MIN_IMAGE_PIXELS:
        return []
    side = math.isqrt(config.MIN_IMAGE_PIXELS)
    return [f"--image-size {width}x{height} is below {config.MIN_IMAGE_PIXELS} pixels "
            f"({side}x{side}); the image probe's floor of {config.IMAGE_MIN_TOKENS} image tokens "
            f"would fail"]


def image_setting_problems(count: int, width: int, height: int) -> list[str]:
    """Every problem with an image count and size; [] when the setting can run."""
    return _count_problems(count) + _side_problems(width, height) + _pixel_problems(width, height)


def parse_image_setting(text: str) -> tuple[int, int, int]:
    """Read PROMPT_IMAGES's NxWxH as (count, width, height), raising ValueError when it is bad."""
    match = SETTING_PATTERN.fullmatch(text)
    if not match:
        raise ValueError(f"PROMPT_IMAGES must be NxWxH, e.g. 1x{DEFAULT_IMAGE_SIZE}, got {text!r}")
    setting = int(match[1]), int(match[2]), int(match[3])
    problems = image_setting_problems(*setting)
    if problems:
        raise ValueError(f"PROMPT_IMAGES={text}: " + "; ".join(problems))
    return setting


def image_token(count: int, width: int, height: int) -> str:
    """The result-filename token for an image setting, such as `img1x512x384`."""
    return f"img{count}x{width}x{height}"


def _prompt_images(text: str, count: int, width: int, height: int) -> list[str]:
    """One prompt's images as data URIs, each seeded by a hash of the text and its index."""
    digest = hashlib.sha256(text.encode()).hexdigest()[:16]
    return [synthetic_images.data_uri(
                synthetic_images.render_image(f"images-flag::{digest}::{k}", width, height))
            for k in range(count)]


def with_images(doc: dict, count: int, width: int, height: int) -> dict:
    """A schema v3 copy of a text profile with `count` synthetic images on every prompt.

    Raises ValueError for a copy that fails profile_problems, so a bad render stops the run
    before any request is sent.
    """
    rendered = {text: _prompt_images(text, count, width, height) for text in set(doc["prompts"])}
    source = (f"synthetic (--images {count} --image-size {width}x{height}): rendered at run time "
              f"by app/bench/src/synthetic_images.py from each prompt's text")
    decorated = {**doc, "schema": IMAGE_SCHEMA,
                 "images": {"per_prompt": count, "width": width, "height": height,
                            "format": IMAGE_FORMAT, "source": source},
                 "prompts": [{"text": text, "images": rendered[text]} for text in doc["prompts"]]}
    problems = profile_problems(decorated)
    if problems:
        raise ValueError(f"--images produced an invalid profile from {doc.get('name')!r}: "
                         + "; ".join(problems))
    return decorated


def _size_without_count(count: int, size_text: str | None) -> list[str]:
    """--image-size means nothing without at least one image."""
    if size_text is None or count >= 1:
        return []
    return ["--image-size needs --images N (N >= 1)"]


def _setting(count: int, size_text: str | None) -> list[str]:
    """The count and size, the size defaulting to DEFAULT_IMAGE_SIZE."""
    try:
        width, height = parse_image_size(size_text or DEFAULT_IMAGE_SIZE)
    except ValueError as exc:
        return [str(exc)]
    return image_setting_problems(count, width, height)


def _aiperf(protocol: dict) -> list[str]:
    """An AIPerf harness hands AIPerf a text-only dataset, so it cannot send images."""
    if protocol["harness"] not in AIPERF_HARNESSES:
        return []
    return [f"--images sends images, which the AIPerf adapter cannot carry. Run it with "
            f"--protocol {', '.join(IMAGE_PROTOCOLS[:-1])} or {IMAGE_PROTOCOLS[-1]}."]


def _needs_profile(protocol_name: str, doc: dict | None, no_profile: bool) -> list[str]:
    """Images attach to a pinned profile's prompts, which generated prompts do not have."""
    if doc is not None:
        return []
    reason = ("--no-profile was given" if no_profile
              else f"protocol {protocol_name!r} serves generated prompts")
    return [f"--images needs a pinned text profile; {reason}"]


def flag_problems(protocol_name: str, protocol: dict, doc: dict | None, no_profile: bool,
                  count: int, size_text: str | None) -> list[str]:
    """Every reason a run cannot honour --images and --image-size, the most basic first.

    [] when neither flag is set, so a text run is never checked. `doc` is the profile the run
    serves as committed, or None for generated prompts.
    """
    if not count and size_text is None:
        return []
    return (_size_without_count(count, size_text) + _setting(count, size_text)
            + _aiperf(protocol) + _needs_profile(protocol_name, doc, no_profile))


# ---------------------------------------------------------------------------- #
#                                IMAGE PROBE                                   #
# ---------------------------------------------------------------------------- #

def image_phrase(doc: dict, unit: str) -> str:
    """The images line of the lock and IMAGE INPUT, such as `1 per prompt, 512x384 png, ...`."""
    spec = image_spec(doc)
    source = str(spec.get("source", "")).split(":", 1)[0] or "unknown source"
    return (f"{spec.get('per_prompt')} per {unit}, {spec.get('width')}x{spec.get('height')} "
            f"{spec.get('format')}, {source}; last pixel row stamped per request")


def limit_hint(doc: dict) -> str:
    """What to check in the serving recipe when a server refuses or drops images."""
    count = image_spec(doc).get("per_prompt")
    return (f"The profile sends {count} image(s) per request. Check that the recipe sets "
            f"--limit-mm-per-prompt to at least {count} for images and does not pass "
            f"--language-model-only.")


def _json_or_none(text: str) -> dict | None:
    """Decode a response body as a JSON object, or None when it is not one."""
    try:
        decoded = json.loads(text)
    except ValueError:
        return None
    return decoded if isinstance(decoded, dict) else None


def post_chat(url: str, body: dict, timeout: float) -> tuple[int, dict | None, str]:
    """POST one chat request: (HTTP status or 0 with no response, decoded body, raw body)."""
    request = urllib.request.Request(url, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            status, text = response.status, response.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        status, text = exc.code, exc.read().decode("utf-8", "replace")
    except OSError as exc:
        return 0, None, f"{type(exc).__name__}: {exc}"
    return status, _json_or_none(text), text


def rejection_reason(status: int, body: dict | None, text: str) -> str:
    """Name why the server refused a probe request, reading both known vLLM error shapes."""
    if status == 0:
        return f"IMAGE PROBE GOT NO RESPONSE: {text}"
    error = (body or {}).get("error")
    reason = (error.get("message") if isinstance(error, dict) else None) \
        or (body or {}).get("message") or text[:300]
    return f"SERVER REJECTED IMAGE INPUT: HTTP {status}: {reason}"


def probe_body(model: str, prompt: dict) -> dict:
    """A one-token, greedy chat request for one prompt item, its images stamped."""
    return {"model": model, "messages": client.chat_messages(client._stamped(prompt)),
            "max_tokens": 1, "temperature": 0}


def probe_item(endpoint: str, model: str, item: dict) -> tuple[ProbeResult | None, str]:
    """Send one item with its images, then as its text twin: (counts, "") or (None, why not)."""
    url = endpoint.rstrip("/") + "/chat/completions"
    counts = []
    for prompt in (item, text_twin(item)):
        status, body, text = post_chat(url, probe_body(model, prompt), PROBE_TIMEOUT_S)
        if not 200 <= status < 300:
            return None, rejection_reason(status, body, text)
        tokens = ((body or {}).get("usage") or {}).get("prompt_tokens")
        if not isinstance(tokens, int):
            return None, f"the server's response has no usage.prompt_tokens: {text[:300]}"
        counts.append(tokens)
    return ProbeResult(text_tokens=counts[1], total_tokens=counts[0]), ""


def probe_profile(endpoint: str, model: str, doc: dict) -> tuple[list[ProbeResult], list[str]]:
    """Probe every distinct prompt, stopping at the first one the server refuses."""
    distinct = {json.dumps(item, sort_keys=True): item for item in doc["prompts"]}
    results = []
    for item in distinct.values():
        result, reason = probe_item(endpoint, model, item)
        if result is None:
            return results, [reason]
        results.append(result)
    return results, []


def check_image_tokens(results: list[ProbeResult], per_prompt: int) -> list[str]:
    """Every probed prompt whose image tokens fall below the floor, which means a lost image."""
    floor = config.IMAGE_MIN_TOKENS * per_prompt
    return [f"prompt {index}: the server counted {r.total_tokens - r.text_tokens} image tokens "
            f"(with images {r.total_tokens}, text twin {r.text_tokens}), below the floor of "
            f"{floor} for {per_prompt} image(s). It ignored the image or downscaled it below "
            f"256x256."
            for index, r in enumerate(results)
            if r.total_tokens - r.text_tokens < floor]


def _spread(values: list[int]) -> dict:
    """Median, min and max of server counts."""
    return {"median": int(statistics.median(values)), "min": min(values), "max": max(values)}


def probe_summary(results: list[ProbeResult]) -> dict:
    """The probe's text, image and total token counts, and the smallest total any level may show."""
    longest = max(results, key=lambda r: r.total_tokens)
    return {
        "prompts": len(results),
        "text": _spread([r.text_tokens for r in results]),
        "image": _spread([r.total_tokens - r.text_tokens for r in results]),
        "total": _spread([r.total_tokens for r in results]),
        "longest": {"text": longest.text_tokens,
                    "image": longest.total_tokens - longest.text_tokens},
    }


def context_problem(summary: dict, output_cap: int, max_model_len: int | None) -> str:
    """Why the longest probed request and its output cap overflow max_model_len, or "".

    "" too when the server reports no max_model_len, which the lock records as a skipped check.
    """
    if max_model_len is None:
        return ""
    text, image = summary["longest"]["text"], summary["longest"]["image"]
    if text + image + output_cap <= max_model_len:
        return ""
    return (f"CONTEXT OVERFLOW: the longest probed request is {text + image} tokens (text {text} "
            f"+ image {image}) and the output cap is {output_cap}, over the server's "
            f"max_model_len {max_model_len}. Lower --images or --image-size, or choose a smaller "
            f"profile.")


def probe_lock_line(summary: dict) -> str:
    """The protocol lock's record of a passed probe."""
    return (f"  image probe   : PASSED ({summary['prompts']} prompts; per request text "
            f"{summary['text']['median']}, image {summary['image']['median']} tok median)")


def context_lock_lines(max_model_len: int | None) -> list[str]:
    """The lock's record of a context check the server gave no max_model_len for, else []."""
    if max_model_len is not None:
        return []
    return ["  context check : skipped (server reports no max_model_len)"]


def level_verdicts(harness: str, shapes: list[dict[int, dict]], reps: list[dict[int, dict]],
                   summary: dict) -> list[dict]:
    """Each level's lowest server-counted input across the reps against the probe's smallest total.

    `shapes` holds one TOKEN_SHAPE dict per rep in `reps`. Closed-loop levels compare
    input_min, so one request without its image in any rep is enough to fail. Open-loop rows
    report only a per-level median, so server_qps catches systematic drops only.
    """
    expected = summary["total"]["min"]
    if harness == "arrival_rate":
        levels = sorted({level for rep in reps for level in rep})
        # Open-loop levels are keyed in milli-QPS.
        measured = [(f"{level / 1000:.3f}", "input_median",
                     int(min(rep[level]["input_tokens_median"] for rep in reps if level in rep)))
                    for level in levels]
    else:
        levels = sorted({level for rep in shapes for level in rep})
        measured = [(str(level), "input_min",
                     min(rep[level].get("input_min", 0) for rep in shapes if level in rep))
                    for level in levels]
    return [{"level": label, "field": field, "value": value, "expected_min": expected,
             "verdict": "ok" if value >= expected else DROPPED}
            for label, field, value in measured]


def image_input_lines(doc: dict, summary: dict,
                      verdicts: list[dict]) -> tuple[list[str], list[str]]:
    """The IMAGE INPUT section and its warnings, one per level that lost an image."""
    text, image, total = summary["text"], summary["image"], summary["total"]
    lines = ["", "IMAGE INPUT (server-counted, from the image probe before rep 1 and each level's "
                 "token shape).",
             f"  images        : {image_phrase(doc, 'request')}",
             f"  probe         : {summary['prompts']} distinct prompts, each sent with and without "
             f"its image, max_tokens 1",
             f"  text tokens   : median {text['median']}, min {text['min']}, max {text['max']}  "
             f"(text twin, chat template included)",
             f"  image tokens  : median {image['median']}, min {image['min']}, max {image['max']}  "
             f"(with image minus text twin)",
             f"  total tokens  : median {total['median']}, min {total['min']}, max {total['max']}",
             "  accuracy gate : text-only GSM8K; it does not exercise the image path"]
    lines += [f"  conc={v['level']:<9} {v['field']}={v['value']} expected_min={v['expected_min']} "
              f"verdict={v['verdict']}" for v in verdicts]
    warnings = [f"  conc={v['level']} {DROPPED}: server-counted {v['field']} {v['value']} is below "
                f"the probe's smallest total {v['expected_min']}, so a request reached the model "
                f"without its image." for v in verdicts if v["verdict"] == DROPPED]
    return lines + warnings, warnings
