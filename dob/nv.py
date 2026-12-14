"""Thin NVIDIA API client (build.nvidia.com) with pacing, retries, mock mode, and traces.

Every call appends one JSON line to the active trace file: what was called,
uncontaminated latency (excluding rate-limit pacing), tokens, and compute units.

Set DOB_MOCK=1 to run offline (no key, no credits) with synthetic outputs.
"""
import base64, hashlib, io, json, os, random, threading, time
import requests
from PIL import Image, ImageDraw, ImageFilter

from . import config as C

MOCK = os.getenv("DOB_MOCK", "0") == "1"
PACE_S = float(os.getenv("DOB_PACE_S", "1.55"))

_trace_path = None
_lock = threading.Lock()
_pace_lock = threading.Lock()
_last_req_ts = 0.0


def is_mock() -> bool:
    return os.getenv("DOB_MOCK", "1" if MOCK else "0") == "1"


def set_trace(path: str | None) -> None:
    global _trace_path
    _trace_path = path
    if path and os.path.dirname(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)


def trace(event: dict) -> None:
    event["ts"] = time.time()
    if _trace_path:
        with _lock, open(_trace_path, "a") as f:
            f.write(json.dumps(event) + "\n")


def _key() -> str:
    k = os.getenv("NVIDIA_API_KEY")
    if not k:
        raise SystemExit("Set NVIDIA_API_KEY (or DOB_MOCK=1 for offline mode).")
    return k


def _pace() -> None:
    """Global free-tier RPM pacer executed OUTSIDE measured API latency."""
    global _last_req_ts
    if is_mock() or PACE_S <= 0:
        return
    with _pace_lock:
        now = time.perf_counter()
        wait = PACE_S - (now - _last_req_ts)
        if wait > 0:
            time.sleep(wait)
        _last_req_ts = time.perf_counter()


def _post(url: str, payload: dict, retries: int = 8) -> tuple[dict, float]:
    """POST with pacing and exponential backoff; returns (json_body, single_call_latency_s)."""
    err = None
    for i in range(retries):
        _pace()
        t0 = time.perf_counter()
        try:
            r = requests.post(
                url,
                json=payload,
                timeout=(12, 60),
                headers={"Authorization": f"Bearer {_key()}", "Accept": "application/json"},
            )
        except (requests.Timeout, requests.ConnectionError) as e:
            err = e
            time.sleep(min(25.0, 2.0 * (1.6 ** i)))
            continue
        elapsed = time.perf_counter() - t0
        if r.status_code == 429 or r.status_code >= 500:
            ra = r.headers.get("Retry-After")
            wait_s = float(ra) if (ra and ra.replace(".", "", 1).isdigit()) else min(30.0, 2.0 * (1.7 ** i))
            err = f"HTTP {r.status_code}: {r.text[:200]}"
            time.sleep(wait_s)
            continue
        if not r.ok:
            raise RuntimeError(f"{url} -> {r.status_code}: {r.text[:400]}")
        return r.json(), elapsed
    raise RuntimeError(f"{url} failed after {retries} retries: {err}")


# ---------------------------------------------------------------- chat / VLM
def chat(
    messages,
    model=C.PLANNER_MODEL,
    params_b=C.PLANNER_PARAMS_B,
    temperature=0.3,
    max_tokens=1500,
    tag="chat",
    mock_fn=None,
) -> str:
    mock = is_mock()
    if mock:
        t0 = time.perf_counter()
        text = mock_fn(messages) if mock_fn else "{}"
        elapsed = time.perf_counter() - t0
        usage = {"prompt_tokens": 420, "completion_tokens": max(20, len(text) // 4)}
    else:
        out, elapsed = _post(
            f"{C.LLM_BASE}/chat/completions",
            {
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )
        text = out["choices"][0]["message"]["content"] or ""
        usage = out.get("usage", {}) or {}
    toks = usage.get("prompt_tokens", 0) + usage.get("completion_tokens", 0)
    trace({
        "kind": tag,
        "model": model,
        "latency_s": round(elapsed, 3),
        "tokens": toks,
        "cu": round(C.llm_cu(params_b, toks), 3),
        "mock": mock,
    })
    return text


def img_to_data_url(img: Image.Image, max_side: int = 768) -> str:
    im = img.copy()
    im.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    im.convert("RGB").save(buf, "JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


# ---------------------------------------------------------------- images
class ImageFailed(RuntimeError):
    def __init__(self, msg: str, finish_reason: str | None = None):
        super().__init__(msg)
        self.finish_reason = finish_reason or "UNKNOWN"


def generate_image(prompt: str, tier: str, seed: int = 0, meta: dict | None = None) -> Image.Image:
    spec = C.IMAGE_TIERS[tier]
    mock = is_mock()
    if mock:
        # Simulate cheap endpoint false-positive CONTENT_FILTERED on Bengaluru scooter story
        # so offline tests exercise the Reliability Cascade end to end.
        if tier == "cheap" and "scooter" in prompt.lower() and "monsoon" in prompt.lower():
            trace({
                "kind": "image_error",
                "tier": tier,
                "model": spec["model"],
                "finish": "CONTENT_FILTERED",
                "mock": True,
                **(meta or {}),
            })
            raise ImageFailed(f"{tier}: CONTENT_FILTERED (mock)", finish_reason="CONTENT_FILTERED")
        img = _mock_image(prompt, tier, seed)
        elapsed = 0.08 if tier == "cheap" else 0.16
    else:
        payload = {"prompt": prompt, "width": C.IMG_W, "height": C.IMG_H, **spec["payload"]}
        img = None
        elapsed = 0.0
        last_finish = "UNKNOWN"
        for attempt in range(2):
            out, call_s = _post(f"{C.GENAI_BASE}/{spec['model']}", payload)
            art = (out.get("artifacts") or [{}])[0]
            last_finish = art.get("finishReason") or "UNKNOWN"
            try:
                raw_b64 = art.get("base64", "")
                if not raw_b64:
                    raise ValueError("empty base64")
                img = Image.open(io.BytesIO(base64.b64decode(raw_b64))).convert("RGB")
                elapsed = call_s
                break
            except Exception:
                trace({
                    "kind": "image_error",
                    "tier": tier,
                    "model": spec["model"],
                    "finish": last_finish,
                    "mock": False,
                    **(meta or {}),
                })
                # Don't waste retries on deterministic CONTENT_FILTERED after 2 attempts
        if img is None:
            raise ImageFailed(f"{tier}: no decodable image ({last_finish})", finish_reason=last_finish)

    trace({
        "kind": "image",
        "tier": tier,
        "model": spec["model"],
        "latency_s": round(elapsed, 3),
        "cu": round(C.image_cu(tier), 3),
        "mock": mock,
        **(meta or {}),
    })
    return img


def _mock_image(prompt: str, tier: str, seed: int) -> Image.Image:
    """Synthetic keyframe. Premium = sharper detail; title prompts get cleaner lettering on premium."""
    h = int(hashlib.md5(prompt.encode()).hexdigest(), 16)
    rnd = random.Random(h + seed)
    w, hgt = C.IMG_W // 2, C.IMG_H // 2
    base = tuple(rnd.randint(35, 195) for _ in range(3))
    img = Image.new("RGB", (w, hgt), base)
    d = ImageDraw.Draw(img)
    n = 42 if tier == "premium" else 10
    for _ in range(n):
        x, y = rnd.randint(0, w), rnd.randint(0, hgt)
        r = rnd.randint(8, 65)
        col = tuple(max(0, min(255, c + rnd.randint(-55, 55))) for c in base)
        d.ellipse([x - r, y - r, x + r, y + r], fill=col)
    if tier == "cheap":
        img = img.filter(ImageFilter.GaussianBlur(2.5))
    d = ImageDraw.Draw(img)
    d.text((12, 12), f"[mock {tier}] " + prompt[:55], fill=(255, 255, 255))
    img = img.resize((C.IMG_W, C.IMG_H))
    img.info["mock_tier"] = tier
    return img
