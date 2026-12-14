"""Thin NVIDIA API client (build.nvidia.com) with a mock mode and trace logging.

Every call appends one JSON line to the active trace file: what was called,
latency, tokens, compute units. Those traces are what the learner mines later.

Set DOB_MOCK=1 to run offline (no key, no credits) with synthetic outputs.
"""
import base64, io, json, os, random, time, hashlib
import requests
from PIL import Image, ImageDraw, ImageFilter

from . import config as C

MOCK = os.getenv("DOB_MOCK", "0") == "1"
_trace_path = None
import threading
_lock = threading.Lock()


def set_trace(path):
    global _trace_path
    _trace_path = path
    os.makedirs(os.path.dirname(path), exist_ok=True)


def trace(event: dict):
    event["ts"] = time.time()
    if _trace_path:
        with _lock, open(_trace_path, "a") as f:
            f.write(json.dumps(event) + "\n")


def _key():
    k = os.getenv("NVIDIA_API_KEY")
    if not k:
        raise SystemExit("Set NVIDIA_API_KEY (or DOB_MOCK=1 for offline mode).")
    return k


def _post(url, payload, retries=5):
    err = None
    for i in range(retries):
        try:
            r = requests.post(url, json=payload, timeout=(10, 40), headers={
                "Authorization": f"Bearer {_key()}", "Accept": "application/json"})
        except (requests.Timeout, requests.ConnectionError) as e:
            err = e; time.sleep(3 * (i + 1)); continue  # hosted endpoints occasionally hang
        if r.status_code == 429 or r.status_code >= 500:
            err = r.text[:200]; time.sleep(2 ** i * 3)  # free tier is ~40 RPM
            continue
        if not r.ok:
            raise RuntimeError(f"{url} -> {r.status_code}: {r.text[:400]}")
        return r.json()
    raise RuntimeError(f"{url} failed after {retries} retries: {err}")


# ---------------------------------------------------------------- chat / VLM
def chat(messages, model=C.PLANNER_MODEL, params_b=C.PLANNER_PARAMS_B,
         temperature=0.4, max_tokens=1500, tag="chat", mock_fn=None):
    t0 = time.time()
    if MOCK:
        text = mock_fn(messages) if mock_fn else "{}"
        usage = {"prompt_tokens": 400, "completion_tokens": len(text) // 4}
    else:
        out = _post(f"{C.LLM_BASE}/chat/completions", {
            "model": model, "messages": messages, "temperature": temperature,
            "max_tokens": max_tokens, "chat_template_kwargs": {"enable_thinking": False}})
        text = out["choices"][0]["message"]["content"] or ""
        usage = out.get("usage", {}) or {}
    toks = usage.get("prompt_tokens", 0) + usage.get("completion_tokens", 0)
    trace({"kind": tag, "model": model, "latency_s": round(time.time() - t0, 3),
           "tokens": toks, "cu": round(C.llm_cu(params_b, toks), 3), "mock": MOCK})
    return text


def img_to_data_url(img: Image.Image, max_side=768):
    im = img.copy()
    im.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    im.convert("RGB").save(buf, "JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


# ---------------------------------------------------------------- images
class ImageFailed(RuntimeError):
    pass


def generate_image(prompt, tier, seed=0, meta=None):
    spec = C.IMAGE_TIERS[tier]
    t0 = time.time()
    if MOCK:
        img = _mock_image(prompt, tier, seed)
    else:
        payload = {"prompt": prompt, "width": C.IMG_W, "height": C.IMG_H,
                   **spec["payload"]}  # hosted endpoints don't accept a seed
        img = None
        for attempt in range(3):
            out = _post(f"{C.GENAI_BASE}/{spec['model']}", payload)
            art = (out.get("artifacts") or [{}])[0]
            try:
                img = Image.open(io.BytesIO(base64.b64decode(art.get("base64", "")))).convert("RGB")
                break
            except Exception:
                trace({"kind": "image_error", "tier": tier, "finish": art.get("finishReason"), **(meta or {})})
        if img is None:
            raise ImageFailed(f"{tier}: no decodable image ({art.get('finishReason')})")
    trace({"kind": "image", "tier": tier, "model": spec["model"],
           "latency_s": round(time.time() - t0, 3), "cu": round(C.image_cu(tier), 3),
           "mock": MOCK, **(meta or {})})
    return img


def _mock_image(prompt, tier, seed):
    """Synthetic keyframe. Premium = more detail; that is all a mock can say."""
    h = int(hashlib.md5(prompt.encode()).hexdigest(), 16)
    rnd = random.Random(h + seed)
    w, hgt = C.IMG_W // 2, C.IMG_H // 2
    base = tuple(rnd.randint(30, 200) for _ in range(3))
    img = Image.new("RGB", (w, hgt), base)
    d = ImageDraw.Draw(img)
    n = 40 if tier == "premium" else 8
    for _ in range(n):
        x, y = rnd.randint(0, w), rnd.randint(0, hgt)
        r = rnd.randint(8, 70)
        col = tuple(min(255, c + rnd.randint(-60, 60)) for c in base)
        d.ellipse([x - r, y - r, x + r, y + r], fill=col)
    if tier == "cheap":
        img = img.filter(ImageFilter.GaussianBlur(3))
    d = ImageDraw.Draw(img)
    d.text((10, 10), f"[mock {tier}] " + prompt[:60], fill=(255, 255, 255))
    return img.resize((C.IMG_W, C.IMG_H))
