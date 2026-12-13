"""Model catalog and cost model.

Cost is measured in *compute units* (CU), a transparent proxy rather than a
price: the hosted build.nvidia.com trial bills credits per request, which says
nothing about real serving cost. CU approximates relative GPU work:

  image CU = params(B) x denoising steps x megapixels
  LLM/VLM CU = params(B) x tokens / 1000

Swap these for $/call numbers if you deploy on a priced endpoint.
"""
import os

LLM_BASE = os.getenv("NV_LLM_BASE", "https://integrate.api.nvidia.com/v1")
GENAI_BASE = os.getenv("NV_GENAI_BASE", "https://ai.api.nvidia.com/v1/genai")

PLANNER_MODEL = os.getenv("DOB_PLANNER", "nvidia/llama-3.3-nemotron-super-49b-v1.5")
PLANNER_PARAMS_B = float(os.getenv("DOB_PLANNER_B", "49"))

JUDGE_MODEL = os.getenv("DOB_JUDGE", "meta/llama-3.2-90b-vision-instruct")
JUDGE_PARAMS_B = float(os.getenv("DOB_JUDGE_B", "90"))

# Image tiers the router chooses between.
IMAGE_TIERS = {
    "cheap": {
        "model": "black-forest-labs/flux.1-schnell",
        "params_b": 12, "steps": 4,
        "payload": {"steps": 4},
    },
    "premium": {
        "model": "black-forest-labs/flux.1-dev",
        "params_b": 12, "steps": 30,
        "payload": {"mode": "base", "cfg_scale": 3.5, "steps": 30},
    },
}
IMG_W, IMG_H = 1024, 576  # 16:9 keyframes


def image_cu(tier: str) -> float:
    t = IMAGE_TIERS[tier]
    return t["params_b"] * t["steps"] * (IMG_W * IMG_H / 1e6)


def llm_cu(params_b: float, tokens: int) -> float:
    return params_b * tokens / 1000
