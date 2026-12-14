"""Model catalog and cost model.

Cost is measured in *compute units* (CU), a transparent proxy rather than a
price: the hosted build.nvidia.com trial bills credits per request, which says
nothing about real serving cost. CU approximates relative GPU work:

  image CU = params(B) x denoising steps x passes/step x megapixels
  LLM/VLM CU = active params(B) x tokens / 1000

Swap these for $/call numbers if you deploy on a priced endpoint.
"""
import os

LLM_BASE = os.getenv("NV_LLM_BASE", "https://integrate.api.nvidia.com/v1")
GENAI_BASE = os.getenv("NV_GENAI_BASE", "https://ai.api.nvidia.com/v1/genai")

PLANNER_MODEL = os.getenv("DOB_PLANNER", "nvidia/nemotron-3.5-lightning-30b-a3b")
PLANNER_PARAMS_B = float(os.getenv("DOB_PLANNER_B", "3"))

JUDGE_MODEL = os.getenv("DOB_JUDGE", "nvidia/nemotron-3.5-super-vl-120b-a12b")
JUDGE_PARAMS_B = float(os.getenv("DOB_JUDGE_B", "12"))

# Image tiers the router chooses between.
IMAGE_TIERS = {
    # Both are FLUX "klein"-class models; params assumed equal (4B), so cost is
    # driven by denoising passes: steps x 2 when classifier-free guidance is on.
    "cheap": {
        "model": "black-forest-labs/flux.2-klein-4b",
        "params_b": 4, "steps": 4, "passes_per_step": 1,
        "payload": {"steps": 4},
    },
    "premium": {
        "model": "black-forest-labs/flux-3-image-klein",
        "params_b": 4, "steps": 50, "passes_per_step": 2,
        "payload": {"steps": 50, "cfg_scale": 3.5},
    },
}
IMG_W, IMG_H = 1024, 576  # 16:9 keyframes


def image_cu(tier: str) -> float:
    t = IMAGE_TIERS[tier]
    return t["params_b"] * t["steps"] * t["passes_per_step"] * (IMG_W * IMG_H / 1e6)


def llm_cu(params_b: float, tokens: int) -> float:
    return params_b * tokens / 1000
