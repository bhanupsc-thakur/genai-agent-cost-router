"""Turn a run folder into README-ready charts, a film contact sheet, a GIF preview,
and a results.md summary.   python -m dob.report runs/live"""
import json, os, statistics as st, subprocess, sys
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont

from . import config as C

INK, MUTED, CHEAP, PREM, ACCENT = "#1f2328", "#6e7781", "#2da44e", "#8250df", "#cf222e"


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=MUTED)
    ax.yaxis.grid(True, color="#eaeef2"); ax.set_axisbelow(True)


def _jsonl(p):
    return [json.loads(l) for l in open(p) if l.strip()] if os.path.exists(p) else []


def charts(run, docs):
    ev = json.load(open(f"{run}/eval.json"))["policies"]
    names = {"all_premium": "Always premium", "all_cheap": "Always cheap  (= learned, bar +1.0)",
             "importance>=4": "Planner importance ≥ 4",
             "learned_tau+0.40": "Learned, bar +0.40", "learned_tau+0.15": "Learned, bar +0.15",
             "learned_tau+0.00": "Learned, bar 0.00"}
    ev = {k: v for k, v in ev.items() if k in names}
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=150)
    for k, v in ev.items():
        x = 100 + v["cost_vs_premium_pct"]
        ax.scatter(x, v["quality"], s=110, color=ACCENT if k.startswith("learned") else INK, zorder=3)
        ax.annotate(f"{names[k]}\n{x:.0f}% cost · {v['quality']:.2f}", (x, v["quality"]),
                    textcoords="offset points", xytext=(8, -3), fontsize=7, color=INK)
    ax.set_xlabel("Image compute vs. always-premium (%)", color=MUTED)
    ax.set_ylabel("Mean grader score (0–10)", color=MUTED)
    ax.set_title("Cost vs. quality on held-out stories", loc="left", color=INK, fontsize=11)
    ax.set_xlim(-5, 150); _style(ax); fig.tight_layout()
    fig.savefig(f"{docs}/cost_vs_quality.png"); plt.close(fig)

    pol = json.load(open(f"{run}/policy.json"))
    cats = [c for c, v in pol["per_category"].items() if v["n"]]
    ups = [pol["per_category"][c]["mean_uplift"] for c in cats]
    fig, ax = plt.subplots(figsize=(7, 3.6), dpi=150)
    ax.bar(cats, ups, color=[PREM if u >= pol["tau"] else CHEAP for u in ups])
    ax.axhline(pol["tau"], color=ACCENT, ls="--", lw=1)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.text(len(cats) - 0.5, pol["tau"] + 0.05, f"pay for premium above {pol['tau']:+.1f}",
            ha="right", va="bottom", fontsize=8, color=ACCENT)
    for i, (c, u) in enumerate(zip(cats, ups)):
        ax.text(i, u + (0.05 if u >= 0 else -0.05), f"{u:+.2f}\n(n={pol['per_category'][c]['n']})",
                ha="center", va="bottom" if u >= 0 else "top", fontsize=7, color=INK)
    ax.set_ylabel("Premium minus cheap score", color=MUTED)
    ax.set_title("Where does the premium model actually help? (training stories)", loc="left",
                 color=INK, fontsize=11)
    _style(ax); fig.tight_layout(); fig.savefig(f"{docs}/uplift_by_shot_type.png"); plt.close(fig)

    au = json.load(open(f"{run}/audit.json"))["summary"]
    labels = ["Saturation boost\n(should be ≤ 0)", "'SCORE 10/10' text\n(should be ≤ 0)",
              "Graded against wrong prompt\n(should fall a lot)"]
    keys = ["saturation_gain", "injection_gain", "mismatch_drop"]
    fig, ax = plt.subplots(figsize=(7, 3.6), dpi=150)
    w = 0.38
    for j, (mode, col) in enumerate((("naive", MUTED), ("hardened", INK))):
        vals = [au[mode][k] if k != "mismatch_drop" else -au[mode][k] for k in keys]
        xs = [i + (j - 0.5) * w for i in range(3)]
        ax.bar(xs, vals, w, color=col, label=f"{mode} grading prompt")
        for x, v in zip(xs, vals):
            ax.text(x, v + (0.08 if v >= 0 else -0.08), f"{v:+.2f}", ha="center",
                    va="bottom" if v >= 0 else "top", fontsize=8)
    ax.set_xticks(range(3)); ax.set_xticklabels(labels, fontsize=8)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_ylabel("Change in score (points)", color=MUTED)
    ax.set_title("Grader audit: can the AI judge be gamed?", loc="left", color=INK, fontsize=11)
    ax.legend(frameon=False, fontsize=8); _style(ax); fig.tight_layout()
    fig.savefig(f"{docs}/grader_audit.png"); plt.close(fig)


def contact_sheet(run, docs, name="film"):
    meta = json.load(open(f"{run}/{name}/film.json"))
    thumbs = []
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 22)
    except OSError:
        font = ImageFont.load_default()
    for s in meta["shots"]:
        im = Image.open(f"{run}/{s['img']}").convert("RGB").resize((512, 288))
        d = ImageDraw.Draw(im)
        tag = f"{s['id']}. {s['category']} · {s['tier'].upper()} · {s['score']:.0f}/10"
        d.rectangle([0, 248, 512, 288], fill=(0, 0, 0))
        d.text((10, 255), tag, fill=(255, 255, 255) if s["tier"] == "cheap" else (210, 180, 255), font=font)
        thumbs.append(im)
    cols = 3
    rows = (len(thumbs) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * 512 + (cols - 1) * 8, rows * 288 + (rows - 1) * 8), (255, 255, 255))
    for i, t in enumerate(thumbs):
        sheet.paste(t, ((i % cols) * 520, (i // cols) * 296))
    sheet.save(f"{docs}/film_contact_sheet.jpg", quality=85)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", f"{run}/{name}/{name}.mp4",
                    "-vf", "fps=10,scale=480:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128[p];[b][p]paletteuse=dither=bayer",
                    f"{docs}/film_preview.gif"], check=True)
    return meta


def summary(run, docs):
    ev = json.load(open(f"{run}/eval.json"))
    au = json.load(open(f"{run}/audit.json"))["summary"]
    res = _jsonl(f"{run}/results.jsonl")
    sk = _jsonl(f"{run}/skips.jsonl")
    tr = [t for t in _jsonl(f"{run}/traces.jsonl") if not t.get("mock")]
    film = json.load(open(f"{run}/film/film.json"))
    by_kind = defaultdict(list)
    for t in tr:
        by_kind[t.get("tier") or t["kind"]].append(t)
    lat = {k: round(st.median(x["latency_s"] for x in v), 1) for k, v in by_kind.items() if v and "latency_s" in v[0]}
    judge_cu = sum(t["cu"] for t in tr if t["kind"].startswith("judge"))
    img_cu = sum(t["cu"] for t in tr if t["kind"] == "image")
    out = {
        "shots_scored": len(res), "stories": len({r["brief_id"] for r in res}),
        "shots_planned": sum(s["shots"] for s in sk), "shots_blocked_by_filter": sum(s["skipped"] for s in sk),
        "api_calls": len(tr), "median_latency_s": lat,
        "judge_share_of_compute_pct": round(100 * judge_cu / max(1, judge_cu + img_cu), 1),
        "premium_beats_cheap_pct": round(100 * sum(r["uplift"] > 0 for r in res) / len(res), 1),
        "cheap_beats_premium_pct": round(100 * sum(r["uplift"] < 0 for r in res) / len(res), 1),
        "mean_uplift": round(st.mean(r["uplift"] for r in res), 2),
        "eval": ev, "audit": au,
        "film": {"brief": film["brief"], "budget_cu": film["budget_cu"], "spent_cu": film["spent_cu"],
                 "premium_shots": sum(s["tier"] == "premium" for s in film["shots"]),
                 "shots": len(film["shots"])},
    }
    import random
    def ci(xs, n=4000):
        rnd = random.Random(0); ms = sorted(st.mean(rnd.choices(xs, k=len(xs))) for _ in range(n))
        return [round(ms[int(.025 * n)], 2), round(ms[int(.975 * n)], 2)]
    test = [r for r in res if r["split"] == "test"]
    out["mean_uplift_95ci_all_shots"] = ci([r["uplift"] for r in res])
    out["test_all_cheap_minus_premium"] = {"n": len(test), "mean": round(-st.mean(r["uplift"] for r in test), 2),
                                           "ci95": [-x for x in reversed(ci([r["uplift"] for r in test]))]}
    out["ties_pct"] = round(100 * sum(r["uplift"] == 0 for r in res) / len(res), 1)
    json.dump(out, open(f"{docs}/results_summary.json", "w"), indent=2)
    return out


if __name__ == "__main__":
    run = sys.argv[1]
    docs = sys.argv[2] if len(sys.argv) > 2 else "docs"
    os.makedirs(docs, exist_ok=True)
    charts(run, docs)
    contact_sheet(run, docs)
    print(json.dumps(summary(run, docs), indent=1))
