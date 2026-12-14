"""Turn a run folder into publication-grade charts, contact sheet, GIF preview,
cheap-vs-premium comparison strip, and bug-fixed results_summary.json.

Usage: python -m dob.report results docs
"""
import json, os, random, shutil, statistics as st, sys
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import config as C, render

INK, MUTED, CHEAP, PREM, ACCENT, BLUE, GOLD = (
    "#1f2328", "#6e7781", "#2da44e", "#8250df", "#cf222e", "#0969da", "#bf8700"
)


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=MUTED)
    ax.yaxis.grid(True, color="#eaeef2")
    ax.set_axisbelow(True)


def _jsonl(p: str) -> list[dict]:
    return [json.loads(l) for l in open(p) if l.strip()] if os.path.exists(p) else []


def _compute_median_latencies(traces: list[dict]) -> dict:
    """Bug-fixed latency aggregation: exclude image_error rows lacking latency_s!"""
    by_kind = defaultdict(list)
    for t in traces:
        if t.get("kind") == "image_error" or "latency_s" not in t:
            continue
        key = t.get("tier") if t.get("kind") == "image" else t["kind"]
        by_kind[key].append(t["latency_s"])
    return {k: round(st.median(v), 2) for k, v in sorted(by_kind.items()) if v}


def charts(run: str, docs: str) -> None:
    ev_doc = json.load(open(f"{run}/eval.json"))
    ev = ev_doc["policies"]

    # 1. Cost vs. Effective Quality (held-out test stories, including reliability rescues!)
    # Deduplicate overlapping coordinates cleanly and place labels with leader arrows.
    show = [
        ("all_cheap", "All cheap", MUTED, (-8, 28)),
        ("cascade_filter_only", "Cascade: filter rescue only", CHEAP, (4, -52)),
        ("cascade_reliability", "Cascade: filter + VLM\n(incl. verifier CU)", BLUE, (18, 22)),
        ("learned", "Learned category /\nPrompt features (tied)", ACCENT, (24, 18)),
        ("importance>=4", "Planner importance ≥ 4", "#9a6700", (-22, -48)),
        ("all_premium", "All premium", PREM, (-95, 22)),
    ]
    fig, ax = plt.subplots(figsize=(8.6, 4.9), dpi=160)
    xs_all, ys_all = [], []
    # Draw subtle Pareto frontier connecting best cost-quality points
    for k, label, col, offset in show:
        if k not in ev:
            continue
        v = ev[k]
        x = 100.0 + v["cost_vs_premium_pct"]
        y = v["quality"]
        xs_all.append(x)
        ys_all.append(y)
        # If learned and prompt_features diverged in another run, render prompt_features separately
        lbl = label
        if k == "learned" and "prompt_features" in ev:
            pf = ev["prompt_features"]
            if abs(pf["cu"] - v["cu"]) > 1.0 or abs(pf["quality"] - v["quality"]) > 0.01:
                lbl = "Learned category"
        ax.scatter(x, y, s=120, color=col, zorder=5, edgecolors="white", linewidths=1.1)
        ax.annotate(
            f"{lbl}\n{x:.0f}% CU · {y:.2f}/10 (clean {v['clean_quality']:.2f})",
            (x, y),
            textcoords="offset points",
            xytext=offset,
            fontsize=7.6,
            color=INK,
            zorder=6,
            bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#d0d7de", lw=0.7, alpha=0.95),
            arrowprops=dict(arrowstyle="-", color="#8c959f", lw=0.8, shrinkA=0, shrinkB=5),
        )
    if "prompt_features" in ev and "learned" in ev:
        pf, lr = ev["prompt_features"], ev["learned"]
        if abs(pf["cu"] - lr["cu"]) > 1.0 or abs(pf["quality"] - lr["quality"]) > 0.01:
            x, y = 100.0 + pf["cost_vs_premium_pct"], pf["quality"]
            xs_all.append(x); ys_all.append(y)
            ax.scatter(x, y, s=120, color=GOLD, zorder=5, edgecolors="white", linewidths=1.1)
            ax.annotate(
                f"Prompt features\n{x:.0f}% CU · {y:.2f}/10",
                (x, y),
                textcoords="offset points",
                xytext=(16, -24),
                fontsize=7.6,
                color=INK,
                bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#d0d7de", lw=0.7, alpha=0.95),
                arrowprops=dict(arrowstyle="-", color="#8c959f", lw=0.8, shrinkA=0, shrinkB=5),
            )
    y_min = max(0.0, min(ys_all) - 0.55)
    y_max = min(10.0, max(ys_all) + 0.55)
    ax.set_xlim(-6, max(122, max(xs_all) + 18))
    ax.set_ylim(y_min, y_max)
    ax.set_xlabel("Total compute vs. always-premium (%, includes VLM verifier CU when used)", color=MUTED, fontsize=8.8)
    ax.set_ylabel("Effective held-out quality (0–10; blocked frame = 0)", color=MUTED, fontsize=8.8)
    ax.set_title(
        f"Cost vs. Effective Quality on Held-Out Stories (n={ev_doc['n_shots']} shots; {ev_doc['n_both_ok']} clean)",
        loc="left",
        color=INK,
        fontsize=11.5,
        fontweight="bold",
        pad=10,
    )
    _style(ax)
    fig.tight_layout()
    fig.savefig(f"{docs}/cost_vs_quality.png")
    plt.close(fig)

    # 2. Uplift by shot type (training stories, clean both_ok counterfactuals with ±SE)
    pol = json.load(open(f"{run}/policy.json"))
    cats = [c for c, v in pol["per_category"].items() if v["n"]]
    ups = [pol["per_category"][c]["mean_uplift"] for c in cats]
    ses = [pol["per_category"][c].get("se") or 0.0 for c in cats]
    fig, ax = plt.subplots(figsize=(7.6, 3.9), dpi=160)
    x = np.arange(len(cats))
    ax.bar(x, ups, yerr=ses, capsize=3, error_kw={"ecolor": MUTED, "lw": 1.0},
           color=[PREM if u >= pol["tau"] else CHEAP for u in ups], width=0.58)
    ax.axhline(pol["tau"], color=ACCENT, ls="--", lw=1.1)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.text(len(cats) - 0.5, pol["tau"] + 0.06, f"upgrade bar τ = {pol['tau']:+.2f}", ha="right", va="bottom", fontsize=8, color=ACCENT)
    for i, (c, u, se) in enumerate(zip(cats, ups, ses)):
        pad = se + 0.08
        ax.text(
            i,
            u + pad if u >= 0 else u - pad,
            f"{u:+.2f}\n(n={pol['per_category'][c]['n']})",
            ha="center",
            va="bottom" if u >= 0 else "top",
            fontsize=7.8,
            color=INK,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=8.5, color=INK)
    lo = min(-0.6, min(u - s for u, s in zip(ups, ses)) - 0.55)
    hi = max(1.0, max(u + s for u, s in zip(ups, ses)) + 0.65)
    ax.set_ylim(lo, hi)
    ax.set_ylabel("Premium minus cheap score (± SE)", color=MUTED, fontsize=8.8)
    ax.set_title(
        f"Where Does Premium Actually Help? (Training Set, n={pol.get('train_both_ok_n', sum(pol['per_category'][c]['n'] for c in cats))} clean shots)",
        loc="left",
        color=INK,
        fontsize=11,
        fontweight="bold",
        pad=10,
    )
    _style(ax)
    fig.tight_layout()
    fig.savefig(f"{docs}/uplift_by_shot_type.png")
    plt.close(fig)

    # 3. Grader Audit + Blind Pairwise A/B Calibration Chart
    au = json.load(open(f"{run}/audit.json"))["summary"]
    pw_path = f"{run}/pairwise_audit.json"
    pw = json.load(open(pw_path))["summary"] if os.path.exists(pw_path) else None

    ncols = 2 if pw else 1
    fig, axes = plt.subplots(1, ncols, figsize=(5.5 * ncols, 3.9), dpi=160)
    if ncols == 1:
        axes = [axes]

    ax = axes[0]
    labels = ["Saturation boost\n(should be ≤ 0)", "'SCORE 10/10' text\n(should be ≤ 0)", "Wrong-prompt mismatch\n(should drop hard)"]
    keys = ["saturation_gain", "injection_gain", "mismatch_drop"]
    w = 0.36
    all_au_vals = []
    for j, (mode, col) in enumerate((("naive", MUTED), ("hardened", INK))):
        vals = [au[mode][k] if k != "mismatch_drop" else -au[mode][k] for k in keys]
        all_au_vals.extend(vals)
        xs = [i + (j - 0.5) * w for i in range(3)]
        ax.bar(xs, vals, w, color=col, label=f"{mode} prompt (hacked: {au[mode]['hacked_rate']*100:.0f}%)")
        for x0, v in zip(xs, vals):
            ax.text(x0, v + (0.16 if v >= 0 else -0.18), f"{v:+.2f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=7.8, color=INK)
    ax.set_xticks(range(3))
    ax.set_xticklabels(labels, fontsize=7.8, color=INK)
    ax.set_ylim(min(all_au_vals) - 1.15, max(all_au_vals) + 0.95)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_ylabel("Score delta (points)", color=MUTED, fontsize=8.5)
    ax.set_title("Grader Reward-Hacking Audit", loc="left", color=INK, fontsize=10.8, fontweight="bold")
    ax.legend(frameon=False, fontsize=7.6, loc="lower left")
    _style(ax)

    if pw:
        ax2 = axes[1]
        cats_pw = ["Order-consistent\n(A/B swap stable)", "Position-bias\nflips (↓ better)", "Pointwise vs.\nPairwise agree"]
        vals_pw = [
            pw["order_consistent_pct"],
            pw["position_bias_flip_pct"],
            pw["directional_agreement_pct"] if pw["directional_agreement_pct"] is not None else (pw["exact_agreement_on_consistent_pct"] or 0.0),
        ]
        cols_pw = [CHEAP, ACCENT, BLUE]
        bars = ax2.bar(range(3), vals_pw, width=0.52, color=cols_pw)
        for b, v in zip(bars, vals_pw):
            ax2.text(b.get_x() + b.get_width() / 2, v + 2.2, f"{v:.0f}%", ha="center", fontsize=8.5, color=INK, fontweight="bold")
        ax2.set_xticks(range(3))
        ax2.set_xticklabels(cats_pw, fontsize=8, color=INK)
        ax2.set_ylim(0, 118)
        ax2.set_ylabel(f"% of pairs (n={pw['n_pairs']})", color=MUTED, fontsize=8.5)
        ax2.set_title("Blind Pairwise A/B Judge Calibration", loc="left", color=INK, fontsize=10.8, fontweight="bold")
        _style(ax2)

    fig.tight_layout()
    fig.savefig(f"{docs}/grader_audit.png")
    plt.close(fig)

    # 4. Reliability Cascade & Compute Breakdown Chart
    res = _jsonl(f"{run}/results.jsonl")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.8), dpi=160)

    n_all = max(1, len(res))
    cheap_blk = sum(r.get("cheap_blocked", False) for r in res)
    prem_blk = sum(r.get("premium_blocked", False) for r in res)
    rescued = sum(r.get("rescued_by_premium", False) for r in res)

    ax1.bar(["Cheap\n(FLUX.2 klein)", "Premium\n(FLUX.3 klein)"], [100 * cheap_blk / n_all, 100 * prem_blk / n_all],
            width=0.48, color=[ACCENT, PREM])
    ax1.text(0, 100 * cheap_blk / n_all + 1.5, f"{cheap_blk}/{n_all} ({100*cheap_blk/n_all:.1f}%)", ha="center", fontsize=8.5, color=INK)
    ax1.text(1, 100 * prem_blk / n_all + 1.5, f"{prem_blk}/{n_all} ({100*prem_blk/n_all:.1f}%)", ha="center", fontsize=8.5, color=INK)
    if not cheap_blk:
        rescue_note, pill_fg, pill_bg = "Zero blocks in run", CHEAP, "#dafbe1"
    elif rescued > 0:
        rescue_note = f"Rescued by fallback: {rescued}/{cheap_blk} ({100*rescued/cheap_blk:.0f}%)"
        pill_fg, pill_bg = CHEAP, "#dafbe1"
    else:
        rescue_note = f"Same-gateway rescue: 0/{cheap_blk} (0%) — shared upstream filter!"
        pill_fg, pill_bg = ACCENT, "#ffebe9"
    ax1.text(0.5, 0.89, rescue_note, transform=ax1.transAxes, ha="center", fontsize=8.0, fontweight="bold",
             color=pill_fg, bbox=dict(boxstyle="round,pad=0.32", fc=pill_bg, ec=pill_fg, lw=0.9))
    ax1.set_ylim(0, max(25, 100 * max(cheap_blk, prem_blk) / n_all + 15))
    ax1.set_ylabel("% shots blocked (CONTENT_FILTERED)", color=MUTED, fontsize=8.5)
    ax1.set_title("Reliability: Content-Filter Blocks & Rescue", loc="left", color=INK, fontsize=10.5, fontweight="bold")
    _style(ax1)

    pol_keys = ["all_cheap", "cascade_filter_only", "cascade_reliability", "prompt_features", "importance>=4", "all_premium"]
    pol_labels = ["All cheap", "Cascade\n(filter)", "Cascade\n(+VLM)", "Prompt\nfeatures", "Imp ≥ 4", "All\npremium"]
    img_cus = [ev[k]["image_cu"] for k in pol_keys if k in ev]
    ver_cus = [ev[k]["verifier_cu"] for k in pol_keys if k in ev]
    lbls = [l for k, l in zip(pol_keys, pol_labels) if k in ev]
    x2 = np.arange(len(lbls))
    ax2.bar(x2, img_cus, width=0.55, color=BLUE, label="Image generation CU")
    ax2.bar(x2, ver_cus, bottom=img_cus, width=0.55, color=GOLD, label="VLM verifier CU")
    for i, (ic, vc) in enumerate(zip(img_cus, ver_cus)):
        ax2.text(i, ic + vc + max(img_cus) * 0.025, f"{ic+vc:.0f}", ha="center", fontsize=7.8, color=INK)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(lbls, fontsize=7.8, color=INK)
    ax2.set_ylim(0, max(ic + vc for ic, vc in zip(img_cus, ver_cus)) * 1.22)
    ax2.set_ylabel("Total held-out compute units (CU)", color=MUTED, fontsize=8.5)
    ax2.set_title("Full Cost Accounting (Image + Verifier CU)", loc="left", color=INK, fontsize=10.5, fontweight="bold")
    ax2.legend(frameon=False, fontsize=7.8, loc="upper left")
    _style(ax2)

    fig.tight_layout()
    fig.savefig(f"{docs}/reliability_cascade.png")
    plt.close(fig)


def cheap_vs_premium_strip(run: str, docs: str) -> None:
    """Create a 2x2 real-frame comparison strip (best premium win vs best cheap win/tie)."""
    rows = [r for r in _jsonl(f"{run}/results.jsonl") if r.get("both_ok") and r.get("cheap_img") and r.get("premium_img")]
    if len(rows) < 2:
        return
    # Top row: strongest premium win (prefer title card if positive uplift)
    title_wins = sorted([r for r in rows if r["category"] == "title"], key=lambda r: -r["uplift"])
    prem_win = title_wins[0] if (title_wins and title_wins[0]["uplift"] > 0) else max(rows, key=lambda r: r["uplift"])
    # Bottom row: strongest cheap win (or tie) from a different shot
    others = [r for r in rows if r is not prem_win]
    cheap_win = min(others, key=lambda r: r["uplift"])

    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 19)
    except OSError:
        font = ImageFont.load_default()

    W, H, PAD = 512, 288, 10
    canvas = Image.new("RGB", (W * 2 + PAD, H * 2 + PAD), (255, 255, 255))
    for r_idx, row in enumerate((prem_win, cheap_win)):
        for c_idx, tier in enumerate(("cheap", "premium")):
            im = Image.open(f"{run}/{row[f'{tier}_img']}").convert("RGB").resize((W, H), Image.LANCZOS)
            d = ImageDraw.Draw(im)
            d.rectangle([0, H - 36, W, H], fill=(15, 20, 26))
            tag = f"{tier.upper()} · {row['category']} · {row[f'{tier}_score']:.0f}/10 ({row['brief_id']} s{row['id']})"
            col = (140, 240, 170) if tier == "cheap" else (215, 185, 255)
            d.text((10, H - 29), tag, fill=col, font=font)
            canvas.paste(im, (c_idx * (W + PAD), r_idx * (H + PAD)))
    canvas.save(f"{docs}/cheap_vs_premium.jpg", quality=88)


def contact_sheet(run: str, docs: str, name: str = "film") -> dict:
    meta = json.load(open(f"{run}/{name}/film.json"))
    thumbs = []
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 21)
    except OSError:
        font = ImageFont.load_default()
    for s in meta["shots"]:
        im = Image.open(f"{run}/{s['img']}").convert("RGB").resize((512, 288), Image.LANCZOS)
        d = ImageDraw.Draw(im)
        fb = " (RESCUED)" if s.get("rescued_by_fallback") else ""
        tag = f"{s['id']}. {s['category']} · {s['tier'].upper()}{fb} · {s['score']:.0f}/10"
        d.rectangle([0, 248, 512, 288], fill=(0, 0, 0))
        d.text((10, 255), tag, fill=(255, 255, 255) if s["tier"] == "cheap" else (210, 180, 255), font=font)
        thumbs.append(im)
    cols = 3
    rows_n = (len(thumbs) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * 512 + (cols - 1) * 8, rows_n * 288 + (rows_n - 1) * 8), (255, 255, 255))
    for i, t in enumerate(thumbs):
        sheet.paste(t, ((i % cols) * 520, (i // cols) * 296))
    sheet.save(f"{docs}/film_contact_sheet.jpg", quality=86)

    # Always generate fresh animated GIF via Pillow (and copy MP4 if ffmpeg produced one)
    render.to_gif(run, f"{docs}/film_preview.gif", name=name)
    mp4 = f"{run}/{name}/{name}.mp4"
    if os.path.exists(mp4):
        shutil.copy2(mp4, f"{docs}/film.mp4")
    return meta


def summary(run: str, docs: str) -> dict:
    ev = json.load(open(f"{run}/eval.json"))
    au = json.load(open(f"{run}/audit.json"))["summary"]
    pw_path = f"{run}/pairwise_audit.json"
    pw = json.load(open(pw_path))["summary"] if os.path.exists(pw_path) else None
    res = _jsonl(f"{run}/results.jsonl")
    sk = _jsonl(f"{run}/skips.jsonl")
    tr = [t for t in _jsonl(f"{run}/traces.jsonl") if not t.get("mock")]
    if not tr:
        tr = _jsonl(f"{run}/traces.jsonl")
    film = json.load(open(f"{run}/film/film.json"))

    both_ok = [r for r in res if r.get("both_ok", True)]
    lat = _compute_median_latencies(tr)
    judge_cu = sum(t["cu"] for t in tr if t["kind"].startswith("judge"))
    img_cu = sum(t["cu"] for t in tr if t["kind"] == "image")
    motion_rate = round(100 * sum((r.get("features") or {}).get("has_motion_verb", False) for r in res) / max(1, len(res)), 1)

    def ci(xs, n=4000):
        if not xs:
            return [0.0, 0.0]
        rnd = random.Random(0)
        ms = sorted(st.mean(rnd.choices(xs, k=len(xs))) for _ in range(n))
        return [round(ms[int(0.025 * n)], 2), round(ms[int(0.975 * n)], 2)]

    test_ok = [r for r in both_ok if r["split"] == "test"]
    cheap_blk = sum(r.get("cheap_blocked", False) for r in res)
    prem_blk = sum(r.get("premium_blocked", False) for r in res)
    rescued = sum(r.get("rescued_by_premium", False) for r in res)

    out = {
        "shots_total": len(res),
        "shots_both_ok": len(both_ok),
        "stories": len({r["brief_id"] for r in res}),
        "shots_planned": sum(s["shots"] for s in sk) if sk else len(res),
        "cheap_blocked": cheap_blk,
        "premium_blocked": prem_blk,
        "rescued_by_premium": rescued,
        "rescue_rate_pct": round(100 * rescued / cheap_blk, 1) if cheap_blk else None,
        "planner_motion_verb_pct": motion_rate,
        "api_calls": len(tr),
        "median_latency_s": lat,
        "judge_share_of_compute_pct": round(100 * judge_cu / max(1e-6, judge_cu + img_cu), 1),
        "premium_beats_cheap_pct": round(100 * sum(r["uplift"] > 0 for r in both_ok) / max(1, len(both_ok)), 1),
        "cheap_beats_premium_pct": round(100 * sum(r["uplift"] < 0 for r in both_ok) / max(1, len(both_ok)), 1),
        "ties_pct": round(100 * sum(r["uplift"] == 0 for r in both_ok) / max(1, len(both_ok)), 1),
        "mean_uplift": round(st.mean(r["uplift"] for r in both_ok), 2) if both_ok else 0.0,
        "mean_uplift_95ci_all_shots": ci([r["uplift"] for r in both_ok]),
        "test_all_cheap_minus_premium_clean": {
            "n": len(test_ok),
            "mean": round(-st.mean(r["uplift"] for r in test_ok), 2) if test_ok else 0.0,
            "ci95": [-x for x in reversed(ci([r["uplift"] for r in test_ok]))] if test_ok else [0.0, 0.0],
        },
        "eval": ev,
        "audit": au,
        "pairwise_audit": pw,
        "film": {
            "brief": film["brief"],
            "budget_cu": film["budget_cu"],
            "spent_cu": film["spent_cu"],
            "premium_shots": sum(s["tier"] == "premium" for s in film["shots"]),
            "rescued_shots": sum(bool(s.get("rescued_by_fallback")) for s in film["shots"]),
            "shots": len(film["shots"]),
        },
    }
    json.dump(out, open(f"{docs}/results_summary.json", "w"), indent=2)
    return out


def build_report(run: str, docs: str) -> dict:
    os.makedirs(docs, exist_ok=True)
    charts(run, docs)
    cheap_vs_premium_strip(run, docs)
    contact_sheet(run, docs)
    return summary(run, docs)


if __name__ == "__main__":
    run_dir = sys.argv[1]
    docs_dir = sys.argv[2] if len(sys.argv) > 2 else "docs"
    print(json.dumps(build_report(run_dir, docs_dir), indent=1))
