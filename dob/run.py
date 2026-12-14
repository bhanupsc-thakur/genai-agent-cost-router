"""CLI.  python -m dob.run <step> [--out runs/live]

Steps: explore | learn | evaluate | audit | pairwise-audit | film | all
"""
import argparse, json, os
from . import nv, pipeline, render


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step")
    ap.add_argument("--out", default="runs/latest")
    ap.add_argument("--train", default="briefs/train.txt")
    ap.add_argument("--test", default="briefs/test.txt")
    ap.add_argument("--tau", type=float, default=0.25, help="min mean uplift to pay for premium")
    ap.add_argument("--brief", default="A lighthouse keeper's robot learns to paint the sea, ending at sunrise")
    ap.add_argument("--budget", type=float, default=900, help="compute-unit budget for film")
    ap.add_argument("--audit-n", type=int, default=8)
    ap.add_argument("--pairwise-n", type=int, default=10)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    nv.set_trace(f"{a.out}/traces.jsonl")
    read = lambda p: [l.strip() for l in open(p) if l.strip()]

    if a.step in ("explore", "all"):
        print("explore: train")
        pipeline.explore(read(a.train), a.out, "train")
        print("explore: test")
        pipeline.explore(read(a.test), a.out, "test")
    if a.step in ("learn", "all"):
        print(json.dumps(pipeline.learn(a.out, a.tau), indent=1))
    if a.step in ("evaluate", "all"):
        print(json.dumps(pipeline.evaluate(a.out), indent=1))
    if a.step in ("audit", "all"):
        print(json.dumps(pipeline.audit(a.out, a.audit_n), indent=1))
    if a.step in ("pairwise-audit", "all"):
        print(json.dumps(pipeline.pairwise_audit(a.out, a.pairwise_n), indent=1))
    if a.step in ("film", "all"):
        m = pipeline.film(a.brief, a.budget, a.out)
        print(f"film: spent {m['spent_cu']} / {m['budget_cu']} CU")
        print("media:", render.to_video(a.out))


if __name__ == "__main__":
    main()
