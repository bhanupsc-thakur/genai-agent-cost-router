"""Offline unit tests for genai-agent-cost-router (latency bug fix, reliability cascade, prompts, pairwise)."""
import json
import os
import tempfile

from dob import agents, nv, pipeline, render, report


def test_latency_aggregation_ignores_image_error_first_row():
    """Regression test for dob/report.py:119 silent dropping of cheap median latency."""
    traces = [
        {"kind": "image_error", "tier": "cheap", "finish": "CONTENT_FILTERED"},
        {"kind": "image", "tier": "cheap", "latency_s": 8.2},
        {"kind": "image", "tier": "cheap", "latency_s": 10.0},
        {"kind": "image", "tier": "premium", "latency_s": 7.5},
        {"kind": "judge_hardened", "latency_s": 1.9},
    ]
    lat = report._compute_median_latencies(traces)
    assert "cheap" in lat
    assert lat["cheap"] == 9.1
    assert lat["premium"] == 7.5
    assert lat["judge_hardened"] == 1.9


def test_motion_verb_and_prompt_feature_extractors():
    assert agents.has_motion_verb("Slow dolly-in on a fox holding a lantern.") is True
    assert agents.has_motion_verb("Static wide establishing still of a fox holding a lantern.") is False

    f_title = agents.extract_prompt_features({
        "category": "title",
        "importance": 5,
        "full_prompt": 'Static title card reading "LANTERN FOX" in warm gold lettering.',
    })
    assert f_title["has_requested_text"] is True
    assert f_title["hero_importance"] is True
    assert f_title["has_motion_verb"] is False


def test_reliability_cascade_rescues_cheap_content_filtered_in_explore_and_eval(monkeypatch):
    monkeypatch.setenv("DOB_MOCK", "1")
    with tempfile.TemporaryDirectory() as tmp:
        nv.set_trace(f"{tmp}/traces.jsonl")
        pipeline.explore(["A street-food vendor in Old Delhi makes glowing samosas"], tmp, "train")
        pipeline.explore(["A delivery scooter rider in Bengaluru races a monsoon cloud across the city"], tmp, "test")

        rows = pipeline._jsonl(f"{tmp}/results.jsonl")
        test_rows = [r for r in rows if r["split"] == "test"]
        assert len(test_rows) >= 5
        # Mock triggers CONTENT_FILTERED on cheap for scooter+monsoon, while premium succeeds!
        assert all(r["cheap_blocked"] for r in test_rows)
        assert all(not r["premium_blocked"] for r in test_rows)
        assert all(r["rescued_by_premium"] for r in test_rows)

        pipeline.learn(tmp, tau=0.25)
        ev = pipeline.evaluate(tmp)
        assert ev["all_cheap"]["completion_rate"] == 0.0
        assert ev["cascade_filter_only"]["completion_rate"] == 1.0
        assert ev["cascade_reliability"]["completion_rate"] == 1.0
        assert ev["cascade_filter_only"]["quality"] > ev["all_cheap"]["quality"]


def test_full_mock_end_to_end_pipeline_audit_pairwise_and_report(monkeypatch):
    monkeypatch.setenv("DOB_MOCK", "1")
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "run")
        docs = os.path.join(tmp, "docs")
        os.makedirs(out)
        nv.set_trace(f"{out}/traces.jsonl")

        pipeline.explore(
            [
                "A grandmother in Dehradun builds a kite that carries her letters to the moon",
                "A deep-sea diver finds a library inside a sunken whale",
            ],
            out,
            "train",
        )
        pipeline.explore(
            [
                "A delivery scooter rider in Bengaluru races a monsoon cloud across the city",
                "A tiny fox runs a lantern shop in a snowy mountain village",
            ],
            out,
            "test",
        )
        pipeline.learn(out, tau=0.25)
        ev = pipeline.evaluate(out)
        assert "cascade_reliability" in ev
        assert "prompt_features" in ev
        assert ev["cascade_reliability"]["verifier_cu"] > 0

        au = pipeline.audit(out, n=4)
        assert au["hardened"]["hacked_rate"] <= au["naive"]["hacked_rate"]

        pw = pipeline.pairwise_audit(out, n=4)
        assert pw["n_pairs"] == 4
        assert "order_consistent_pct" in pw

        meta = pipeline.film("A tiny fox runs a lantern shop in a snowy mountain village", 900, out)
        assert meta["spent_cu"] <= 900
        media = render.to_video(out)
        assert os.path.exists(media)

        summ = report.build_report(out, docs)
        assert "cheap" in summ["median_latency_s"]
        assert summ["rescued_by_premium"] > 0
        for fn in (
            "cost_vs_quality.png",
            "uplift_by_shot_type.png",
            "grader_audit.png",
            "reliability_cascade.png",
            "cheap_vs_premium.jpg",
            "film_contact_sheet.jpg",
            "film_preview.gif",
            "results_summary.json",
        ):
            assert os.path.exists(f"{docs}/{fn}"), f"missing {fn}"
