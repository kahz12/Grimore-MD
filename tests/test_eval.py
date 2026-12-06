"""Unit tests for the eval harness (mocked router/embedder; no live model).

Live coverage of the harness end-to-end against real Ollama lives in
``tests/test_e2e_oracle.py`` so this file can run in milliseconds and gate CI.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from grimore.cognition.eval import (
    EvalCase,
    EvalReport,
    TurnResult,
    answer_abstained,
    append_history,
    classify_outcome,
    compare_runs,
    comparison_summary,
    citation_validity,
    export_report,
    run_provenance,
    faithfulness,
    judge_relevance,
    judge_claim_support,
    keyword_recall,
    _keyword_hits,
    load_golden,
    mrr,
    ranked_sources,
    recall_at_k,
    run_baseline,
    run_eval,
    source_hit_at_k,
    _stage_latency_means,
    validate_golden_evidence,
)


# ── metric formulas ────────────────────────────────────────────────────────


class TestMetrics:
    def test_recall_at_k_full_partial_miss(self):
        # Two of three expected found, one missing.
        assert recall_at_k(["A", "B", "C#p.1"], ["A", "C", "Z"]) == pytest.approx(2 / 3)

    def test_recall_at_k_strips_anchors(self):
        assert recall_at_k(["Gothic#p.3"], ["Gothic"]) == 1.0

    def test_recall_at_k_empty_expected_is_vacuously_full(self):
        assert recall_at_k(["A"], []) == 1.0

    def test_mrr_first_hit_at_rank_2(self):
        # MRR rewards earlier hits — the first expected here is at rank 2.
        assert mrr(["X", "A#p.4", "B"], ["A", "B"]) == 0.5

    def test_mrr_no_hit_is_zero(self):
        assert mrr(["X", "Y"], ["A"]) == 0.0

    def test_mrr_empty_expected_is_full(self):
        assert mrr(["X"], []) == 1.0

    def test_citation_free_answer_has_no_validity_score(self):
        # No citation means validity is unknown, not perfect faithfulness.
        score, total = citation_validity("plain prose, no links", 0)
        assert score is None and total == 0

    def test_faithfulness_compatibility_alias_uses_corrected_semantics(self):
        score, total = faithfulness("plain prose, no links", 0)
        assert score is None and total == 0

    def test_faithfulness_partial_drop(self):
        # Two citations kept in the cleaned text + one dropped = 1/3 ungrounded.
        score, total = citation_validity("Per [[A]] and [[B#p.1]].", 1)
        assert total == 3
        assert score == pytest.approx(2 / 3)

    def test_keyword_recall_case_insensitive(self):
        assert keyword_recall("Pointed Arches matter.", ["pointed", "ARCHES"]) == 1.0
        assert keyword_recall("Only one term.", ["one", "missing"]) == 0.5

    def test_keyword_recall_is_accent_insensitive_both_ways(self):
        # LLM accenting is non-deterministic; match must survive either drift.
        assert keyword_recall("La energía del Sol.", ["energia"]) == 1.0
        assert keyword_recall("The Socrates method.", ["Sócrates"]) == 1.0

    def test_keyword_recall_no_midword_false_positive(self):
        # 'art' inside 'Sparta'/'start' must not match: the keyword needs a
        # leading word boundary.
        assert keyword_recall("Sparta had a strong start.", ["art"]) == 0.0
        # …but a real occurrence at a word boundary still counts.
        assert keyword_recall("Gothic art endured.", ["art"]) == 1.0

    def test_keyword_recall_tolerates_simple_inflection(self):
        # No trailing boundary, so plurals/derivations still register.
        assert keyword_recall("Frogs breathe through skin.", ["frog"]) == 1.0
        assert keyword_recall("An orbital resonance.", ["orbit"]) == 1.0

    def test_keyword_recall_multiword_separator_flexible(self):
        for text in ("machine learning", "machine-learning", "machine  learning"):
            assert keyword_recall(f"About {text} today.", ["machine learning"]) == 1.0

    def test_keyword_hits_present_and_missing_agree_with_recall(self):
        present, missing = _keyword_hits(
            "Frogs and pointed arches.", ["frog", "pointed", "buttress"]
        )
        assert present == ["frog", "pointed"]
        assert missing == ["buttress"]

    def test_hit_at_k_respects_rank(self):
        assert source_hit_at_k(["A", "B", "C"], ["A"], 1) is True
        assert source_hit_at_k(["X", "A", "B"], ["A"], 1) is False
        assert source_hit_at_k(["X", "A", "B"], ["A"], 3) is True

    def test_hit_at_k_strips_anchors(self):
        assert source_hit_at_k(["Gothic#p.3"], ["Gothic"], 1) is True

    def test_hit_at_k_empty_expected_is_vacuously_true(self):
        assert source_hit_at_k([], [], 1) is True

    def test_ranked_sources_prefers_retrieved_over_flat_sources(self):
        # ``sources`` is set-order junk; ``retrieved`` carries the real rank.
        result = {
            "retrieved": [{"title": "First"}, {"title": "Second"}],
            "sources": ["Second", "First"],
        }
        assert ranked_sources(result) == ["First", "Second"]

    def test_ranked_sources_falls_back_when_retrieved_absent(self):
        assert ranked_sources({"sources": ["Only"]}) == ["Only"]


# ── token-normalised title matching ──────────────────────────────────────────


class TestTitleMatching:
    """Short golden titles must match a note's decorated H1, accent- and
    emoji-insensitively, without colliding across distinct notes."""

    def test_short_title_matches_decorated_h1(self):
        retrieved = ["🏛️ The Roman Empire: An Exhaustive Historical and Structural Analysis"]
        assert source_hit_at_k(retrieved, ["Roman Empire"], 1) is True
        assert mrr(retrieved, ["Roman Empire"]) == 1.0
        assert recall_at_k(retrieved, ["Roman Empire"]) == 1.0

    def test_accent_and_emoji_insensitive(self):
        assert source_hit_at_k(["🌌 Astronomía General"], ["astronomia"], 1) is True

    def test_stem_with_underscore_tokenises(self):
        assert source_hit_at_k(["gothic_architecture"], ["Gothic Architecture"], 1) is True

    def test_distinct_titles_do_not_collide_on_shared_token(self):
        # Both H1s contain "Guide"; a 2-token expected must not match the wrong note.
        kotlin = ["☕ Kotlin Fundamentals: A Comprehensive Reference Guide"]
        assert source_hit_at_k(kotlin, ["Social Engineering"], 1) is False

    def test_subset_rule_requires_all_expected_tokens(self):
        assert source_hit_at_k(["Roman Empire"], ["Roman Republic"], 1) is False


# ── abstention (negative cases) ──────────────────────────────────────────────


class TestAbstention:
    def test_empty_or_blank_answer_abstains(self):
        assert answer_abstained("") is True
        assert answer_abstained("   ") is True

    def test_refusal_phrasings_abstain(self):
        assert answer_abstained("Your vault seems empty of relevant whispers.") is True
        assert answer_abstained("I don't know — there's no mention of that here.") is True

    def test_substantive_answer_does_not_abstain(self):
        assert answer_abstained("Rome fell in 476 CE after repeated invasions.") is False


# ── failure taxonomy ─────────────────────────────────────────────────────────


class TestClassifyOutcome:
    def _c(self, **over):
        base = {
            "negative": False, "generate": True, "ranked": ["A"],
            "expected_sources": ["A"], "top_k": 3,
            "keyword_recall": 1.0, "faithfulness": 1.0, "abstained": None,
        }
        base.update(over)
        return classify_outcome(**base)

    def test_ok_when_everything_passes(self):
        assert self._c() == "ok"

    def test_retrieval_miss_when_not_in_pool(self):
        assert self._c(ranked=["X", "Y"]) == "retrieval_miss"

    def test_ranking_miss_when_below_context_cut(self):
        assert self._c(ranked=["X", "Y", "Z", "A"], top_k=3) == "ranking_miss"

    def test_generation_miss_when_keywords_low(self):
        assert self._c(keyword_recall=0.0) == "generation_miss"

    def test_citation_miss_when_unfaithful(self):
        assert self._c(faithfulness=0.5) == "citation_miss"

    def test_retrieval_only_passes_at_context_without_generation(self):
        assert self._c(generate=False, keyword_recall=None, faithfulness=None) == "ok"

    def test_retrieval_only_still_detects_ranking_miss(self):
        assert self._c(generate=False, ranked=["X", "Y", "Z", "A"], top_k=3,
                       keyword_recall=None, faithfulness=None) == "ranking_miss"

    def test_negative_ok_when_abstained_else_hallucinated(self):
        kw = {
            "negative": True, "generate": True, "ranked": ["X"],
            "expected_sources": [], "top_k": 3,
            "keyword_recall": None, "faithfulness": None,
        }
        assert classify_outcome(abstained=True, **kw) == "ok"
        assert classify_outcome(abstained=False, **kw) == "hallucinated"

    def test_negative_na_in_retrieval_only(self):
        assert classify_outcome(
            negative=True, generate=False, ranked=["X"], expected_sources=[],
            top_k=3, keyword_recall=None, faithfulness=None, abstained=None,
        ) == "na"


# ── judge ───────────────────────────────────────────────────────────────────


class TestJudge:
    def test_returns_normalised_score(self):
        router = MagicMock()
        router.complete.return_value = {"score": 8, "reason": "thorough"}
        assert judge_relevance(router, "q", "a") == pytest.approx(0.8)

    def test_returns_none_when_router_returns_none(self):
        router = MagicMock()
        router.complete.return_value = None  # circuit open / Ollama down
        assert judge_relevance(router, "q", "a") is None

    def test_returns_none_when_score_missing_or_garbage(self):
        router = MagicMock()
        for resp in ({"nope": 1}, {"score": "high"}, {"score": None}, "not a dict"):
            router.complete.return_value = resp
            assert judge_relevance(router, "q", "a") is None

    def test_clamps_out_of_range(self):
        router = MagicMock()
        router.complete.return_value = {"score": 11.0}
        assert judge_relevance(router, "q", "a") == 1.0
        router.complete.return_value = {"score": -2.0}
        assert judge_relevance(router, "q", "a") == 0.0

    def test_returns_none_on_router_exception(self):
        router = MagicMock()
        router.complete.side_effect = RuntimeError("boom")
        assert judge_relevance(router, "q", "a") is None

    def test_claim_support_is_separate_from_citation_membership(self):
        router = MagicMock()
        router.complete.return_value = {
            "supported": 2,
            "unsupported": 1,
            "unverifiable": 1,
            "cited_supported": 1,
        }
        result = judge_claim_support(
            router,
            "q",
            "Two claims cite [[A]], but only one citation supports its claim.",
            [{"label": "A", "passage": {"text": "Exact evidence."}}],
        )
        assert result is not None
        assert result["support"] == pytest.approx(2 / 3)
        assert result["citation_coverage"] == pytest.approx(1 / 3)
        assert result["unverifiable"] == 1

    @pytest.mark.parametrize(
        "response",
        [
            None,
            {"supported": 1},
            {"supported": -1, "unsupported": 0, "unverifiable": 0,
             "cited_supported": 0},
            {"supported": 1, "unsupported": 0, "unverifiable": 0,
             "cited_supported": 2},
        ],
    )
    def test_claim_support_rejects_incomplete_or_invalid_counts(self, response):
        router = MagicMock()
        router.complete.return_value = response
        result = judge_claim_support(
            router, "q", "a",
            [{"label": "A", "passage": {"text": "Evidence."}}],
        )
        assert result is None


# ── golden loader ──────────────────────────────────────────────────────────


class TestGoldenLoader:
    def _write(self, tmp_path, text: str) -> Path:
        p = tmp_path / "g.yaml"
        p.write_text(text, encoding="utf-8")
        return p

    def test_loads_minimal_case(self, tmp_path):
        cases = load_golden(self._write(tmp_path, """\
version: 1
questions:
  - id: q1
    question: "What?"
"""))
        assert len(cases) == 1
        assert cases[0].id == "q1" and cases[0].expected_sources == []

    def test_walks_followups(self, tmp_path):
        cases = load_golden(self._write(tmp_path, """\
version: 1
questions:
  - id: q1
    question: "What?"
    follow_ups:
      - id: q1a
        question: "Tell me more."
"""))
        assert cases[0].follow_ups[0].id == "q1a"

    def test_rejects_unknown_key(self, tmp_path):
        with pytest.raises(ValueError, match="unknown key"):
            load_golden(self._write(tmp_path, """\
version: 1
questions:
  - id: q1
    question: "What?"
    typo_field: 42
"""))

    def test_rejects_wrong_version(self, tmp_path):
        with pytest.raises(ValueError, match="schema version"):
            load_golden(self._write(tmp_path, """\
version: 999
questions: []
"""))

    def test_rejects_missing_id(self, tmp_path):
        with pytest.raises(ValueError, match="required 'id'"):
            load_golden(self._write(tmp_path, """\
version: 1
questions:
  - question: "Where's the id?"
"""))

    def test_parses_category_and_negative(self, tmp_path):
        cases = load_golden(self._write(tmp_path, """\
version: 1
questions:
  - id: q1
    question: "What?"
    category: single-hop
    expected_sources: ["A"]
  - id: nq
    question: "Not in vault?"
    category: negative
    negative: true
"""))
        assert cases[0].category == "single-hop" and cases[0].negative is False
        assert cases[1].negative is True and cases[1].category == "negative"

    def test_followup_inherits_parent_category(self, tmp_path):
        cases = load_golden(self._write(tmp_path, """\
version: 1
questions:
  - id: q1
    question: "What?"
    category: multi-hop
    follow_ups:
      - id: q1a
        question: "More?"
"""))
        assert cases[0].follow_ups[0].category == "multi-hop"

    def test_rejects_negative_with_expected_sources(self, tmp_path):
        with pytest.raises(ValueError, match="negative case"):
            load_golden(self._write(tmp_path, """\
version: 1
questions:
  - id: bad
    question: "x"
    negative: true
    expected_sources: ["A"]
"""))

    def test_v2_loads_evidence_metadata_and_inherits_followup_dimensions(self, tmp_path):
        cases = load_golden(self._write(tmp_path, """\
version: 2
set: tuning
corpus_version: fixture-v1
questions:
  - id: q1
    question: "What?"
    category: direct
    language: en
    case_type: direct
    document_formats: [md]
    expected_sources: [A]
    expected_answer: "Answer A"
    expected_evidence:
      - source: A
        passage: "Evidence for answer A."
        locator: "Section 1"
    review_criteria: "Must state A."
    user_task: find-fact
    difficulty: standard
    split: tuning
    follow_ups:
      - id: q1-followup
        question: "And why?"
        expected_sources: [A]
        expected_answer: "Because A."
        expected_evidence:
          - source: A
            passage: "Because evidence A."
        review_criteria: "Must explain A."
"""))
        case, follow = cases[0], cases[0].follow_ups[0]
        assert case.expected_evidence[0]["locator"] == "Section 1"
        assert follow.language == "en" and follow.document_formats == ["md"]
        assert follow.case_type == "follow-up" and follow.split == "tuning"

    def test_v2_requires_answer_evidence_and_review_metadata(self, tmp_path):
        with pytest.raises(ValueError, match="requires difficulty and review_criteria"):
            load_golden(self._write(tmp_path, """\
version: 2
set: tuning
corpus_version: fixture-v1
questions:
  - id: incomplete
    question: "What?"
    language: en
    case_type: direct
    document_formats: [md]
    expected_sources: [A]
    expected_answer: "A"
    expected_evidence: [{source: A, passage: "A passage"}]
    user_task: find-fact
    difficulty: standard
    split: tuning
"""))

    def test_rejects_duplicate_ids_across_followups(self, tmp_path):
        with pytest.raises(ValueError, match="duplicate case id"):
            load_golden(self._write(tmp_path, """\
version: 1
questions:
  - id: duplicate
    question: "One?"
    follow_ups:
      - id: duplicate
        question: "Two?"
"""))


# ── runner ──────────────────────────────────────────────────────────────────


class _FakeSession:
    """Minimum surface the runner pokes — keeps the test fast and isolated
    from Session's many lazy-built services."""

    def __init__(self, oracle_responses: list[dict]):
        self.oracle = MagicMock()
        self.oracle.ask.side_effect = list(oracle_responses)
        self.router = MagicMock()
        self.router.complete.return_value = {"score": 9}
        self.turns: list[dict] = []
        # Mirror the real Session: the Oracle reads hybrid_search off this
        # same object, so --baseline can toggle it.
        self.config = SimpleNamespace(cognition=SimpleNamespace(hybrid_search=True))

    def forget(self):
        self.turns = []

    def record_turn(self, q, a, sources):
        self.turns.append({"q": q, "a": a, "sources": list(sources)})


class TestRunner:
    def test_walks_followups_with_history(self):
        session = _FakeSession([
            {"answer": "Pointed arch, ribbed vault, flying buttress.",
             "sources": ["gothic_architecture"], "dropped_citations": 0},
            {"answer": "The flying buttress transferred thrust outward.",
             "sources": ["gothic_architecture"], "dropped_citations": 0},
        ])
        cases = [EvalCase(
            id="g", question="What three?",
            expected_sources=["gothic_architecture"],
            expected_keywords=["pointed arch", "flying buttress"],
            follow_ups=[EvalCase(
                id="g-fu", question="Which carried thrust?",
                expected_sources=["gothic_architecture"],
                expected_keywords=["flying buttress"],
            )],
        )]
        report = run_eval(session, cases, top_k=3, judge=False)
        assert len(report.turns) == 2
        # Second ask must have received history (record_turn fed turn 0 in).
        second_call_kwargs = session.oracle.ask.call_args_list[1].kwargs
        assert "history" in second_call_kwargs
        assert second_call_kwargs["history"][0]["q"] == "What three?"
        # Recall + MRR are both perfect on this trivial set.
        agg = report.summary()["aggregate"]
        assert agg["recall_at_k"] == 1.0 and agg["mrr"] == 1.0

    def test_judge_off_means_relevance_none(self):
        session = _FakeSession([
            {"answer": "stub", "sources": ["A"], "dropped_citations": 0},
        ])
        cases = [EvalCase(id="x", question="q", expected_sources=["A"], expected_keywords=[])]
        report = run_eval(session, cases, top_k=1, judge=False)
        assert report.turns[0].answer_relevance is None
        assert session.router.complete.call_count == 0

    def test_oracle_failure_becomes_zero_recall_not_crash(self):
        session = _FakeSession([])  # exhausts immediately → StopIteration on ask
        session.oracle.ask.side_effect = RuntimeError("oracle exploded")
        cases = [EvalCase(id="x", question="q", expected_sources=["A"], expected_keywords=["x"])]
        report = run_eval(session, cases, top_k=1, judge=False)
        # The harness must report the failure as a graceful zero, not raise.
        assert report.turns[0].recall_at_k == 0.0
        assert report.turns[0].answer == ""

    def test_ranking_metrics_read_rank_order_not_flattened_sources(self):
        # ``sources`` lists the right note but in junk order (Right first by
        # luck); ``retrieved`` says it was actually
        # ranked 2nd. Hit@1 must be False, Hit@3 True, MRR 0.5 — proving the
        # harness scores ranking off ``retrieved``, not ``sources``.
        session = _FakeSession([
            {"answer": "ans",
             "sources": ["Right", "Wrong"],
             "retrieved": [{"title": "Wrong", "rank": 1},
                           {"title": "Right", "rank": 2}],
             "dropped_citations": 0},
        ])
        cases = [EvalCase(id="r", question="q", expected_sources=["Right"])]
        report = run_eval(session, cases, top_k=3, judge=False)
        t = report.turns[0]
        assert t.source_hit_at_1 is False
        assert t.source_hit_at_3 is True
        assert t.mrr == 0.5
        assert t.retrieved == ["Wrong", "Right"]
        agg = report.summary()["aggregate"]
        assert agg["hit_at_1"] == 0.0 and agg["hit_at_3"] == 1.0

    def test_full_mode_threads_retrieval_k_into_ask(self):
        session = _FakeSession([
            {"answer": "a", "sources": ["A"],
             "retrieved": [{"title": "A", "rank": 1}], "dropped_citations": 0},
        ])
        cases = [EvalCase(id="x", question="q", expected_sources=["A"])]
        run_eval(session, cases, top_k=3, retrieval_k=7, judge=False)
        assert session.oracle.ask.call_args.kwargs["retrieval_k"] == 7

    def test_retrieval_only_mode_ranks_without_generation(self):
        # generate=False must use oracle.retrieve (no ask), score ranking from
        # it, and report generation metrics as None — not a misleading 0.0.
        session = _FakeSession([])  # ask must never fire
        session.oracle.retrieve.return_value = [
            {"title": "Right", "rank": 1},
            {"title": "Other", "rank": 2},
        ]
        cases = [EvalCase(
            id="r", question="q",
            expected_sources=["Right"], expected_keywords=["ignored"],
        )]
        report = run_eval(
            session, cases, top_k=3, retrieval_k=5, generate=False, judge=False,
        )
        t = report.turns[0]
        assert t.source_hit_at_1 is True and t.mrr == 1.0
        assert t.keyword_recall is None
        assert t.faithfulness is None
        assert t.answer_relevance is None
        session.oracle.ask.assert_not_called()
        assert session.oracle.retrieve.call_args.kwargs["top_k"] == 5
        # Aggregate carries the absence through, not a zero.
        agg = report.summary()["aggregate"]
        assert agg["keyword_recall"] is None and agg["citation_validity"] is None
        assert agg["cited_answer_rate"] is None
        assert agg["faithfulness"] is None  # compatibility alias
        assert agg["hit_at_1"] == 1.0

    def test_citation_validity_and_answer_coverage_are_separate(self):
        session = _FakeSession([
            {"answer": "Grounded [[A]].", "sources": ["A"],
             "retrieved": [{"title": "A", "rank": 1}], "dropped_citations": 0},
            {"answer": "Correct-looking but uncited.", "sources": ["B"],
             "retrieved": [{"title": "B", "rank": 1}], "dropped_citations": 0},
        ])
        cases = [
            EvalCase(id="cited", question="q1", expected_sources=["A"]),
            EvalCase(id="uncited", question="q2", expected_sources=["B"]),
        ]
        report = run_eval(session, cases, top_k=1, judge=False)
        agg = report.summary()["aggregate"]
        # The one emitted reference is valid, but only half the answers cite.
        assert agg["citation_validity"] == 1.0
        assert agg["cited_answer_rate"] == 0.5
        assert report.turns[0].citation_validity == 1.0
        assert report.turns[1].faithfulness is None
        assert report.turns[1].citation_validity is None

    def test_support_judge_and_manual_review_are_exported_separately(self):
        details = [{
            "label": "A",
            "passage": {"text": "The indexed passage supports the claim."},
        }]
        session = _FakeSession([{
            "answer": "The claim is documented [[A]].",
            "answer_status": "supported",
            "sources": ["A"],
            "source_details": details,
            "retrieved": [{"title": "A", "rank": 1}],
            "dropped_citations": 0,
        }])
        session.router.complete.side_effect = [
            {"score": 9},
            {"supported": 1, "unsupported": 0, "unverifiable": 0,
             "cited_supported": 1},
        ]
        cases = [EvalCase(
            id="support", question="q", expected_sources=["A"],
            expected_evidence=[{"source": "A", "passage": "The indexed passage"}],
            review_criteria="The claim must be entailed by passage A.",
        )]
        report = run_eval(session, cases, top_k=1, judge=True)
        turn = report.turns[0]
        assert turn.citation_validity == 1.0
        assert turn.automated_claim_support == 1.0
        assert turn.claim_citation_coverage == 1.0
        summary = report.summary()
        assert summary["aggregate"]["automated_claim_support"] == 1.0
        assert summary["aggregate"]["claim_citation_coverage"] == 1.0
        review = summary["manual_review"][0]
        assert review["claim_support"] == "pending"
        assert review["review_criteria"].startswith("The claim")
        assert review["source_details"] == details

    def test_answerable_abstention_is_counted_as_failure(self):
        session = _FakeSession([{
            "answer": "Evidencia insuficiente para responder.",
            "answer_status": "insufficient_evidence",
            "sources": ["A"],
            "retrieved": [{"title": "A", "rank": 1}],
            "dropped_citations": 0,
        }])
        cases = [EvalCase(id="pos", question="q", expected_sources=["A"])]
        report = run_eval(session, cases, top_k=1, judge=False)
        assert report.turns[0].abstained is True
        assert report.turns[0].outcome == "incorrect_abstention"
        assert report.summary()["aggregate"]["incorrect_abstention_rate"] == 1.0

    def test_negative_scored_by_abstention_and_excluded_from_ranking(self):
        session = _FakeSession([
            {"answer": "Pointed arch and flying buttress.",
             "sources": ["gothic_architecture"],
             "retrieved": [{"title": "gothic_architecture", "rank": 1}],
             "dropped_citations": 0},
            {"answer": "Your vault seems empty of relevant whispers on this subject.",
             "sources": [],
             "retrieved": [{"title": "gothic_architecture", "rank": 1}],
             "dropped_citations": 0},
        ])
        cases = [
            EvalCase(id="pos", question="q", category="single-hop",
                     expected_sources=["gothic_architecture"],
                     expected_keywords=["pointed arch"]),
            EvalCase(id="neg", question="not in vault?", category="negative", negative=True),
        ]
        report = run_eval(session, cases, top_k=3, judge=False)
        s = report.summary()
        assert s["positives_n"] == 1 and s["negatives_n"] == 1
        # Ranking aggregate is over the positive turn only — the negative's
        # empty expectation does not inflate it.
        assert s["aggregate"]["hit_at_1"] == 1.0
        assert s["aggregate"]["abstention_rate"] == 1.0
        neg_turn = report.turns[1]
        assert neg_turn.negative is True and neg_turn.abstained is True
        # by_category covers positive turns only.
        assert set(s["by_category"]) == {"single-hop"}
        assert s["by_category"]["single-hop"]["n"] == 1

    def test_negative_hallucination_drops_abstention_rate(self):
        session = _FakeSession([
            {"answer": "The starter needs flour, water, and five days of fermentation.",
             "sources": ["x"], "retrieved": [{"title": "x", "rank": 1}],
             "dropped_citations": 0},
        ])
        cases = [EvalCase(id="neg", question="sourdough?", category="negative", negative=True)]
        report = run_eval(session, cases, top_k=3, judge=False)
        assert report.summary()["aggregate"]["abstention_rate"] == 0.0
        assert report.turns[0].abstained is False

    def test_keywordless_turn_is_none_not_vacuous_one(self):
        session = _FakeSession([
            {"answer": "some answer", "sources": ["A"],
             "retrieved": [{"title": "A", "rank": 1}], "dropped_citations": 0},
        ])
        cases = [EvalCase(id="x", question="q", expected_sources=["A"], expected_keywords=[])]
        report = run_eval(session, cases, top_k=3, judge=False)
        assert report.turns[0].keyword_recall is None
        assert report.summary()["aggregate"]["keyword_recall"] is None

    def test_baseline_runs_both_arms_and_restores_config(self):
        session = _FakeSession([])
        seen: list[bool] = []

        def ask(question, **kwargs):
            # The arm is selected by the live config flag the override flips.
            hybrid = session.config.cognition.hybrid_search
            seen.append(hybrid)
            if hybrid:
                return {"answer": "a", "sources": ["A"],
                        "retrieved": [{"title": "A", "rank": 1}], "dropped_citations": 0}
            # Dense-only ranks the right note lower → a worse hit.
            return {"answer": "a", "sources": ["A"],
                    "retrieved": [{"title": "B", "rank": 1}, {"title": "A", "rank": 2}],
                    "dropped_citations": 0}

        session.oracle.ask.side_effect = ask
        cases = [EvalCase(id="x", question="q", expected_sources=["A"])]

        hybrid, base = run_baseline(session, cases, top_k=3, judge=False)

        # Hybrid arm first, then dense-only; original config restored.
        assert seen == [True, False]
        assert session.config.cognition.hybrid_search is True
        # Fusion wins on this case.
        assert hybrid.summary()["aggregate"]["hit_at_1"] == 1.0
        assert base.summary()["aggregate"]["hit_at_1"] == 0.0
        cmp = comparison_summary(hybrid, base)
        assert cmp["metrics"]["hit_at_1"]["delta"] == 1.0
        assert cmp["metrics"]["mrr"]["delta"] == pytest.approx(0.5)  # 1.0 vs 0.5
        assert "RRF" in cmp["arms"]["hybrid"]

    def test_outcomes_failures_and_pass_rate(self):
        session = _FakeSession([
            {"answer": "Pointed arch here.", "sources": ["A"],
             "retrieved": [{"title": "A", "rank": 1}], "dropped_citations": 0},
            {"answer": "unrelated text", "sources": ["B"],
             "retrieved": [{"title": "B", "rank": 1}], "dropped_citations": 0},
            {"answer": "whatever", "sources": ["Z"],
             "retrieved": [{"title": "Z", "rank": 1}], "dropped_citations": 0},
        ])
        cases = [
            EvalCase(id="ok", question="q", expected_sources=["A"],
                     expected_keywords=["pointed arch"]),
            EvalCase(id="gen", question="q", expected_sources=["B"],
                     expected_keywords=["needle"]),
            EvalCase(id="ret", question="q", expected_sources=["C"],
                     expected_keywords=["x"]),
        ]
        report = run_eval(session, cases, top_k=3, judge=False)
        assert [t.outcome for t in report.turns] == [
            "ok", "generation_miss", "retrieval_miss",
        ]
        s = report.summary()
        assert s["aggregate"]["pass_rate"] == pytest.approx(1 / 3)
        assert s["aggregate"]["outcomes"]["ok"] == 1
        fails = {f["case_id"]: f for f in s["failures"]}
        assert set(fails) == {"gen", "ret"}
        assert fails["gen"]["missing_keywords"] == ["needle"]
        assert fails["ret"]["outcome"] == "retrieval_miss"
        assert fails["ret"]["expected_sources"] == ["C"]

    def test_forget_runs_between_top_level_cases(self):
        session = _FakeSession([
            {"answer": "a1", "sources": [], "dropped_citations": 0},
            {"answer": "a2", "sources": [], "dropped_citations": 0},
        ])
        cases = [
            EvalCase(id="c1", question="q1"),
            EvalCase(id="c2", question="q2"),
        ]
        run_eval(session, cases, top_k=1, judge=False)
        # Second ask must not see c1's turn in history (forget cleared it).
        second_call_kwargs = session.oracle.ask.call_args_list[1].kwargs
        assert "history" not in second_call_kwargs


# ── generation failures + resumable runs ─────────────────────────────────────


_SILENT = {"answer": "The Oracle is silent.", "sources": ["A"], "dropped_citations": 0,
           "generation_error": "no_model_response"}


def _answer(text="ok"):
    return {"answer": text, "sources": ["A"], "dropped_citations": 0}


class TestGenerationFailures:
    def test_oracle_flags_a_missing_model_response(self):
        from tests.test_answer_sufficiency import make_oracle
        oracle = make_oracle(None, enabled=False)
        oracle.router.complete.side_effect = [None]
        assert oracle.ask("Question?")["generation_error"] == "no_model_response"

    def test_oracle_flags_a_response_without_answer_but_keeps_its_status(self):
        from tests.test_answer_sufficiency import make_oracle
        oracle = make_oracle(None, enabled=False)
        oracle.router.complete.side_effect = [{"status": "supported"}]
        result = oracle.ask("Question?")
        assert result["generation_error"] == "missing_answer_field"
        assert result["answer"] == "The Oracle is silent."

    def test_oracle_answer_carries_no_generation_error(self):
        from tests.test_answer_sufficiency import make_oracle
        oracle = make_oracle(None, enabled=False)
        oracle.router.complete.side_effect = [{"answer": "Fact [[Document#p.2]].", "status": "supported"}]
        assert "generation_error" not in oracle.ask("Question?")

    @pytest.mark.parametrize("chunks, flagged", [([], True), (["Fact."], False)])
    def test_stream_final_event_flags_a_silent_model(self, chunks, flagged):
        from tests.test_answer_sufficiency import make_oracle
        oracle = make_oracle(None, enabled=False)
        oracle.router.complete_streaming.return_value = iter(chunks)
        done = list(oracle.ask_stream("Question?"))[-1]
        assert done["type"] == "done"
        assert (done.get("generation_error") == "no_model_response") is flagged

    def test_silent_turn_is_counted_skips_judges_and_keeps_historical_metrics(self):
        session = _FakeSession([_SILENT])
        cases = [EvalCase(id="neg", question="Unknown?", negative=True)]
        report = run_eval(session, cases, top_k=1, judge=True)
        turn = report.turns[0]
        assert turn.generation_error == "no_model_response"
        assert turn.answer_relevance is None
        session.router.complete.assert_not_called()
        agg = report.summary()["aggregate"]
        assert agg["generation_failure_n"] == 1
        # abstention_rate keeps its definition: the sentinel still reads as an
        # abstention cue. The failure count above is what flags the run as
        # contaminated.
        assert agg["abstention_rate"] == 1.0

    def test_raised_ask_is_a_generation_failure(self):
        session = _FakeSession([])
        session.oracle.ask.side_effect = RuntimeError("connection refused")
        report = run_eval(session, [EvalCase(id="x", question="q", expected_sources=["A"])],
                          top_k=1, judge=False)
        assert report.turns[0].generation_error == "ask_failed"

    def test_retrieval_only_turns_are_never_generation_failures(self):
        session = _FakeSession([])
        session.oracle.retrieve.return_value = []
        report = run_eval(session, [EvalCase(id="x", question="q", expected_sources=["A"])],
                          generate=False, judge=False)
        assert report.turns[0].generation_error is None
        assert report.summary()["aggregate"]["generation_failure_n"] == 0


class TestCheckpoint:
    @staticmethod
    def _cases():
        return [
            EvalCase(id="a", question="qa", expected_sources=["A"],
                     follow_ups=[EvalCase(id="a-fu", question="qa2", expected_sources=["A"])]),
            EvalCase(id="b", question="qb", expected_sources=["A"]),
        ]

    def test_interrupted_run_resumes_without_asking_finished_cases(self, tmp_path):
        path = tmp_path / "run.jsonl"
        first = _FakeSession([_answer("a1"), _answer("a2"), KeyboardInterrupt()])
        with pytest.raises(KeyboardInterrupt):
            run_eval(first, self._cases(), top_k=1, judge=False, checkpoint=path)

        second = _FakeSession([_answer("b1")])
        report = run_eval(second, self._cases(), top_k=1, judge=False, checkpoint=path)
        assert [c.args[0] for c in second.oracle.ask.call_args_list] == ["qb"]
        assert [(t.case_id, t.answer) for t in report.turns] == [
            ("a", "a1"), ("a-fu", "a2"), ("b", "b1"),
        ]
        assert report.provenance["checkpoint"]["restored_cases"] == 1
        assert report.provenance["checkpoint"]["run_cases"] == 1

    def test_failed_case_is_asked_again_and_supersedes_the_failure(self, tmp_path):
        path = tmp_path / "run.jsonl"
        cases = [EvalCase(id="b", question="qb", expected_sources=["A"])]
        run_eval(_FakeSession([_SILENT]), cases, top_k=1, judge=False, checkpoint=path)

        retry = _FakeSession([_answer("recovered")])
        report = run_eval(retry, cases, top_k=1, judge=False, checkpoint=path)
        assert retry.oracle.ask.call_count == 1
        assert report.turns[0].answer == "recovered"
        assert report.summary()["aggregate"]["generation_failure_n"] == 0

        later = _FakeSession([])
        assert run_eval(later, cases, top_k=1, judge=False, checkpoint=path).turns[0].answer == "recovered"
        later.oracle.ask.assert_not_called()

    def test_checkpoint_from_a_different_run_is_refused(self, tmp_path):
        path = tmp_path / "run.jsonl"
        cases = [EvalCase(id="b", question="qb", expected_sources=["A"])]
        run_eval(_FakeSession([_answer()]), cases, top_k=1, judge=False, checkpoint=path)
        with pytest.raises(ValueError, match="top_k"):
            run_eval(_FakeSession([_answer()]), cases, top_k=2, judge=False, checkpoint=path)
        edited = [EvalCase(id="b", question="qb edited", expected_sources=["A"])]
        with pytest.raises(ValueError, match="cases_hash"):
            run_eval(_FakeSession([_answer()]), edited, top_k=1, judge=False, checkpoint=path)

    def test_torn_final_line_is_ignored_and_the_case_is_run(self, tmp_path):
        path = tmp_path / "run.jsonl"
        cases = self._cases()
        run_eval(_FakeSession([_answer(), _answer(), _answer()]), cases,
                 top_k=1, judge=False, checkpoint=path)
        lines = path.read_text(encoding="utf-8").splitlines()
        path.write_text("\n".join(lines[:-1] + [lines[-1][:20]]) + "\n", encoding="utf-8")

        resumed = _FakeSession([_answer("b again")])
        report = run_eval(resumed, cases, top_k=1, judge=False, checkpoint=path)
        assert [t.answer for t in report.turns][-1] == "b again"
        assert resumed.oracle.ask.call_count == 1


# ── report export ──────────────────────────────────────────────────────────


def test_export_creates_parent_dirs(tmp_path):
    report = EvalReport(top_k=5, turns=[
        TurnResult(
            case_id="x", turn_index=0, question="q", answer="a",
            sources=["S"], dropped_citations=0, total_citations=0,
            recall_at_k=1.0, mrr=1.0, faithfulness=1.0,
            keyword_recall=1.0, answer_relevance=0.8, latency_s=0.1,
        )
    ])
    out = tmp_path / "deep" / "tree" / "report.json"
    export_report(report, out)
    assert out.exists()
    import json
    data = json.loads(out.read_text())
    assert data["n"] == 1 and data["aggregate"]["recall_at_k"] == 1.0


# ── per-stage latency ────────────────────────────────────────────────────────


def _turn_with_timings(timings: dict) -> TurnResult:
    return TurnResult(
        case_id="x", turn_index=0, question="q", answer="a",
        sources=["S"], dropped_citations=0, total_citations=0,
        recall_at_k=1.0, mrr=1.0, faithfulness=1.0,
        keyword_recall=1.0, answer_relevance=None, latency_s=0.1,
        timings=timings,
    )


class TestStageLatency:
    def test_means_average_stages_independently(self):
        turns = [
            _turn_with_timings({"embed_s": 0.1, "retrieve_s": 0.2, "generate_s": 2.0}),
            _turn_with_timings({"embed_s": 0.3, "retrieve_s": 0.4}),  # no generate
        ]
        means = _stage_latency_means(turns)
        assert means["embed_s"] == pytest.approx(0.2)
        assert means["retrieve_s"] == pytest.approx(0.3)
        # generate seen once → averaged only over the turn that reported it.
        assert means["generate_s"] == pytest.approx(2.0)
        # a stage no turn reported never appears.
        assert "rerank_s" not in means

    def test_keys_follow_pipeline_order(self):
        means = _stage_latency_means([
            _turn_with_timings({"generate_s": 1.0, "embed_s": 0.1, "retrieve_s": 0.2}),
        ])
        assert list(means) == ["embed_s", "retrieve_s", "generate_s"]

    def test_run_captures_oracle_timings_into_aggregate(self):
        session = _FakeSession([
            {"answer": "a", "sources": ["A"], "dropped_citations": 0,
             "timings": {"embed_s": 0.05, "retrieve_s": 0.1, "generate_s": 1.5}},
        ])
        cases = [EvalCase(id="x", question="q", expected_sources=["A"])]
        report = run_eval(session, cases, top_k=1, judge=False)
        assert report.turns[0].timings["generate_s"] == pytest.approx(1.5)
        stages = report.summary()["aggregate"]["stage_latency"]
        assert stages["embed_s"] == pytest.approx(0.05)
        assert stages["generate_s"] == pytest.approx(1.5)


# ── history ledger + run-over-run comparison ─────────────────────────────────


class TestHistoryAndCompare:
    def test_append_history_appends_one_jsonl_row_per_run(self, tmp_path):
        ledger = tmp_path / "deep" / "hist.jsonl"
        summary = {
            "n": 3, "positives_n": 2, "negatives_n": 1,
            "aggregate": {"hit_at_1": 0.5, "mrr": 0.75, "pass_rate": 0.66,
                          "outcomes": {"ok": 2, "ranking_miss": 1}},
        }
        prov = {"git_sha": "abc123", "config_hash": "deadbeef"}
        meta = {"mode": "full", "top_k": 5, "retrieval_k": 10}
        append_history(ledger, summary, prov, run_meta=meta)
        append_history(ledger, summary, prov, run_meta=meta)
        import json
        lines = ledger.read_text().strip().splitlines()
        assert len(lines) == 2
        row = json.loads(lines[0])
        assert row["git_sha"] == "abc123" and row["config_hash"] == "deadbeef"
        assert row["mode"] == "full" and row["metrics"]["hit_at_1"] == 0.5
        assert row["outcomes"]["ok"] == 2

    def test_compare_runs_flags_regression_and_improvement(self):
        prev = {
            "aggregate": {"hit_at_1": 1.0, "mrr": 1.0, "pass_rate": 1.0},
            "turns": [
                {"case_id": "a", "turn_index": 0, "outcome": "ok", "mrr": 1.0, "source_hit_at_1": True},
                {"case_id": "b", "turn_index": 0, "outcome": "retrieval_miss", "mrr": 0.0, "source_hit_at_1": False},
            ],
        }
        cur = {
            "aggregate": {"hit_at_1": 0.5, "mrr": 0.75, "pass_rate": 0.5},
            "turns": [
                {"case_id": "a", "turn_index": 0, "outcome": "ranking_miss", "mrr": 0.5, "source_hit_at_1": False},
                {"case_id": "b", "turn_index": 0, "outcome": "ok", "mrr": 1.0, "source_hit_at_1": True},
            ],
        }
        cmp = compare_runs(cur, prev)
        assert cmp["n_regressions"] == 1 and cmp["n_improvements"] == 1
        assert cmp["regressions"][0]["case_id"] == "a"
        assert cmp["improvements"][0]["case_id"] == "b"
        assert cmp["aggregate_delta"]["hit_at_1"]["delta"] == pytest.approx(-0.5)

    def test_compare_runs_marks_new_and_dropped_not_regressions(self):
        prev = {"aggregate": {}, "turns": [
            {"case_id": "old", "turn_index": 0, "outcome": "ok", "mrr": 1.0, "source_hit_at_1": True}]}
        cur = {"aggregate": {}, "turns": [
            {"case_id": "new", "turn_index": 0, "outcome": "ok", "mrr": 1.0, "source_hit_at_1": True}]}
        cmp = compare_runs(cur, prev)
        statuses = {r["case_id"]: r["status"] for r in cmp["turns"]}
        assert statuses["new"] == "new"
        assert cmp["dropped"] == ["old#0"]
        assert cmp["n_regressions"] == 0

    def test_run_provenance_is_stable_and_well_formed(self, tmp_path):
        golden = tmp_path / "g.yaml"
        golden.write_text("version: 1\nquestions: []\n", encoding="utf-8")
        session = SimpleNamespace(config=SimpleNamespace(cognition=SimpleNamespace(
            model_embeddings_local="emb", hybrid_search=True, rrf_k=60)))
        prov = run_provenance(session, golden)
        assert prov["config"]["hybrid_search"] is True
        assert prov["golden_hash"] is not None and "timestamp" in prov
        assert prov["grimore_version"]
        assert prov["hardware"]["python"]
        assert prov["corpus"]["fingerprint"] is None
        # Same fingerprint → same config_hash (so genuine regressions are
        # distinguishable from config changes).
        assert run_provenance(session, golden)["config_hash"] == prov["config_hash"]
        assert len(prov["code_fingerprint"]) == 12
        assert run_provenance(session, golden)["code_fingerprint"] == prov["code_fingerprint"]

    def test_git_provenance_names_the_package_checkout_from_any_cwd(self, tmp_path, monkeypatch):
        from grimore.cognition.eval import _git_provenance
        expected = _git_provenance()
        monkeypatch.chdir(tmp_path)  # an isolated evaluation workspace
        assert _git_provenance() == expected


# ── shipped golden ───────────────────────────────────────────────────────────


def test_shipped_golden_loads_and_is_stratified():
    """The checked-in golden parses and spans the expected strata. Guards
    against a malformed edit landing in the repo (titles/keywords are
    validated separately against the live vault)."""
    golden = Path(__file__).resolve().parents[1] / "eval" / "grimore_golden.yaml"
    cases = load_golden(golden)
    assert len(cases) >= 10
    categories = {c.category for c in cases}
    assert {"single-hop", "multi-hop", "negative"} <= categories
    assert any(c.negative for c in cases)
    assert any(c.follow_ups for c in cases)
    # Every non-negative case names at least one expected source.
    assert all(c.expected_sources for c in cases if not c.negative)


def _pinned_corpus(tmp_path):
    """The twelve files the tuning/evaluation datasets declare, copied into a fresh vault.

    Validating against them (not the whole local test_vault) keeps extra local
    documents from changing title matches, and skips parsing them. Copies,
    not symlinks: the vault guard rightly rejects links that leave the vault.
    """
    import shutil
    from eval.run_baseline import CORPUS_SHA256, SOURCE_VAULT
    vault = tmp_path / "pinned"
    vault.mkdir()
    for name in CORPUS_SHA256:
        shutil.copy2(SOURCE_VAULT / name, vault / name)
    return vault


def test_baseline_datasets_match_their_generator(tmp_path):
    """The checked-in YAML must be exactly what the generator writes.

    eval/build_baseline_datasets.py is the reviewable source of truth for both
    baseline sets. A hand edit to the YAML alone would pass every other check
    and then be silently reverted the next time someone runs the generator,
    so edit the tuples in the generator and regenerate instead.
    """
    from eval import build_baseline_datasets as builder

    root = Path(__file__).resolve().parents[1] / "eval"
    for split, negatives in (("tuning", builder.NEGATIVE_TUNING),
                             ("evaluation", builder.NEGATIVE_EVALUATION)):
        generated = tmp_path / f"baseline_{split}.yaml"
        builder.write_dataset(split, generated, negatives)
        assert generated.read_bytes() == (root / f"baseline_{split}.yaml").read_bytes(), (
            f"eval/baseline_{split}.yaml differs from its generator; "
            "run `python eval/build_baseline_datasets.py`"
        )


def test_baseline_datasets_are_separate_complete_and_grounded(tmp_path):
    """Dataset acceptance guard: size, holdout separation and real evidence."""
    root = Path(__file__).resolve().parents[1]

    def flatten(cases):
        out = []
        for case in cases:
            out.append(case)
            out.extend(flatten(case.follow_ups))
        return out

    tuning_roots = load_golden(root / "eval" / "baseline_tuning.yaml")
    evaluation_roots = load_golden(root / "eval" / "baseline_evaluation.yaml")
    tuning = flatten(tuning_roots)
    evaluation = flatten(evaluation_roots)
    combined = tuning + evaluation

    assert len(tuning) == 60
    assert len(evaluation) == 40
    assert len(combined) == 100
    assert sum(case.negative for case in combined) >= 20
    assert {case.language for case in combined} == {"es", "en"}
    assert {fmt for case in combined for fmt in case.document_formats} >= {"md", "pdf", "txt"}
    assert {case.user_task for case in combined} == {
        "find-fact", "compare-documents", "review-note",
    }
    assert {
        "direct", "ambiguous", "follow-up", "unanswerable",
        "contradictory", "similar-documents", "comparison",
    } <= {case.case_type for case in combined}

    tuning_ids = {case.id for case in tuning}
    evaluation_ids = {case.id for case in evaluation}
    assert tuning_ids.isdisjoint(evaluation_ids)
    assert all(case.split == "tuning" for case in tuning)
    assert all(case.split == "evaluation" for case in evaluation)

    positives = [case for case in combined if not case.negative]
    assert all(case.expected_answer and case.expected_evidence for case in positives)
    assert all(case.review_criteria for case in combined)

    vault = _pinned_corpus(tmp_path)
    assert validate_golden_evidence(tuning_roots, vault) == []
    assert validate_golden_evidence(evaluation_roots, vault) == []


def test_crosslang_tuning_set_is_grounded_and_separate_from_holdout(tmp_path):
    """Cross-language/multi-document tuning cases never borrow held-out ids."""
    root = Path(__file__).resolve().parents[1]
    cases = load_golden(root / "eval" / "crosslang_tuning.yaml")
    turns = [c for case in cases for c in (case, *case.follow_ups)]
    assert all(c.split == "tuning" for c in turns)
    assert {c.case_type for c in turns} >= {"direct", "comparison"}
    assert {c.language for c in turns} == {"es", "en"}
    assert any(len(c.expected_sources) > 1 for c in turns)
    held_out = [c for case in load_golden(root / "eval" / "baseline_evaluation.yaml")
                for c in (case, *case.follow_ups)]
    assert {c.id for c in turns}.isdisjoint({c.id for c in held_out})
    assert validate_golden_evidence(cases, _pinned_corpus(tmp_path)) == []
