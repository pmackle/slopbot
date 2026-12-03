import random
from collections import Counter

import pytest

from scripts import simulate_traffic as sim
from scripts.sim_corpus import LABELS, MIX, build_plan, stratified_sample, word_count


class SequenceRandom(random.Random):
    """random() returns these values in order (then repeats the last); choice() takes the first."""

    def __init__(self, *values: float) -> None:
        super().__init__(0)
        self.values = list(values)

    def random(self) -> float:
        return self.values.pop(0) if len(self.values) > 1 else self.values[0]


@pytest.fixture(scope="module")
def plan():
    return build_plan(7)


def test_plan_mix_matches_spec(plan):
    assert len(plan) == 400
    assert Counter(m.category for m in plan) == {
        "templated_human": 90,
        "casual_human": 110,
        "trivial": 80,
        "ai_generated": 100,
        "mixed": 20,
    }
    workspaces = Counter(m.workspace for m in plan)
    assert workspaces["kestrel-bank"] == 160
    assert {workspaces[w] for w in MIX if w != "kestrel-bank"} == {80}
    templated = Counter(m.workspace for m in plan if m.category == "templated_human")
    assert templated["kestrel-bank"] == 75


def test_human_messages_respect_length_rules(plan):
    for m in plan:
        if m.category == "casual_human":
            assert 10 <= word_count(m.text) <= 80, m.text
        elif m.category == "trivial":
            assert word_count(m.text) < 5, m.text
        elif m.category == "templated_human":
            assert "\n" in m.text  # labeled sections on separate lines
        else:
            assert m.text is None and m.gen_prompt  # written by Haiku/Sonnet at run time
    non_trivial = [m.text for m in plan if m.category in ("templated_human", "casual_human")]
    assert len(non_trivial) == len(set(non_trivial))


def test_plan_is_deterministic_per_seed(plan):
    again = build_plan(7)
    assert [(m.message_id, m.text, m.gen_prompt) for m in plan] == [
        (m.message_id, m.text, m.gen_prompt) for m in again
    ]
    assert [m.text for m in build_plan(8)] != [m.text for m in plan]


def test_first_35_percent_runs_1_3(plan):
    versions = [m.prompt_version for m in plan]
    assert versions == ["1.3"] * 140 + ["1.4"] * 260
    assert {m.release for m in plan} == {"2026.11.18", "2026.11.25"}


def test_trace_kwargs_carry_no_ground_truth(plan):
    for m in plan:
        kwargs = sim.detect_kwargs(m)
        assert set(kwargs) == {"surface", "workspace", "channel"}
        assert m.category not in kwargs.values() and m.label not in kwargs.values()
        assert kwargs["channel"] is None if m.surface == "dm" else kwargs["channel"] == m.channel


def test_stratified_sample_covers_every_category(plan):
    sample = stratified_sample(plan, 20)
    assert len(sample) == 20
    assert {m.category for m in sample} == set(LABELS)
    assert [m.position for m in sample] == sorted(m.position for m in sample)


# --- feedback rules ----------------------------------------------------------------------------


def names(actions):
    return [a.name for a in actions]


def test_templated_false_positive_gets_thumbs_down_and_reviewer():
    actions = sim.plan_feedback("templated_human", "attestation", "ai", SequenceRandom(0.0))
    thumbs, reviewer = actions
    assert thumbs.scores == {"slack_thumbs": 0.0} and thumbs.comment in sim.ANNOYED["attestation"]
    assert reviewer.expected == {"label": "human"}
    assert reviewer.scores == {"reviewer_confirmed_ai": 0.0}
    assert reviewer.comment == sim.REVIEWER_HUMAN
    # 75% thumbs, then 60% of those also get a reviewer
    assert names(sim.plan_feedback("templated_human", "standup", "mixed", SequenceRandom(0.7, 0.7)))
    assert names(
        sim.plan_feedback("templated_human", "standup", "ai", SequenceRandom(0.5, 0.65))
    ) == ["thumbs_down"]
    assert sim.plan_feedback("templated_human", "standup", "ai", SequenceRandom(0.8)) == []


def test_ai_rows():
    assert names(sim.plan_feedback("ai_generated", "recap", "ai", SequenceRandom(0.0))) == [
        "thumbs_up",
        "reviewer",
    ]
    (reviewer,) = sim.plan_feedback("ai_generated", "recap", "human", SequenceRandom(0.0))
    assert reviewer.expected == {"label": "ai"}
    assert reviewer.scores == {"reviewer_confirmed_ai": 0.0}
    assert sim.plan_feedback("ai_generated", "recap", "human", SequenceRandom(0.5)) == []


def test_trivial_only_complains_rarely():
    (complaint,) = sim.plan_feedback("trivial", "reply", "unsure", SequenceRandom(0.01))
    assert complaint.scores == {"slack_thumbs": 0.0}
    assert complaint.comment in sim.TRIVIAL_COMPLAINTS
    assert sim.plan_feedback("trivial", "reply", "human", SequenceRandom(0.06)) == []


def test_noise_hits_only_correct_verdicts_without_other_feedback():
    # casual + human: no thumbs up (0.5 > 0.2), then noise (0.01 < 0.05)
    (noise,) = sim.plan_feedback("casual_human", "chat", "human", SequenceRandom(0.5, 0.01))
    assert noise.name == "thumbs_down" and noise.comment is None
    assert names(sim.plan_feedback("casual_human", "chat", "human", SequenceRandom(0.1))) == [
        "thumbs_up"
    ]
    assert sim.plan_feedback("casual_human", "chat", "ai", SequenceRandom(0.0)) == []  # wrong
    assert sim.plan_feedback("mixed", "recap", "ai", SequenceRandom(0.0)) == []  # wrong


def test_dry_run_calls_nothing_and_writes_nothing(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sim, "load_dotenv", lambda *a, **k: None)
    monkeypatch.setattr(sim, "GROUND_TRUTH", tmp_path / "gt.jsonl")
    monkeypatch.setattr(sim, "GEN_CACHE", tmp_path / "gen.jsonl")
    monkeypatch.setattr(sim, "make_anthropic_client", lambda *a: pytest.fail("no API in dry run"))
    assert sim.main(["--dry-run", "--limit", "20"]) == 0
    out = capsys.readouterr().out
    assert "Running 20" in out and "False-positive rate" in out
    assert not (tmp_path / "gt.jsonl").exists() and not (tmp_path / "gen.jsonl").exists()


def test_attestation_exceptions_match_their_checklist_line(plan):
    for m in plan:
        if m.subtype != "attestation":
            continue
        lines = m.text.split("\n")
        for marker, item in (
            ("day 27", "held for at least 30 days"),
            ("late pre-clear", "pre-cleared"),
        ):
            if marker in m.text:
                (line,) = [ln for ln in lines if item in ln and not ln.startswith("Exceptions")]
                assert "exceptions" in line, m.text  # answered "no", not "yes"


def test_templated_messages_dont_reuse_one_date_everywhere(plan):
    import re

    templated = [m.text for m in plan if m.category == "templated_human"]
    repeats = 0
    for text in templated:
        dates = re.findall(r"\b\d{1,2}/\d{1,2}\b", text)
        repeats += len(dates) != len(set(dates))
    assert repeats <= len(templated) * 0.05
