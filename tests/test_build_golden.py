from collections import Counter

from scripts.build_golden import COUNTS, allocate, select, to_dataset_row


def fake_truth():
    rows = []
    kinds = {
        "templated_human": {"standup": 36, "attestation": 18, "incident": 21, "weekly": 15},
        "casual_human": {"chat": 110},
        "trivial": {"reply": 80},
        "ai_generated": {"recap": 30, "standup_ai": 20, "announcement": 50},
        "mixed": {"recap": 20},
    }
    label = {"ai_generated": "ai", "mixed": "mixed"}
    for category, subtypes in kinds.items():
        for subtype, n in subtypes.items():
            for i in range(n):
                rows.append(
                    {
                        "message_id": f"{category}-{subtype}-{i}",
                        "category": category,
                        "subtype": subtype,
                        "true_label": label.get(category, "human"),
                        "workspace": "kestrel-bank",
                        "channel": "#daily-standup",
                        "text": f"{category} {subtype} {i}",
                    }
                )
    return rows


def test_allocate_is_proportional_and_exact():
    quota = allocate({"standup": 36, "attestation": 18, "incident": 21, "weekly": 15}, 45)
    assert sum(quota.values()) == 45
    assert quota == {"standup": 18, "attestation": 9, "incident": 10, "weekly": 8} or quota == {
        "standup": 18,
        "attestation": 9,
        "incident": 11,
        "weekly": 7,
    }


def test_select_counts_and_spread():
    picked = select(fake_truth())
    assert Counter(r["category"] for r in picked) == COUNTS
    templated = Counter(r["subtype"] for r in picked if r["category"] == "templated_human")
    assert set(templated) == {"standup", "attestation", "incident", "weekly"}
    assert select(fake_truth()) == picked  # deterministic


def test_row_shape_matches_slop_detection_v1():
    row = to_dataset_row(fake_truth()[0])
    assert set(row) == {"id", "input", "expected", "metadata", "tags"}
    assert row["input"] == {"text": "templated_human standup 0"}
    assert row["expected"] == {"label": "human"}
    assert row["metadata"] == {
        "workspace": "kestrel-bank",
        "channel": "#daily-standup",
        "category": "templated_human",
    }
