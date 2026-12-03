"""Build the "slack-golden-v1" Braintrust dataset from the traffic simulation's ground truth.

About 140 labeled Slack messages from evals/data/sim_ground_truth.jsonl (written by
simulate_traffic.py): 45 templated_human, 45 casual_human and 50 ai_generated. Rows have the
same shape as slop-detection-v1: input {"text"}, expected {"label"}, plus metadata
{workspace, channel, category}. Category is fine here because this is labeled eval data, not
production traces.

Templated and AI rows are spread across their kinds (standups, attestations, incident
write-ups and weekly status; AI recaps, AI standups, announcements...) in proportion to the
traffic, so each kind is represented. The sample is the same every time for a given seed.

Usage:
  uv run python scripts/build_golden.py               # build + upload (replaces the dataset's rows)
  uv run python scripts/build_golden.py --no-upload   # local JSONL only

Then evaluate against it:
  SLOPBOT_EVAL_DATASET=slack-golden-v1 SLOPBOT_PROMPT_VERSION=1.5 SLOPBOT_SKIP_JUDGES=1 \\
    uv run python evals/eval_slopbot.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

from evals.common import DATA_DIR, read_jsonl  # noqa: E402
from scripts.sim_corpus import SEED  # noqa: E402
from scripts.simulate_traffic import GROUND_TRUTH  # noqa: E402

DATASET_NAME = "slack-golden-v1"
OUT = DATA_DIR / "slack_golden_v1.jsonl"
COUNTS = {"templated_human": 45, "casual_human": 45, "ai_generated": 50}


def allocate(sizes: dict[str, int], total: int) -> dict[str, int]:
    """Split `total` across groups in proportion to their sizes (largest remainder)."""
    whole = sum(sizes.values())
    exact = {k: total * n / whole for k, n in sizes.items()}
    out = {k: min(int(v), sizes[k]) for k, v in exact.items()}
    for k in sorted(exact, key=lambda k: exact[k] - int(exact[k]), reverse=True):
        if sum(out.values()) >= total:
            break
        if out[k] < sizes[k]:
            out[k] += 1
    return out


def select(rows: Sequence[dict[str, Any]], seed: int = SEED) -> list[dict[str, Any]]:
    """The golden sample: COUNTS per category, spread across subtypes. Deterministic."""
    rng = random.Random(f"{seed}:golden")
    picked: list[dict[str, Any]] = []
    for category, count in COUNTS.items():
        by_subtype: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in sorted(rows, key=lambda r: r["message_id"]):
            if r["category"] == category:
                by_subtype[r["subtype"]].append(r)
        available = sum(len(v) for v in by_subtype.values())
        if available < count:
            raise SystemExit(f"Only {available} {category} rows in the ground truth; need {count}.")
        quota = allocate({k: len(v) for k, v in by_subtype.items()}, count)
        for subtype, members in sorted(by_subtype.items()):
            picked += rng.sample(members, quota[subtype])
    return picked


def to_dataset_row(r: dict[str, Any]) -> dict[str, Any]:
    label = r["true_label"]
    digest = hashlib.sha1(r["text"].encode("utf-8")).hexdigest()[:16]
    return {
        "id": f"{label}-{digest}",
        "input": {"text": r["text"]},
        "expected": {"label": label},
        "metadata": {
            "workspace": r["workspace"],
            "channel": r["channel"],
            "category": r["category"],
        },
        "tags": [label, r["category"]],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--seed", type=int, default=SEED, help="simulation seed to sample from")
    parser.add_argument("--no-upload", action="store_true", help="write the local JSONL only")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)

    if not GROUND_TRUTH.exists():
        raise SystemExit(f"{GROUND_TRUTH} not found. Run scripts/simulate_traffic.py first.")
    truth = [r for r in read_jsonl(GROUND_TRUTH) if r.get("seed") == args.seed]
    sample = select(truth, args.seed)
    rows = [to_dataset_row(r) for r in sample]
    if len({r["id"] for r in rows}) != len(rows):
        raise SystemExit("Duplicate texts in the sample; check the ground truth.")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Wrote {len(rows)} rows to {args.out.relative_to(ROOT)}")
    for category in COUNTS:
        kinds = Counter(r["subtype"] for r in sample if r["category"] == category)
        detail = ", ".join(f"{k} {n}" for k, n in sorted(kinds.items()))
        print(f"  {category:<16} {sum(kinds.values()):>3}  ({detail})")

    if args.no_upload:
        return 0
    load_dotenv(ROOT / ".env")
    from slopbot.config import get_settings

    settings = get_settings()
    if not settings.braintrust_enabled:
        print("BRAINTRUST_API_KEY isn't set; skipping upload (local file written).")
        return 0

    import braintrust

    dataset = braintrust.init_dataset(**settings.braintrust_target, name=DATASET_NAME)
    keep = {r["id"] for r in rows}
    stale = [row["id"] for row in dataset.fetch() if row["id"] not in keep]
    for row_id in stale:
        dataset.delete(row_id)
    for r in rows:
        dataset.insert(
            id=r["id"],
            input=r["input"],
            expected=r["expected"],
            metadata=r["metadata"],
            tags=r["tags"],
        )
    dataset.flush()
    removed = f", removed {len(stale)} stale rows" if stale else ""
    print(f"Uploaded {len(rows)} rows to Braintrust dataset {DATASET_NAME!r}{removed}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
