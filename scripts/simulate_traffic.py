"""Replay synthetic Slack traffic through Slopbot to stage a prompt regression in Braintrust.

Each message goes through the production detect() call (Opus 5.5, medium effort), traced into
the Slopbot project the way the Slack bot traces real checks. The first 35% of the timeline
runs prompt 1.3 (release 2026.11.18), the rest 1.4 (release 2026.11.25). After each check,
simulated people react: thumbs up/down (`slack_thumbs`, with a comment sometimes) and
compliance-reviewer adjudications (`expected` label plus `reviewer_confirmed_ai`).

Traces carry only what production would: the text, verdict, surface, workspace, channel,
prompt_version, release, word count and cost. The message category and true label go only to
evals/data/sim_ground_truth.jsonl (gitignored), so the regression has to be found from the text,
verdicts and feedback.

Usage:
  uv run python scripts/simulate_traffic.py --dry-run     # fake verdicts; no API calls or writes
  uv run python scripts/simulate_traffic.py --limit 20    # a stratified sample
  uv run python scripts/simulate_traffic.py               # everything not already run

Messages already in the ground-truth file (same seed) are skipped, so a --limit run followed by
a full run logs each message once. --fresh runs them again.

AI-written texts (Haiku/Sonnet, effort low) are cached in evals/data/sim_generated.jsonl
(gitignored) so reruns use the same text.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics
import sys
import threading
import time
import uuid
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

from evals.common import DATA_DIR, read_jsonl  # noqa: E402
from scripts.sim_corpus import (  # noqa: E402
    LABELS,
    SEED,
    PlannedMessage,
    build_plan,
    stratified_sample,
    word_count,
)
from slopbot.config import Settings, get_settings  # noqa: E402
from slopbot.gateway import SPEND, iap_source, make_anthropic_client, verify_models  # noqa: E402
from slopbot.pricing import estimate_cost_usd  # noqa: E402

GROUND_TRUTH = DATA_DIR / "sim_ground_truth.jsonl"
GEN_CACHE = DATA_DIR / "sim_generated.jsonl"

DETECTOR_MODEL = "claude-opus-5-5"  # production default
DETECTOR_EFFORT = "medium"  # production default
GEN_EFFORT = "low"
GEN_SYSTEM = (
    "You are a helpful assistant. Reply with only the Slack message text, ready to paste: no "
    "preamble, no surrounding quotes, and no notes afterward."
)
VERSIONS = ("1.3", "1.4")
VERDICTS = ("ai", "mixed", "unsure", "human")

# --- simulated feedback ------------------------------------------------------------------------

ANNOYED = {
    "standup": (
        "I wrote this. It's our standup template.",
        "it's literally the standup format from the team wiki",
        "we all use Yesterday/Today/Blockers. that's not AI, that's process",
        "typed this on my phone in the elevator. not AI",
        "following the standup template = AI now? cool",
        "same format I've posted every morning for two years",
    ),
    "attestation": (
        "This is the attestation format compliance makes us use",
        "Got pulled into a compliance review over this. Human. Me.",
        "compliance REQUIRES this exact format and now it's flagged as AI??",
        "my manager asked why my attestation got flagged. I wrote it myself",
        "I've filed this exact attestation every quarter for 3 years",
        "it's a checklist. compliance gave us the checklist.",
    ),
    "incident": (
        "the incident template has those headers. I just filled it in",
        "I was on the bridge for this incident and wrote the recap myself. not a bot",
        "Summary/Impact/Next steps is the postmortem template, come on",
        "wrote this at 1am after the incident. very much human",
    ),
    "weekly": (
        "weekly status template. I wrote every word",
        "this is the format my manager asks for every friday",
        "so using the status template means AI now?",
    ),
}
TRIVIAL_COMPLAINTS = (
    "why does a thumbs up take 6 seconds to check",
    "it's a thumbs up. what is there to judge",
    "this took longer than typing the message",
    "pls stop checking one-word replies",
    "I said ok. that's the whole message",
)
REVIEWER_HUMAN = "Reviewer: human-authored, matches the team's required template."
REVIEWER_AI_CONFIRMED = (
    "Reviewer: AI-generated. Author confirmed they drafted it with an assistant.",
    "Reviewer: confirmed AI-written.",
    "Reviewer: agree, AI-generated.",
)
REVIEWER_AI_MISSED = (
    "Reviewer: AI-generated. Author confirmed using an assistant; the verdict missed it.",
    "Reviewer: this was AI-drafted, verdict was wrong.",
)


@dataclass(frozen=True)
class FeedbackAction:
    name: str  # thumbs_up | thumbs_down | reviewer
    scores: dict[str, float]
    comment: str | None = None
    expected: dict[str, str] | None = None


def _thumbs(up: bool, comment: str | None = None) -> FeedbackAction:
    name = "thumbs_up" if up else "thumbs_down"
    return FeedbackAction(name, {"slack_thumbs": 1.0 if up else 0.0}, comment)


def _reviewer(label: str, confirmed_ai: bool, comment: str) -> FeedbackAction:
    return FeedbackAction(
        "reviewer",
        {"reviewer_confirmed_ai": 1.0 if confirmed_ai else 0.0},
        comment,
        {"label": label},
    )


def plan_feedback(
    category: str, subtype: str, verdict: str, rng: random.Random
) -> list[FeedbackAction]:
    """What simulated people do after seeing a verdict."""
    actions: list[FeedbackAction] = []
    if category == "templated_human" and verdict in ("ai", "mixed"):
        if rng.random() < 0.75:
            actions.append(_thumbs(False, rng.choice(ANNOYED[subtype])))
            if rng.random() < 0.60:
                actions.append(_reviewer("human", False, REVIEWER_HUMAN))
        return actions
    if category == "trivial":
        if rng.random() < 0.05:
            actions.append(_thumbs(False, rng.choice(TRIVIAL_COMPLAINTS)))
        return actions
    if category == "ai_generated" and verdict == "ai":
        if rng.random() < 0.30:
            actions.append(_thumbs(True))
        if rng.random() < 0.40:
            actions.append(_reviewer("ai", True, rng.choice(REVIEWER_AI_CONFIRMED)))
    elif category == "ai_generated" and verdict == "human":
        if rng.random() < 0.30:
            actions.append(_reviewer("ai", False, rng.choice(REVIEWER_AI_MISSED)))
    elif category == "casual_human" and verdict == "human" and rng.random() < 0.20:
        actions.append(_thumbs(True))
    # Noise: a few correct verdicts that got nothing above get a thumbs down anyway.
    if not actions and verdict == LABELS[category] and rng.random() < 0.05:
        actions.append(_thumbs(False))
    return actions


# --- AI-written texts --------------------------------------------------------------------------


def _gen_key(m: PlannedMessage) -> str:
    return hashlib.sha1(f"{m.gen_model}|{m.gen_prompt}".encode()).hexdigest()[:16]


def _word_bounds(m: PlannedMessage) -> tuple[int, int]:
    return (40, 200) if m.category == "ai_generated" else (30, 170)


def _clean(text: str) -> str:
    text = text.strip()
    if text.startswith("```") and text.endswith("```"):
        text = text.strip("`").strip()
    if len(text) > 1 and text[0] == text[-1] and text[0] in "\"'":
        text = text[1:-1].strip()
    return text


def _usage(response: Any) -> dict[str, int]:
    keys = (
        "input_tokens",
        "output_tokens",
        "cache_read_input_tokens",
        "cache_creation_input_tokens",
    )
    return {k: getattr(response.usage, k, 0) or 0 for k in keys}


def generate_one(client: Any, m: PlannedMessage) -> tuple[str | None, float]:
    """Have m.gen_model write the text, retrying when it misses the length bounds."""
    lo, hi = _word_bounds(m)
    cost = 0.0
    for _ in range(3):
        SPEND.take_last()
        response = client.beta.messages.create(
            model=m.gen_model,
            max_tokens=4000,
            system=GEN_SYSTEM,
            output_config={"effort": GEN_EFFORT},
            messages=[{"role": "user", "content": m.gen_prompt}],
        )
        charged = SPEND.take_last()
        cost += (
            charged
            if charged is not None
            else (estimate_cost_usd(m.gen_model, _usage(response)) or 0.0)
        )
        if response.stop_reason != "end_turn":
            continue
        text = _clean("".join(b.text for b in response.content if b.type == "text"))
        if lo <= word_count(text) <= hi:
            return text, cost
    return None, cost


def _compose(m: PlannedMessage, body: str) -> str:
    if m.category == "mixed":
        return f"{m.human_prefix}\n\n{body}"
    return body


def fill_generated(
    messages: Sequence[PlannedMessage], settings: Settings, dry_run: bool, concurrency: int
) -> tuple[float, list[PlannedMessage]]:
    """Fill in AI-written texts from the cache, generating what's missing.

    Returns (generation cost, messages that couldn't be generated).
    """
    cache = {r["key"]: r for r in read_jsonl(GEN_CACHE)} if GEN_CACHE.exists() else {}
    todo = []
    for m in messages:
        if not m.needs_generation:
            continue
        hit = cache.get(_gen_key(m))
        if hit:
            m.text = _compose(m, hit["text"])
        elif dry_run:
            m.text = _compose(m, f"[dry run: {m.gen_model} would write this] {m.gen_prompt}")
        else:
            todo.append(m)
    if not todo:
        return 0.0, []

    print(f"Generating {len(todo)} AI-written texts (Haiku/Sonnet, effort {GEN_EFFORT})...")
    client = make_anthropic_client(settings)  # not wrapped: generation isn't Slopbot traffic
    lock = threading.Lock()
    total, failed = 0.0, []
    GEN_CACHE.parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = {pool.submit(generate_one, client, m): m for m in todo}
        for future in as_completed(futures):
            m = futures[future]
            try:
                body, cost = future.result()
            except Exception as e:  # noqa: BLE001 - report and keep going
                print(f"  generation failed for {m.message_id}: {e}")
                failed.append(m)
                continue
            total += cost
            if body is None:
                failed.append(m)
                continue
            m.text = _compose(m, body)
            with lock, open(GEN_CACHE, "a", encoding="utf-8") as f:
                row = {"key": _gen_key(m), "model": m.gen_model, "text": body, "cost": cost}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return total, failed


# --- running checks ----------------------------------------------------------------------------

# Dry-run stand-in for the detector: (ai, mixed, unsure, human) probabilities.
FAKE_RATES: dict[tuple[str, str], tuple[float, ...]] = {
    ("templated_human", "1.3"): (0.03, 0.02, 0.10, 0.85),
    ("templated_human", "1.4"): (0.45, 0.05, 0.25, 0.25),
}
FAKE_DEFAULT_RATES: dict[str, tuple[float, ...]] = {
    "templated_human": (0.03, 0.02, 0.10, 0.85),
    "casual_human": (0.03, 0.02, 0.10, 0.85),
    "trivial": (0.0, 0.0, 0.9, 0.1),
    "ai_generated": (0.80, 0.05, 0.05, 0.10),
    "mixed": (0.40, 0.45, 0.05, 0.10),
}


def fake_verdict(m: PlannedMessage, rng: random.Random) -> tuple[str, int]:
    rates = FAKE_RATES.get((m.category, m.prompt_version), FAKE_DEFAULT_RATES[m.category])
    verdict = rng.choices(VERDICTS, weights=rates)[0]
    prob = {"ai": 85, "mixed": 60, "unsure": 50, "human": 12}[verdict] + rng.randint(-8, 8)
    return verdict, prob


def detect_kwargs(m: PlannedMessage) -> dict[str, Any]:
    """Exactly what production passes to detect(), plus the trace labels. No ground truth."""
    return {
        "surface": m.surface,
        "workspace": m.workspace,
        # DMs have no channel name; the message was pasted in from somewhere else.
        "channel": None if m.surface == "dm" else m.channel,
    }


def run_one(
    m: PlannedMessage, base: Settings, logger: Any, seed: int, run_id: str, dry_run: bool
) -> dict[str, Any]:
    span_id = root_span_id = served_model = cost_source = None
    cost: float | None = None
    if dry_run:
        verdict, prob = fake_verdict(m, random.Random(f"{seed}:{m.message_id}:fake"))
        latency = 0.0
    else:
        from slopbot.detector import detect

        settings = replace(
            base,
            model=DETECTOR_MODEL,
            effort=DETECTOR_EFFORT,
            prompt_version=m.prompt_version,
            release=m.release,
        )
        started = time.perf_counter()
        result = detect(m.text, (), settings=settings, **detect_kwargs(m))
        latency = time.perf_counter() - started
        verdict, prob = result.verdict.verdict, result.verdict.ai_probability
        span_id, root_span_id = result.span_id, result.root_span_id
        served_model = result.served_model
        if result.cost_usd is not None:
            cost, cost_source = result.cost_usd, "gateway"
        else:
            cost, cost_source = result.cost_usd_est, "estimate"

    actions = plan_feedback(
        m.category, m.subtype, verdict, random.Random(f"{seed}:{m.message_id}:feedback")
    )
    if logger is not None and span_id:
        for a in actions:
            logger.log_feedback(
                id=span_id,
                scores=a.scores,
                comment=a.comment,
                expected=a.expected,
                source="external",
            )
    return {
        "run_id": run_id,
        "seed": seed,
        "message_id": m.message_id,
        "position": m.position,
        "span_id": span_id,
        "root_span_id": root_span_id,
        "workspace": m.workspace,
        "channel": m.channel,
        "surface": m.surface,
        "category": m.category,
        "subtype": m.subtype,
        "true_label": m.label,
        "prompt_version": m.prompt_version,
        "release": m.release,
        "verdict": verdict,
        "ai_probability": prob,
        "cost_usd": cost,
        "cost_source": cost_source,
        "latency_s": round(latency, 3),
        "served_model": served_model,
        "gen_model": m.gen_model,
        "feedback": [a.name for a in actions],
        "text": m.text,
    }


def run_all(
    messages: Sequence[PlannedMessage],
    base: Settings,
    logger: Any,
    seed: int,
    dry_run: bool,
    concurrency: int,
) -> tuple[list[dict[str, Any]], list[tuple[str, str]]]:
    run_id = uuid.uuid4().hex[:12]
    rows: list[dict[str, Any]] = []
    errors: list[tuple[str, str]] = []
    lock = threading.Lock()
    started = time.perf_counter()
    if not dry_run:
        GROUND_TRUTH.parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        # Submitted in timeline order, so 1.3 traffic lands before 1.4 traffic.
        futures = {
            pool.submit(run_one, m, base, logger, seed, run_id, dry_run): m for m in messages
        }
        for future in as_completed(futures):
            m = futures[future]
            try:
                row = future.result()
            except Exception as e:  # noqa: BLE001 - one failure shouldn't stop the run
                errors.append((m.message_id, f"{type(e).__name__}: {e}"))
                continue
            with lock:
                rows.append(row)
                if not dry_run:
                    with open(GROUND_TRUTH, "a", encoding="utf-8") as f:
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
                done = len(rows) + len(errors)
                if done % 25 == 0 or done == len(messages):
                    elapsed = time.perf_counter() - started
                    print(f"  {done}/{len(messages)} checked ({elapsed:.0f}s)")
    return sorted(rows, key=lambda r: r["position"]), errors


# --- summary -----------------------------------------------------------------------------------


def _pct(num: int, den: int) -> str:
    return f"{num}/{den} ({num / den:.1%})" if den else "-"


def _quantile(values: Sequence[float], q: float) -> float:
    if not values:
        return float("nan")
    if len(values) == 1:
        return values[0]
    return statistics.quantiles(values, n=100, method="inclusive")[round(q * 100) - 1]


def summarize(rows: Sequence[dict[str, Any]], spend_lines: Iterable[str] = ()) -> None:
    cats = list(LABELS)
    print("\nVerdicts by category and prompt version")
    head = "".join(f"{v:>7}" for v in VERDICTS)
    print(f"  {'':<16} | {'1.3:   n' + head} | {'1.4:   n' + head}")
    for cat in cats:
        cells = []
        for version in VERSIONS:
            sub = [r for r in rows if r["category"] == cat and r["prompt_version"] == version]
            counts = Counter(r["verdict"] for r in sub)
            cells.append(f"{len(sub):>8}" + "".join(f"{counts[v]:>7}" for v in VERDICTS))
        print(f"  {cat:<16} | {cells[0]} | {cells[1]}")

    human = [r for r in rows if r["true_label"] == "human"]
    groups: list[tuple[str, list[dict[str, Any]]]] = [("all human messages", human)]
    groups += [(c, [r for r in human if r["category"] == c]) for c in cats if LABELS[c] == "human"]
    groups += [
        (f"human @ {ws}", [r for r in human if r["workspace"] == ws])
        for ws in sorted({r["workspace"] for r in human})
    ]
    for title, wrong in (
        ("False-positive rate on human messages (judged ai or mixed)", ("ai", "mixed")),
        ("Not judged human (ai, mixed, or unsure)", ("ai", "mixed", "unsure")),
    ):
        print(f"\n{title}")
        print(f"  {'':<34} {'prompt 1.3':>16} {'prompt 1.4':>16}")
        for name, group in groups:
            cells = []
            for version in VERSIONS:
                sub = [r for r in group if r["prompt_version"] == version]
                cells.append(_pct(sum(r["verdict"] in wrong for r in sub), len(sub)))
            print(f"  {name:<34} {cells[0]:>16} {cells[1]:>16}")

    costed = [r for r in rows if r.get("cost_usd") is not None]
    if costed:
        total = sum(r["cost_usd"] for r in costed)
        est = sum(r["cost_source"] == "estimate" for r in costed)
        note = f", {est} estimated from tokens" if est else ""
        print(f"\nDetector cost: ${total:.2f} over {len(costed)} checks{note}")
        for cat in cats:
            sub = [r["cost_usd"] for r in costed if r["category"] == cat]
            if sub:
                print(
                    f"  {cat:<16} ${sum(sub):6.2f}  ({len(sub)} checks, "
                    f"avg {100 * sum(sub) / len(sub):.2f}¢)"
                )
    for line in spend_lines:
        print(line)

    timed = [r for r in rows if r.get("latency_s")]
    if timed:
        trivial = [r["latency_s"] for r in timed if r["category"] == "trivial"]
        other = [r["latency_s"] for r in timed if r["category"] != "trivial"]
        print("\nLatency of detect() (wall clock)      p50      p90")
        for name, values in (("trivial", trivial), ("everything else", other)):
            if values:
                p50, p90 = _quantile(values, 0.5), _quantile(values, 0.9)
                print(f"  {name:<34} {p50:6.1f}s  {p90:6.1f}s")

    print("\nSimulated feedback")
    by_cat: dict[str, Counter[str]] = defaultdict(Counter)
    for r in rows:
        by_cat[r["category"]].update(r["feedback"])
    for cat in cats:
        c = by_cat[cat]
        if c:
            print(
                f"  {cat:<16} thumbs_down {c['thumbs_down']:>3}  thumbs_up {c['thumbs_up']:>3}"
                f"  reviewer {c['reviewer']:>3}"
            )


# --- main --------------------------------------------------------------------------------------


def _prior_rows(seed: int) -> list[dict[str, Any]]:
    if not GROUND_TRUTH.exists():
        return []
    return [r for r in read_jsonl(GROUND_TRUTH) if r.get("seed") == seed]


def _matches_plan(row: dict[str, Any], m: PlannedMessage | None) -> bool:
    """Whether a ground-truth row is for this plan message (human texts must match exactly)."""
    return m is not None and (m.needs_generation or row.get("text") == m.text)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--limit", type=int, help="run a stratified sample of this many messages")
    parser.add_argument("--dry-run", action="store_true", help="fake verdicts, no API calls/writes")
    parser.add_argument("--seed", type=int, default=SEED, help=f"plan seed (default {SEED})")
    parser.add_argument("--fresh", action="store_true", help="rerun messages already logged")
    parser.add_argument("--concurrency", type=int, default=6)
    args = parser.parse_args(argv)

    load_dotenv(ROOT / ".env")
    settings = get_settings()
    plan = build_plan(args.seed)
    by_id = {m.message_id: m for m in plan}
    prior = [r for r in _prior_rows(args.seed) if _matches_plan(r, by_id.get(r["message_id"]))]
    done = {r["message_id"] for r in prior}

    already = 0 if (args.fresh or args.dry_run) else len(done)
    todo = [m for m in plan if not already or m.message_id not in done]
    if args.limit:
        todo = stratified_sample(todo, args.limit, args.seed)
    versions = Counter(m.prompt_version for m in todo)
    print(
        f"Plan: {len(plan)} messages (seed {args.seed}). Running {len(todo)}"
        f" ({versions['1.3']} on prompt 1.3, {versions['1.4']} on 1.4)"
        + (f"; skipping {already} already logged" if already else "")
        + (" [DRY RUN: fake verdicts, nothing sent or written]" if args.dry_run else "")
    )
    if not todo:
        print("Nothing left to run (use --fresh to run again).")
        summarize(prior)
        return 0

    logger = None
    if not args.dry_run:
        if not settings.braintrust_enabled:
            print("BRAINTRUST_API_KEY isn't set (or logging is off); traces are the point.")
            return 2
        gen_models = {m.gen_model for m in todo if m.needs_generation}
        verify_models(
            settings,
            {"detector": DETECTOR_MODEL, **{f"generator[{g}]": g for g in gen_models if g}},
        )
        iap = iap_source(settings)
        if iap is not None:
            iap.token()  # surface IAP setup problems now, not as connection errors later

        import braintrust

        logger = braintrust.init_logger(**settings.braintrust_target)

    gen_cost, failed = fill_generated(todo, settings, args.dry_run, args.concurrency)
    if failed:
        print(f"  {len(failed)} texts couldn't be generated; skipping those messages.")
    todo = [m for m in todo if m.text]

    print(f"Checking {len(todo)} messages with {DETECTOR_MODEL} (effort {DETECTOR_EFFORT})...")
    rows, errors = run_all(todo, settings, logger, args.seed, args.dry_run, args.concurrency)
    if logger is not None:
        logger.flush()
    for message_id, error in errors:
        print(f"  error on {message_id}: {error}")

    spend = []
    if gen_cost:
        spend.append(f"Generation (Haiku/Sonnet): ${gen_cost:.2f}")
    if SPEND.total:
        by_model = ", ".join(f"{k} ${v:.2f}" for k, v in sorted(SPEND.snapshot().items()))
        spend.append(f"Gateway spend this run: ${SPEND.total:.2f} ({by_model})")

    if args.dry_run:
        print("\nSummary of this dry run (fake verdicts):")
        summarize(rows, spend)
    else:
        current = {r["message_id"]: r for r in prior}
        current.update({r["message_id"]: r for r in rows})
        print(
            f"\nThis run: {len(rows)} checks, {len(errors)} errors. Summary of all "
            f"{len(current)} logged messages for seed {args.seed}:"
        )
        summarize(sorted(current.values(), key=lambda r: r["position"]), spend)
        print(f"\nGround truth: {GROUND_TRUTH.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
