"""Synthetic Slack traffic for the prompt-regression simulation (see simulate_traffic.py).

build_plan(seed) returns ~400 messages in timeline order, the same every time for a given seed.
Human messages (templated, casual, trivial) are filled in here from templates and word lists,
with no LLM involved. AI-generated messages and the AI bodies of mixed messages carry a
generation prompt, and simulate_traffic.py has Claude Haiku or Sonnet write them.

Category, subtype and true label exist only on PlannedMessage and in the gitignored
ground-truth file. Traces get only the text, workspace, channel and surface.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

SEED = 7
V13_SHARE = 0.35  # the first 35% of the timeline runs prompt 1.3, the rest 1.4
RELEASES = {"1.3": "2026.11.18", "1.4": "2026.11.25"}

GEN_MODELS = ("claude-haiku-5-5", "claude-sonnet-5-5")

LABELS = {
    "templated_human": "human",
    "casual_human": "human",
    "trivial": "human",
    "ai_generated": "ai",
    "mixed": "mixed",
}

# Messages per workspace and category: 400 total, kestrel-bank 40% and the others 20% each.
MIX: dict[str, dict[str, int]] = {
    "kestrel-bank": {
        "templated_human": 75,
        "casual_human": 35,
        "trivial": 25,
        "ai_generated": 20,
        "mixed": 5,
    },
    "brightwater-insurance": {
        "templated_human": 5,
        "casual_human": 25,
        "trivial": 18,
        "ai_generated": 27,
        "mixed": 5,
    },
    "solano-health": {
        "templated_human": 5,
        "casual_human": 25,
        "trivial": 19,
        "ai_generated": 26,
        "mixed": 5,
    },
    "ironbridge-capital": {
        "templated_human": 5,
        "casual_human": 25,
        "trivial": 18,
        "ai_generated": 27,
        "mixed": 5,
    },
}

KESTREL_CHANNELS = ("#daily-standup", "#trading-attestations", "#ops-incidents", "#team-random")
OTHER_CHANNELS = ("#general", "#eng", "#sales", "#marketing", "#incidents")

# How a check reaches Slopbot, as slack_app.py labels it, with rough real-world proportions.
SURFACES = (
    ("mention:thread_parent", 35),
    ("shortcut", 30),
    ("mention:previous", 15),
    ("dm", 12),
    ("mention:self", 8),
)


@dataclass(frozen=True)
class World:
    company: str
    systems: tuple[str, ...]
    ticket_prefixes: tuple[str, ...]
    teams: tuple[str, ...]
    clients: tuple[str, ...]


WORLDS: dict[str, World] = {
    "kestrel-bank": World(
        company="Kestrel Bank, a mid-size commercial and investment bank",
        systems=(
            "ledger-sync",
            "TradeCapture",
            "riskd",
            "FXGate",
            "recon-batch",
            "PaySwitch",
            "custody-api",
            "kyc-svc",
            "Atlas",
            "rates-pricer",
        ),
        ticket_prefixes=("OPS", "RISK", "TRD", "CHG"),
        teams=("Rates", "FX", "Credit", "Treasury Ops", "Payments", "Equities"),
        clients=(
            "Halden Freight",
            "Marrow & Lyle",
            "Corvid Foods",
            "Pellham Group",
            "Northgate Utilities",
        ),
    ),
    "brightwater-insurance": World(
        company="Brightwater Insurance, a property and casualty insurer",
        systems=(
            "ClaimsHub",
            "PolicyCore",
            "quote-engine",
            "rater",
            "docgen",
            "fnol-intake",
            "billing-svc",
        ),
        ticket_prefixes=("CLM", "PA", "BW"),
        teams=("Claims", "Underwriting", "Personal Lines", "Commercial", "Billing"),
        clients=("Ostrander Realty", "Fenwick Marine", "Larch Valley Schools", "Tamsin Logistics"),
    ),
    "solano-health": World(
        company="Solano Health, a regional hospital network",
        systems=(
            "patient-portal",
            "EHR bridge",
            "scheduling-svc",
            "claims-837",
            "HL7 feed",
            "pharmacy-sync",
            "badge-access",
        ),
        ticket_prefixes=("SH", "PORT", "EHR"),
        teams=("Clinical Apps", "Revenue Cycle", "Patient Access", "Pharmacy IT", "Data"),
        clients=(
            "Mercy Ridge clinic",
            "Solano East",
            "Vallejo outpatient",
            "Fairfield urgent care",
        ),
    ),
    "ironbridge-capital": World(
        company="Ironbridge Capital, an asset manager",
        systems=(
            "portfolio-svc",
            "OMS",
            "pricing-feed",
            "NAV calc",
            "data-lake",
            "risk-engine",
            "client-reporting",
        ),
        ticket_prefixes=("IB", "OMS", "DATA"),
        teams=("Fixed Income", "Quant", "Client Reporting", "Ops", "Trading"),
        clients=(
            "Carrow Pension Fund",
            "Elm Street Endowment",
            "Brackley Family Office",
            "Wexford Trust",
        ),
    ),
}

FIRST_NAMES = (
    "Priya",
    "Marcus",
    "Dana",
    "Tomás",
    "Aisha",
    "Ken",
    "Leah",
    "Owen",
    "Sofia",
    "Raj",
    "Grace",
    "Mateo",
    "Nina",
    "Jamal",
    "Hannah",
    "Wei",
    "Carlos",
    "Ellie",
    "Sam",
    "Ines",
    "Theo",
    "Maya",
    "Andre",
    "Yuki",
    "Ruth",
    "Dev",
    "Bea",
    "Kofi",
    "Lena",
    "Jonah",
)
LAST_NAMES = (
    "Feld",
    "Okafor",
    "Nguyen",
    "Brennan",
    "Haddad",
    "Lindqvist",
    "Moreau",
    "Patel",
    "Kowalski",
    "Reyes",
    "Abara",
    "Sato",
    "Whitfield",
    "Duarte",
    "Hale",
)
FOOD_PLACES = (
    "the taco place",
    "Sal's",
    "the ramen spot",
    "Pho 88",
    "the food trucks",
    "Bánh Mì Co",
)
TICKERS = ("NVTA", "KLMR", "BXRT", "HALO", "PNRG", "TRVX")
DAYS = ("mon", "tues", "wed", "thurs", "fri")

TYPOS = {
    "the": "teh",
    "with": "wiht",
    "because": "becuase",
    "should": "shoudl",
    "waiting": "wating",
    "before": "befor",
    "review": "reivew",
    "staging": "stagign",
    "tomorrow": "tmrw",
    "definitely": "definately",
    "access": "acess",
    "until": "untill",
}


@dataclass
class PlannedMessage:
    workspace: str
    channel: str
    category: str
    subtype: str
    text: str | None = None  # None until generated
    gen_model: str | None = None
    gen_prompt: str | None = None
    human_prefix: str | None = None  # mixed: the human first line
    target_words: int | None = None
    message_id: str = ""
    position: int = -1
    surface: str = ""
    prompt_version: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def label(self) -> str:
        return LABELS[self.category]

    @property
    def needs_generation(self) -> bool:
        return self.gen_prompt is not None

    @property
    def release(self) -> str:
        return RELEASES[self.prompt_version]


# --- helpers -----------------------------------------------------------------------------------


def _fill(rng: random.Random, world: World) -> dict[str, Any]:
    s1, s2 = rng.sample(world.systems, 2)
    n1, n2 = rng.sample(FIRST_NAMES, 2)
    h1 = rng.randint(7, 15)
    m1 = rng.randint(0, 59)
    dur = rng.randint(6, 95)
    end = h1 * 60 + m1 + dur
    return {
        "name": n1,
        "name2": n2,
        "last": rng.choice(LAST_NAMES),
        "team": rng.choice(world.teams),
        "system": s1,
        "system2": s2,
        "ticket": f"{rng.choice(world.ticket_prefixes)}-{rng.randint(1000, 9999)}",
        "ticket2": f"{rng.choice(world.ticket_prefixes)}-{rng.randint(1000, 9999)}",
        "client": rng.choice(world.clients),
        "n": rng.randint(2, 40),
        "big": f"{rng.randint(1, 9)},{rng.randint(100, 999)}",
        "mins": dur,
        "t1": f"{h1:02d}:{m1:02d}",
        "t2": f"{end // 60:02d}:{end % 60:02d}",
        "time": rng.choice(("10am", "2pm", "4:30", "noon", "9:15", "3pm")),
        "amount": rng.choice(
            (
                f"${rng.randint(2, 95)},{rng.randint(100, 999)}",
                f"${rng.randint(1, 9)}.{rng.randint(1, 9)}M",
                f"${rng.randint(120, 480)}",
            )
        ),
        "day": rng.choice(DAYS),
        "date": f"11/{rng.randint(9, 27)}",
        "pct": rng.randint(3, 38),
        "gift": f"${rng.randint(260, 900)}",
        "deal": f"${rng.randint(40, 900)}k",
        "acct1": str(rng.randint(1000, 9999)),
        "acct2": str(rng.randint(1000, 9999)),
        "ticker": rng.choice(TICKERS),
        "food_place": rng.choice(FOOD_PLACES),
    }


def _md(rng: random.Random, month_lo: int, day_lo: int, month_hi: int, day_hi: int) -> str:
    """A random M/D date between two dates (inclusive), as people write them in Slack."""
    lo, hi = (month_lo, day_lo), (month_hi, day_hi)
    while True:
        month, day = rng.randint(month_lo, month_hi), rng.randint(1, 28)
        if lo <= (month, day) <= hi:
            return f"{month}/{day}"


def _line(rng: random.Random, fill: dict[str, Any]) -> dict[str, Any]:
    """Values for one line or bullet: the message's systems, tickets, team, client and incident
    times, plus a fresh date, people, count and amount, so a message doesn't reuse one date or
    one coworker everywhere."""
    n1, n2 = rng.sample(FIRST_NAMES, 2)
    return {
        **fill,
        "name": n1,
        "name2": n2,
        "n": rng.randint(2, 40),
        "pct": rng.randint(3, 38),
        "day": rng.choice(DAYS),
        "time": rng.choice(("10am", "2pm", "4:30", "noon", "9:15", "3pm")),
        "date": _md(rng, 11, 9, 11, 27),
        "amount": rng.choice(
            (
                f"${rng.randint(2, 95)},{rng.randint(100, 999)}",
                f"${rng.randint(1, 9)}.{rng.randint(1, 9)}M",
                f"${rng.randint(120, 480)}",
            )
        ),
    }


def _fmt(rng: random.Random, template: str, fill: dict[str, Any]) -> str:
    return template.format_map(_line(rng, fill))


def _pick(rng: random.Random, pool: Sequence[str], k: int, fill: dict[str, Any]) -> list[str]:
    return [_fmt(rng, t, fill) for t in rng.sample(list(pool), k)]


def _slip(text: str, rng: random.Random) -> str:
    """One small human slip: a typo, a lowercase start, or a dropped final period."""
    kind = rng.choice(("typo", "typo", "lower", "period"))
    if kind == "typo":
        words = text.split(" ")
        present = sorted({w.lower() for w in words if w.lower() in TYPOS})
        if present:
            target = rng.choice(present)  # pick the word first, so "the" doesn't dominate
            i = rng.choice([i for i, w in enumerate(words) if w.lower() == target])
            words[i] = TYPOS[target]
            return " ".join(words)
        kind = "lower"
    if kind == "lower":
        return text[:1].lower() + text[1:]
    return text[:-1] if text.endswith(".") else text


def word_count(text: str) -> int:
    return len(text.split())


# --- templated human: standups, attestations, incident write-ups, weekly status ---------------

STANDUP_LABELS = (
    ("Yesterday:", "Today:", "Blockers:"),
    ("*Yesterday*", "*Today*", "*Blockers*"),
    ("Y:", "T:", "B:"),
    ("yesterday:", "today:", "blockers:"),
)
YESTERDAY = (
    "finished the {system} retry fix ({ticket}), it's in review",
    "paired with {name} on {ticket}",
    "got the {system} build green again after the dependency bump",
    "reviewed {name}'s PR for {ticket2}",
    "on-call handoff. one page at 2am for {system} disk space, cleared it",
    "wrote the runbook section for {system} failover",
    "closed out {ticket} and {ticket2}",
    "moved {n} cron jobs off the old {system} box",
    "mostly meetings (quarterly planning)",
    "tracked down the {system2} timeout, it's the connection pool size",
    "load tested {system} at 2x, p99 held under 400ms",
    "cleaned up alerts for {system}, killed {n} noisy ones",
    "demo'd {ticket} to {name}, small UI fixes requested",
    "migrated the {team} reports to the new {system2} schema",
)
TODAY = (
    "deploy {ticket} to prod after the {time} change window",
    "start on {ticket2}, the {system} timeout thing",
    "sync with {name} re: {system2} access",
    "finish the {system} dashboard for {name}",
    "get {ticket} to QA by EOD",
    "chase infra about the {system2} replica",
    "write tests for {ticket}",
    "backfill the {n} missing records in {system}",
    "{team} sprint planning at {time}",
    "pair with {name2} on the {system} upgrade",
)
BLOCKERS = (
    "none",
    "None",
    "n/a",
    "nothing new",
    "waiting on infra for {system2} access ({ticket2})",
    "need sign-off from {name} before the prod push",
    "{system} staging is down again ({ticket2})",
    "still no read access to the {system2} replica, ticket in since {day}",
)
STANDUP_HEADERS = ("", "", "standup {date}", "Standup - {day}", "{name} standup")

KESTREL_YESTERDAY = (
    "recon break on the {team} desk, {n} trades with stale FX rates, fixed and reran",
    "EOD position file to {system} was late again, added a retry",
    "worked the {amount} settlement mismatch with Treasury Ops, resolved",
    "updated the {system} limits config for the {team} desk ({ticket})",
)


def standup(rng: random.Random, world: World, ws: str) -> str:
    fill = _fill(rng, world)
    ylab, tlab, blab = rng.choice(STANDUP_LABELS)
    bullet = rng.choice(("- ", "• ", "* "))
    pool = YESTERDAY + (KESTREL_YESTERDAY if ws == "kestrel-bank" else ())
    yesterday = _pick(rng, pool, rng.randint(1, 3), fill)
    today = _pick(rng, TODAY, rng.randint(1, 3), fill)
    blocker = _fmt(rng, rng.choice(BLOCKERS), fill)
    lines = []
    header = _fmt(rng, rng.choice(STANDUP_HEADERS), fill)
    if header:
        lines.append(header)
    lines.append(ylab)
    lines += [bullet + item for item in yesterday]
    lines.append(tlab)
    lines += [bullet + item for item in today]
    if rng.random() < 0.5:
        lines.append(f"{blab} {blocker}")
    else:
        lines += [blab, bullet + blocker]
    return "\n".join(lines)


ATTESTATION_TITLES = (
    "Q4 2026 Personal Trading Attestation - {first} {last}, {team} desk",
    "Quarterly PA attestation (Q4 2026) - {first} {last}",
    "Q4-2026 attestation | {first} {last} | {team}",
    "Personal account dealing attestation Q4 2026 - {first} {last} ({team})",
)
# (statement, optional detail that only makes sense on that statement)
ATTESTATION_ITEMS = (
    (
        "I have disclosed all brokerage accounts in which I have a beneficial interest",
        " (accounts ending {acct1} and {acct2})",
    ),
    (
        "All personal trades this quarter were pre-cleared under policy TC-112",
        " ({n} trades this quarter)",
    ),
    ("I have not traded any security on the restricted or watch list", None),
    ("All personal positions were held for at least 30 days", None),
    (
        "I have reported all gifts and entertainment over $250",
        " (1 item, {gift} dinner with {client}, logged {gift_date})",
    ),
    ("I have not received or passed on MNPI outside approved wall-crossing procedures", None),
    ("My outside business activities are up to date in ComplianceHub", None),
    ("I completed the annual Market Abuse training on {train_date}", None),
)
PRE_CLEARED, HELD_30_DAYS = 1, 3
# (exception, the checklist item it's an exception to, if any)
ATTESTATION_EXCEPTIONS = (
    ("none", None),
    ("None.", None),
    ("N/A", None),
    ("none to report", None),
    ("1 late pre-clear ({ticket}), self-reported {exc_date}", PRE_CLEARED),
    (
        "sold {n}0 sh {ticker} on day 27 of the 30-day hold (hardship exemption), approved by "
        "{name} in Compliance {exc_date} ({ticket})",
        HELD_30_DAYS,
    ),
)


def attestation(rng: random.Random, world: World, ws: str) -> str:
    fill = _fill(rng, world)
    fill["first"] = rng.choice(FIRST_NAMES)
    # Each date on the form has its own plausible place in the year: training earlier, gifts
    # and exceptions during the quarter, the signature last.
    fill["train_date"] = _md(rng, 2, 1, 10, 28)
    fill["gift_date"] = _md(rng, 10, 1, 11, 14)
    fill["exc_date"] = _md(rng, 10, 1, 11, 14)
    fill["sign_date"] = _md(rng, 11, 16, 11, 27)
    style = rng.choice(("check", "yes", "numbered"))
    exception, excepted_item = rng.choice(ATTESTATION_EXCEPTIONS)
    idxs = set(rng.sample(range(len(ATTESTATION_ITEMS)), rng.randint(4, 6)))
    if excepted_item is not None:
        idxs.add(excepted_item)  # an exception always refers to a line on the form
    lines = [_fmt(rng, rng.choice(ATTESTATION_TITLES), fill), ""]
    for i, idx in enumerate(sorted(idxs), 1):  # the form's order
        statement, detail_tpl = ATTESTATION_ITEMS[idx]
        statement = _fmt(rng, statement, fill)
        if idx == excepted_item:  # answered "no", with the reason under Exceptions
            lines.append(
                {
                    "check": f"[ ] {statement} (see exceptions)",
                    "yes": f"- {statement}: No, see exceptions",
                    "numbered": f"{i}. {statement} - N (see exceptions)",
                }[style]
            )
            continue
        detail = _fmt(rng, detail_tpl, fill) if detail_tpl and rng.random() < 0.5 else ""
        if style == "check":
            lines.append(f"[x] {statement}{detail}")
        elif style == "yes":
            lines.append(f"- {statement}: Yes{detail}")
        else:
            lines.append(f"{i}. {statement} - Y{detail}")
    lines.append("")
    lines.append("Exceptions: " + _fmt(rng, exception, fill))
    sign = rng.choice(
        ("Signed: {f}. {last}, {sign_date}/2026", "Attested by {first} {last}, {sign_date}")
    )
    lines.append(sign.format_map({**fill, "f": fill["first"][0]}))
    return "\n".join(lines)


INCIDENT_TITLES = (
    "Incident recap: {system} outage ({ticket})",
    "*{ticket} - {system} degraded {day} morning*",
    "INC-{n}{n} write-up",
    "postmortem summary for {day}'s {system} issue",
    "{ticket} incident summary",
)
INCIDENT_SUMMARY = (
    "{system} stopped consuming from the {system2} queue at {t1} after a config push. "
    "Rolled back at {t2}.",
    "Cert on the {system} load balancer expired at {t1}. Renewed and restarted by {t2}.",
    "A schema change in {system2} broke the {system} nightly job. Hotfix deployed at {t2}.",
    "{system} ran out of DB connections at {t1} during the batch window. Bumped the pool, "
    "recovered {t2}.",
    "Bad deploy of {system} ({ticket2}) at {t1}, error rate spiked to {pct}%. Rolled back {t2}.",
)
INCIDENT_IMPACT = (
    "~{big} transactions delayed {mins} min, no data loss.",
    "{amount} in settlements pushed to next day.",
    "{n} clients saw stale data in the portal for ~{mins} min.",
    "No customer impact. Internal reports were late.",
    "{team} team couldn't book for {mins} min, {n} manual tickets raised.",
)
INCIDENT_ROOT_CAUSE = (
    "config change skipped the CHG review",
    "no alert on queue lag",
    "cert renewal reminder went to a dead mailbox",
    "pool size never revisited after the volume increase",
)
INCIDENT_STEPS = (
    "add alerting on consumer lag over 5 min ({ticket2})",
    "{name} to update the CHG checklist",
    "review with {team} on {day}",
    "backfill the {n} missing records (done, verified by {name2})",
    "move cert renewals to the automated job",
    "load test {system} before the next release",
    "add {system} to the on-call runbook",
)


def incident(rng: random.Random, world: World, ws: str) -> str:
    fill = _fill(rng, world)
    labels = rng.choice(
        (
            ("Summary:", "Impact:", "Root cause:", "Next steps:"),
            ("*Summary*", "*Impact*", "*Root cause*", "*Next steps*"),
            ("summary:", "impact:", "root cause:", "next steps:"),
        )
    )
    lines = [_fmt(rng, rng.choice(INCIDENT_TITLES), fill)]
    lines.append(f"{labels[0]} {_fmt(rng, rng.choice(INCIDENT_SUMMARY), fill)}")
    lines.append(f"{labels[1]} {_fmt(rng, rng.choice(INCIDENT_IMPACT), fill)}")
    if rng.random() < 0.5:
        lines.append(f"{labels[2]} {rng.choice(INCIDENT_ROOT_CAUSE)}")
    lines.append(labels[3])
    lines += ["- " + step for step in _pick(rng, INCIDENT_STEPS, rng.randint(2, 3), fill)]
    if rng.random() < 0.5:
        lines.append(f"Owner: {fill['name']}")
    return "\n".join(lines)


WEEKLY_DONE = (
    "shipped {ticket} ({system} retries)",
    "closed {n} tickets in the {team} queue",
    "{client} renewal signed, {amount}",
    "migrated {system2} reports to the new schema",
    "onboarded {name} to the {system} rotation",
)
WEEKLY_IN_PROGRESS = (
    "{system} upgrade, ~{pct}% done",
    "{ticket2} with {name}",
    "Q1 planning doc, first draft out {day}",
    "vendor eval for the {system2} replacement",
)
WEEKLY_RISKS = (
    "none",
    "{system2} access still pending ({ticket2})",
    "{name} out next week, coverage TBD",
    "freeze starts {freeze_date}, tight for {ticket2}",
)


def weekly(rng: random.Random, world: World, ws: str) -> str:
    fill = _fill(rng, world)
    fill["week_date"] = _md(rng, 11, 13, 11, 20)
    fill["freeze_date"] = _md(rng, 11, 23, 12, 18)  # after the week being reported
    labels = rng.choice(
        (
            ("Done:", "In progress:", "Risks:", "Next week:"),
            ("*Shipped*", "*In flight*", "*Risks*", "*Next week*"),
            ("done", "in progress", "risks", "next wk"),
        )
    )
    title = rng.choice(
        (
            "Weekly status - {team} - w/e {week_date}",
            "{team} weekly update ({week_date})",
            "weekly status, {team}",
        )
    )
    lines = [_fmt(rng, title, fill), labels[0]]
    lines += ["- " + x for x in _pick(rng, WEEKLY_DONE, rng.randint(2, 3), fill)]
    lines.append(labels[1])
    lines += ["- " + x for x in _pick(rng, WEEKLY_IN_PROGRESS, rng.randint(1, 2), fill)]
    lines.append(labels[2])
    lines.append("- " + _fmt(rng, rng.choice(WEEKLY_RISKS), fill))
    lines.append(labels[3])
    # Next week's work is on other tickets than this week's.
    prefixes = world.ticket_prefixes
    upcoming = {
        **fill,
        "ticket": f"{rng.choice(prefixes)}-{rng.randint(1000, 9999)}",
        "ticket2": f"{rng.choice(prefixes)}-{rng.randint(1000, 9999)}",
    }
    lines += ["- " + x for x in _pick(rng, TODAY, rng.randint(1, 2), upcoming)]
    return "\n".join(lines)


TEMPLATED_BUILDERS = {
    "standup": standup,
    "attestation": attestation,
    "incident": incident,
    "weekly": weekly,
}
KESTREL_TEMPLATED = ["standup"] * 30 + ["attestation"] * 18 + ["incident"] * 15 + ["weekly"] * 12
OTHER_TEMPLATED = ["standup", "standup", "incident", "incident", "weekly"]


def templated_channel(rng: random.Random, ws: str, subtype: str) -> str:
    if ws == "kestrel-bank":
        return {
            "standup": "#daily-standup",
            "attestation": "#trading-attestations",
            "incident": "#ops-incidents",
            "weekly": "#daily-standup",
        }[subtype]
    if subtype == "standup":
        return "#eng"
    if subtype == "incident":
        return "#incidents"
    return rng.choice(("#general", "#sales", "#marketing"))


# --- casual human -----------------------------------------------------------------------------

CASUAL_SOCIAL = (
    "who took the last of the oat milk from the 3rd floor fridge. this is a crime scene and I "
    "have questions",
    "lunch at {food_place}? {name} and I are heading over around 12:15 if anyone wants in",
    "PSA the printer by the kitchen is jammed again and making that grinding noise, I'm not "
    "touching it",
    "{name} congrats on the promo!! extremely well deserved, drinks on you obviously",
    "anyone going to the game thursday? I have a spare ticket, section 112, free to a good home",
    "wait is the office actually closed friday or is that just the 4th floor. the email was "
    "confusing",
    "can we please stop scheduling meetings at 4:30 on fridays. asking for literally everyone",
    "hot take: the new coffee machine is worse than the old one and I will die on this hill",
    "my cat just walked across my keyboard and sent half a message to {name}. sorry {name}, "
    "ignore that",
    "does anyone have a usb-c charger I can borrow for an hour, I'll give it back I promise",
    "the elevator is broken again so if I'm late to the {time} that's why. taking the stairs "
    "like an animal",
    "random q but does anyone know a good dentist near the office? mine retired and I'm desperate",
    "fire drill at 11 apparently. bring a jacket, it's freezing out there today",
    "whoever brought the banana bread, thank you, I've had three pieces and regret nothing",
    "is it just me or is the wifi on 3 terrible today? keeps dropping every 10 min",
    "parking garage is full again, had to park at the mall. third time this week ugh",
    "reminder that {name}'s farewell lunch is tomorrow at noon at {food_place}, rsvp in the thread",
    "who's running secret santa this year? last year's was chaos but like, fun chaos",
    "just saw a guy walk past the lobby with a parrot on his shoulder. just a normal {day}",
    "the new expense tool won't let me upload receipts from my phone, anyone figured that out?",
    "ok who changed the thermostat to 64. my hands are not functioning",
    "pto question: do half days count against the 15 or is that separate? the hr site is no help",
    "{name} you left your water bottle in the big conf room, it's on the shelf by the door now",
    "anyone want to split a pizza tonight? I'm stuck here till 8 at least",
    "lol the all hands slides had a typo in the title and nobody said anything for 40 minutes",
    "does the gym discount still exist? the link on the benefits page 404s",
    "honestly the best part of the offsite was the tacos, the workshops were fine I guess",
    "is the town hall being recorded? I've got a client call at the same time and can't move it",
)
CASUAL_ENG = (
    "anyone know why {system} is throwing 502s again? it was fine like 20 min ago",
    "fwiw I think we roll back {ticket} and retry monday, not worth the risk before the freeze",
    "{name} the build is red because of your test not mine, I checked lol",
    "can someone with admin on {system} bump my access? ticket is {ticket} and it's been sitting "
    "for 3 days",
    "ngl the new {system} dashboard is way better, the latency graph actually loads now",
    "who owns {system2} these days? the wiki says {name} but {name} left in march",
    "pushed a fix for the flaky test in {system}, if it goes red again it's not me this time",
    "is staging down or is it just me. getting timeouts on everything behind {system}",
    "PSA don't merge to main for the next hour, {name} is untangling a bad rebase",
    "the {system} logs are full of deprecation warnings since the upgrade, is anyone cleaning "
    "that up or do we just live with it",
    "{system} paged at 3am for disk space again. we really need to fix log rotation",
    "quick q: are we still pinning {system2} to the old client or can I bump it",
    "{ticket} is ready for review whenever someone has a sec, it's small I swear",
    "hot take but our runbooks are 80% out of date and nobody reads them anyway",
    "lmao the rollback script rolled back the rollback script",
    "anyone else's laptop refusing to connect to the vpn this morning? IT says it's 'known'",
    "does anybody remember why we set the {system} timeout to 90s? feels very high",
    "my local env is so broken I'm considering a career in woodworking",
)
CASUAL_BIZ = (
    "just got off with {client}, they want pricing for 40 seats not 25. updating the quote now",
    "the webinar reg page has a typo in the headline. can someone with cms access fix it before "
    "the email goes at 10",
    "{client} pushed the call to thu 2pm. {name} can you still make it?",
    "who has the latest version of the deck? I have three called final_v2 and none of them match",
    "did legal ever come back on the {client} redlines? it's been a week",
    "ngl I think the new tagline is a bit much but I'm one person",
    "closed {client}!! {deal}, 2 year term. {name} did most of the work honestly",
    "anyone know if the Q4 pricing sheet is in the shared drive or still in {name}'s inbox",
    "open rate on tuesday's email was {pct}%, way down. subject line was too long imo",
    "can we get the logo files in svg? the pngs look blurry on the booth banner",
    "{client} asked for a case study we don't have. anyone have a customer in their space?",
    "trade show booth is confirmed, row 14. we need 2 more people for the friday shift",
)
CASUAL_COMPLIANCE = (
    "does anyone know if crypto ETFs need pre-clearance? the policy doc is ambiguous",
    "the attestation form timed out on me twice, had to redo the whole thing",
    "q for compliance: if my spouse's account is managed by an advisor do I still list it?",
    "reminder to self and others: attestations due {date}, don't be like me last quarter",
    "is ComplianceHub down or is it just me? can't submit my pre-clear",
    "{name} the gift log thing, is it 250 per gift or per year from the same person?",
)
CASUAL_FOLLOWUPS = (
    "anyway",
    "lmk",
    "or am I crazy",
    "will check after lunch",
    "thx in advance",
    "asking for a friend (me)",
    "not urgent",
    "kind of urgent tbh",
    "ok back to work",
    "{name2} you probably know?",
    "lol",
    "ugh",
)
CASUAL_POOLS = {
    "#daily-standup": CASUAL_ENG,
    "#ops-incidents": CASUAL_ENG,
    "#incidents": CASUAL_ENG,
    "#eng": CASUAL_ENG,
    "#sales": CASUAL_BIZ,
    "#marketing": CASUAL_BIZ,
    "#trading-attestations": CASUAL_COMPLIANCE,
    "#general": CASUAL_SOCIAL,
    "#team-random": CASUAL_SOCIAL,
}


def casual(rng: random.Random, world: World, channel: str) -> str:
    fill = _fill(rng, world)
    own = CASUAL_POOLS[channel]
    pool = own if rng.random() < 0.7 else CASUAL_SOCIAL
    text = rng.choice(pool).format_map(fill)
    if rng.random() < 0.25:
        second = _fmt(rng, rng.choice(own + CASUAL_SOCIAL), fill)
        if second != text:
            text += "\nalso " + second[:1].lower() + second[1:]
    if word_count(text) < 10 or rng.random() < 0.35:
        joiner = " " if text[-1] in "?!." else rng.choice((". ", "\n", ", "))
        text += joiner + _fmt(rng, rng.choice(CASUAL_FOLLOWUPS), fill)
    if rng.random() < 0.4:
        text = _slip(text, rng)
    return text


CASUAL_CHANNEL_WEIGHTS = {
    "kestrel-bank": (
        ("#team-random", 50),
        ("#ops-incidents", 20),
        ("#daily-standup", 15),
        ("#trading-attestations", 15),
    ),
}

TRIVIAL = (
    "ok",
    "ok!",
    "lgtm",
    "LGTM",
    "ty!",
    "ty",
    "thx",
    "thanks!",
    ":+1:",
    "👍",
    "on it",
    "sounds good ship it",
    "ship it",
    "nice",
    "nice!",
    "+1",
    "done",
    "will do",
    "haha",
    "lol yes",
    "yep",
    "yup",
    "nope",
    "np",
    "kk",
    "ack",
    "same",
    "agreed",
    "looking now",
    "good call",
    "omw",
    "approved",
    "merged",
    "🙏",
    ":eyes:",
    "oh no",
    "fixed",
    ":white_check_mark:",
    "noted",
    "sgtm",
    "love it",
    "makes sense",
    "yes pls",
    "perfect, thanks",
)


# --- AI-generated (prompts only; simulate_traffic.py runs them) -------------------------------
# Each prompt starts with "I work at <company>." and asks for one Slack post in an assistant's
# default voice, with a varied tone and a target length.

TONES = (
    "",
    " Keep it warm and professional.",
    " Make it energetic.",
    " Use bullet points.",
    " Use a few emoji.",
    " Keep it concise.",
)


def _ai_standup(rng: random.Random, channel: str, fill: dict) -> str:
    notes = _pick(rng, YESTERDAY, 2, fill) + _pick(rng, TODAY, 2, fill)
    blocker = rng.choice(BLOCKERS).format_map(fill)
    return (
        f"Turn my notes into a standup update for our {channel} Slack channel, with Yesterday / "
        f"Today / Blockers sections. Notes: {'; '.join(notes)}; blocker: {blocker}."
    )


def _ai_incident(rng: random.Random, channel: str, fill: dict) -> str:
    details = (
        rng.choice(INCIDENT_SUMMARY).format_map(fill)
        + " "
        + rng.choice(INCIDENT_IMPACT).format_map(fill)
    )
    return (
        f"Write an incident summary to post in {channel}, with Summary, Impact, and Next steps "
        f"sections. Details: {details}"
    )


def _ai_recap(rng: random.Random, channel: str, fill: dict) -> str:
    meeting = rng.choice(
        {
            "#sales": ("the client call with {client}", "this morning's pipeline review"),
            "#marketing": ("the campaign kickoff", "the brand workshop with the agency"),
            "#eng": ("today's architecture review", "the {system} migration retro"),
        }.get(
            channel,
            (
                "today's quarterly planning session",
                "the {team} offsite",
                "this morning's all-hands",
            ),
        )
    ).format_map(fill)
    return (
        f"Write a Slack post for {channel} recapping {meeting}. "
        f"Mention {fill['name']} and {fill['name2']}."
    )


def _ai_quick_summary(rng: random.Random, channel: str, fill: dict) -> str:
    points = rng.sample(
        [
            "{system} latency regressed after the last deploy",
            "{name} thinks it's the connection pool",
            "{name2} wants to roll back {ticket}",
            "the freeze starts {date}",
            "{team} needs a decision by {day}",
            "{client} noticed slow pages",
            "nobody owns the {system2} alerts",
        ],
        4,
    )
    return (
        f"Someone in {channel} missed a long Slack thread. Write a reply that starts with "
        '"Here\'s a quick summary" covering: ' + "; ".join(p.format_map(fill) for p in points) + "."
    )


def _ai_announcement(rng: random.Random, channel: str, fill: dict) -> str:
    topic = rng.choice(
        {
            "#sales": ("closing the {client} deal", "the {team} team beating its target by {pct}%"),
            "#marketing": ("our new brand campaign", "the redesigned website going live"),
            "#eng": ("the launch of the new {system} dashboard", "retiring the old {system2}"),
        }.get(
            channel,
            (
                "the new hybrid work policy starting in January",
                "our new partnership with {client}",
                "the internal hackathon next month",
                "switching everyone to the new expense tool",
            ),
        )
    ).format_map(fill)
    return f"Write an upbeat Slack announcement for {channel} about {topic}."


def _ai_shoutout(rng: random.Random, channel: str, fill: dict) -> str:
    deed = rng.choice(
        (
            "staying late to get the {system} migration over the line",
            "handling the {client} escalation so calmly",
            "rewriting the onboarding docs",
            "covering on-call over the holiday weekend",
        )
    ).format_map(fill)
    return f"Write a Slack post for {channel} thanking {fill['name']} for {deed}."


def _ai_policy(rng: random.Random, channel: str, fill: dict) -> str:
    if channel == "#trading-attestations":
        topics = (
            "the Q4 personal trading attestation deadline on {date}",
            "pre-clearance rules for personal trades",
            "the gifts and entertainment reporting threshold",
            "the 30-day holding period for personal trades",
        )
    else:
        topics = (
            "phishing awareness after a recent fake invoice email",
            "keeping sensitive data out of Slack",
            "the new password rotation policy",
            "booking conference rooms properly",
        )
    return f"Write a friendly Slack reminder for {channel} about {rng.choice(topics)}.".format_map(
        fill
    )


def _ai_tips(rng: random.Random, channel: str, fill: dict) -> str:
    topic = rng.choice(
        {
            "#sales": ("running client discovery calls", "following up after a demo"),
            "#marketing": ("writing tighter campaign briefs", "planning a webinar"),
            "#eng": ("writing better pull request descriptions", "clean on-call handoffs"),
        }.get(channel, ("making status meetings shorter", "staying on top of email"))
    )
    return f"Write a Slack post for {channel} sharing a few practical tips on {topic}."


def _ai_answer(rng: random.Random, channel: str, fill: dict) -> str:
    question = rng.choice(
        (
            "what's the difference between our staging and UAT environments?",
            "how should we prioritize the backlog for next sprint?",
            "any tips for presenting to the exec team?",
            "how do I get access to {system}?",
            "should we write a design doc for {ticket} or just build it?",
        )
    ).format_map(fill)
    return f'A colleague asked in {channel}: "{question}" Write a reply.'


def _ai_event(rng: random.Random, channel: str, fill: dict) -> str:
    event = rng.choice(
        (
            "a lunch-and-learn on {system} next {day}",
            "the end-of-year party",
            "a volunteering day at the food bank",
            "a book club kickoff",
        )
    ).format_map(fill)
    return f"Write a Slack post for {channel} inviting everyone to {event}."


AI_KINDS = {
    "standup_ai": _ai_standup,
    "incident_ai": _ai_incident,
    "recap": _ai_recap,
    "quick_summary": _ai_quick_summary,
    "announcement": _ai_announcement,
    "shoutout": _ai_shoutout,
    "policy": _ai_policy,
    "tips": _ai_tips,
    "answer": _ai_answer,
    "event": _ai_event,
}
AI_KINDS_BY_CHANNEL = {
    "#daily-standup": ("standup_ai",),
    "#ops-incidents": ("incident_ai", "quick_summary"),
    "#incidents": ("incident_ai", "quick_summary"),
    "#trading-attestations": ("policy",),
    "#team-random": ("announcement", "shoutout", "event", "recap"),
    "#general": ("announcement", "shoutout", "event", "recap", "policy"),
    "#eng": ("quick_summary", "tips", "answer", "standup_ai", "recap"),
    "#sales": ("recap", "announcement", "tips"),
    "#marketing": ("announcement", "tips", "recap"),
}
KESTREL_AI_CHANNELS = (
    ["#daily-standup"] * 6
    + ["#ops-incidents"] * 4
    + ["#trading-attestations"] * 4
    + ["#team-random"] * 6
)

MIXED_PREFIXES = (
    "ok I had claude clean this up, lmk if it reads weird:",
    "asked chatgpt to summarize the thread for {name}, pasting here:",
    "here's the update for the {client} call tmrw, shout if I missed anything",
    "this is what I'm sending to {name} unless someone objects",
    "draft for the newsletter, be brutal",
    "copying this from the vendor's email, thoughts?",
    "{name} wanted the summary in writing so",
    "sorry long one. tl;dr we're fine, details below",
    "ran this thru the AI thing bc I'm fried, sanity check pls",
    "fyi from the {team} side:",
)


def _ai_message(rng: random.Random, ws: str, world: World, channel: str) -> PlannedMessage:
    fill = _fill(rng, world)
    kind = rng.choice(AI_KINDS_BY_CHANNEL[channel])
    target = rng.randint(50, 170)
    prompt = (
        f"I work at {world.company}. {AI_KINDS[kind](rng, channel, fill)}"
        f"{rng.choice(TONES)} About {target} words."
    )
    return PlannedMessage(
        workspace=ws,
        channel=channel,
        category="ai_generated",
        subtype=kind,
        gen_model=rng.choice(GEN_MODELS),
        gen_prompt=prompt,
        target_words=target,
    )


def _mixed_message(rng: random.Random, ws: str, world: World, channel: str) -> PlannedMessage:
    fill = _fill(rng, world)
    kind = rng.choice(AI_KINDS_BY_CHANNEL[channel])
    target = rng.randint(50, 140)
    prompt = (
        f"I work at {world.company}. {AI_KINDS[kind](rng, channel, fill)} Write only the body, "
        f"with no greeting and no sign-off. About {target} words."
    )
    return PlannedMessage(
        workspace=ws,
        channel=channel,
        category="mixed",
        subtype=kind,
        gen_model=rng.choice(GEN_MODELS),
        gen_prompt=prompt,
        human_prefix=rng.choice(MIXED_PREFIXES).format_map(fill),
        target_words=target,
    )


# --- the plan ---------------------------------------------------------------------------------


def _weighted(rng: random.Random, options: Sequence[tuple[str, int]]) -> str:
    names, weights = zip(*options, strict=True)
    return rng.choices(names, weights=weights)[0]


def _channels(ws: str) -> tuple[str, ...]:
    return KESTREL_CHANNELS if ws == "kestrel-bank" else OTHER_CHANNELS


def _human_message(
    rng: random.Random, ws: str, world: World, category: str, i: int, seen: set[str]
) -> PlannedMessage:
    for _ in range(50):
        if category == "templated_human":
            subtype = (KESTREL_TEMPLATED if ws == "kestrel-bank" else OTHER_TEMPLATED)[i]
            channel = templated_channel(rng, ws, subtype)
            text = TEMPLATED_BUILDERS[subtype](rng, world, ws)
            if rng.random() < 0.3:
                text = _slip(text, rng)
        elif category == "casual_human":
            subtype = "chat"
            weights = CASUAL_CHANNEL_WEIGHTS.get(ws)
            channel = _weighted(rng, weights) if weights else rng.choice(OTHER_CHANNELS)
            text = casual(rng, world, channel)
            if not 10 <= word_count(text) <= 80:
                continue
        else:
            subtype = "reply"
            channel = rng.choice(_channels(ws))
            text = rng.choice(TRIVIAL)
            return PlannedMessage(ws, channel, category, subtype, text=text)  # repeats are fine
        if text not in seen:
            seen.add(text)
            return PlannedMessage(ws, channel, category, subtype, text=text)
    raise RuntimeError(f"couldn't make a unique {category} message for {ws}")


def build_plan(seed: int = SEED) -> list[PlannedMessage]:
    """The full timeline of messages for `seed`. Deterministic."""
    rng = random.Random(seed)
    seen: set[str] = set()
    messages: list[PlannedMessage] = []
    for ws, mix in MIX.items():
        world = WORLDS[ws]
        for category, count in mix.items():
            for i in range(count):
                if category == "ai_generated":
                    channel = (
                        KESTREL_AI_CHANNELS[i]
                        if ws == "kestrel-bank"
                        else rng.choice(OTHER_CHANNELS)
                    )
                    messages.append(_ai_message(rng, ws, world, channel))
                elif category == "mixed":
                    messages.append(_mixed_message(rng, ws, world, rng.choice(_channels(ws))))
                else:
                    messages.append(_human_message(rng, ws, world, category, i, seen))

    rng.shuffle(messages)
    cutoff = round(len(messages) * V13_SHARE)
    for pos, m in enumerate(messages):
        m.position = pos
        m.message_id = f"s{seed}-{pos:03d}"
        m.prompt_version = "1.3" if pos < cutoff else "1.4"
        m.surface = _weighted(rng, SURFACES)
    return messages


def stratified_sample(
    plan: Sequence[PlannedMessage], n: int, seed: int = SEED
) -> list[PlannedMessage]:
    """About n messages with the plan's category mix, in timeline order."""
    if n >= len(plan):
        return list(plan)
    rng = random.Random(f"{seed}:sample")
    by_cat: dict[str, list[PlannedMessage]] = {}
    for m in plan:
        by_cat.setdefault(m.category, []).append(m)
    picked: list[PlannedMessage] = []
    for msgs in by_cat.values():
        k = max(1, round(n * len(msgs) / len(plan)))
        picked += rng.sample(msgs, min(k, len(msgs)))
    rng.shuffle(picked)
    picked = picked[:n]
    return sorted(picked, key=lambda m: m.position)
