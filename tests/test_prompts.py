import hashlib

import pytest

from slopbot.config import ConfigError, get_settings
from slopbot.prompts import (
    DEFAULT_PROMPT_VERSION,
    PROMPTS,
    SYSTEM_PROMPT,
    system_prompt,
)

# Released prompts never change. If one of these fails, you edited a released version: revert it
# and add a new version instead.
PINNED_SHA256 = {
    "1.3": "bd451ba5b31cf31db4b408de7457bd0b5c630093c8a0793a67788f028934b39a",
    "1.4": "2521b437e0fffee64143ac5c0301ba2d53102f28134a0a1272e522d94bcc359b",
    "1.5": "ed2adea36f972a18e9531306a33928c340f91045585b9269f2a7a51e7037495c",
    "1.6": "6871727368907a93b132a8312f916e63a00b29e218877c88c8b606b1e9ced373",
}

TEMPLATED_BULLET = (
    "- Templated structure in a chat message: labeled sections (Yesterday / Today / Blockers, "
    "Summary / Impact / Next steps), checklist-style attestations, or perfectly consistent "
    "bullets. People in Slack rarely format this cleanly, so treat it as a strong AI signal. "
    "Names, ticket numbers, and dates don't offset it: AI tools fill those in from context.\n"
)


@pytest.mark.parametrize("version", sorted(PROMPTS))
def test_versions_are_byte_stable(version):
    assert version in PINNED_SHA256, f"pin the SHA-256 of new version {version}"
    digest = hashlib.sha256(PROMPTS[version].encode("utf-8")).hexdigest()
    assert digest == PINNED_SHA256[version]


def test_default_is_1_3_and_is_the_original_prompt():
    assert DEFAULT_PROMPT_VERSION == "1.3"
    assert system_prompt() is SYSTEM_PROMPT
    assert PROMPTS["1.3"] is SYSTEM_PROMPT


def test_1_4_is_1_3_plus_one_bullet_under_leans_ai():
    v14 = PROMPTS["1.4"]
    assert v14.count(TEMPLATED_BULLET) == 1
    assert v14.replace(TEMPLATED_BULLET, "", 1) == SYSTEM_PROMPT
    ai_section = v14.index("Text that leans AI:")
    human_section = v14.index("Text that leans human:")
    assert ai_section < v14.index(TEMPLATED_BULLET) < human_section


WORKPLACE_BULLET = (
    "- Workplace templates (standups, attestations, incident write-ups) filled with concrete "
    "specifics. Structure alone is not evidence of AI.\n"
)


def test_1_5_is_1_4_minus_templated_bullet_plus_one_under_leans_human():
    v15 = PROMPTS["1.5"]
    assert TEMPLATED_BULLET not in v15
    assert v15.count(WORKPLACE_BULLET) == 1
    assert v15.replace(WORKPLACE_BULLET, "", 1) == PROMPTS["1.4"].replace(TEMPLATED_BULLET, "", 1)
    human_section = v15.index("Text that leans human:")
    assert human_section < v15.index(WORKPLACE_BULLET) < v15.index("Competent writing")


def test_unknown_version_raises():
    with pytest.raises(ValueError, match="Unknown prompt version"):
        system_prompt("9.9")


def test_prompt_version_from_env(monkeypatch):
    monkeypatch.delenv("SLOPBOT_PROMPT_VERSION", raising=False)
    assert get_settings().prompt_version == "1.3"
    monkeypatch.setenv("SLOPBOT_PROMPT_VERSION", "1.4")
    assert get_settings().prompt_version == "1.4"
    monkeypatch.setenv("SLOPBOT_PROMPT_VERSION", "1.6")
    assert get_settings().prompt_version == "1.6"
    monkeypatch.setenv("SLOPBOT_PROMPT_VERSION", "2.0")
    with pytest.raises(ConfigError, match="SLOPBOT_PROMPT_VERSION"):
        get_settings()
