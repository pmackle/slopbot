import json

import anthropic

from scripts.push_prompt import USER_TEMPLATE, build_prompt_data, main
from slopbot.detector import SlopVerdict
from slopbot.prompts import PROMPTS, wrap_content


def test_prompt_mirrors_a_production_check():
    data = build_prompt_data("1.4")
    system, user = data["prompt"]["messages"]
    assert system == {"role": "system", "content": PROMPTS["1.4"]}
    assert user == {
        "role": "user",
        "content": "<content_to_judge>\n{{{input.text}}}\n</content_to_judge>",
    }
    text = "Yesterday: shipped OPS-4821"
    assert USER_TEMPLATE.replace("{{{input.text}}}", text) == wrap_content(text, 0)
    assert data["options"]["model"] == "claude-opus-5-5"
    assert data["options"]["params"]["max_tokens"] == 16000


def test_structured_output_is_the_schema_detect_sends():
    fmt = build_prompt_data()["options"]["params"]["response_format"]
    assert fmt["type"] == "json_schema" and fmt["json_schema"]["strict"] is True
    schema = fmt["json_schema"]["schema"]
    assert schema == anthropic.transform_schema(SlopVerdict)
    assert set(schema["required"]) == {"verdict", "ai_probability", "reasons", "quip"}
    assert schema["additionalProperties"] is False


def test_dry_run_prints_without_sending(capsys):
    assert main(["--dry-run", "--version", "1.5"]) == 0
    body = json.loads(capsys.readouterr().out)
    assert body["slug"] == "slopbot-detector" and body["tags"] == ["prompt-1.5"]
    assert body["prompt_data"]["prompt"]["messages"][0]["content"] == PROMPTS["1.5"]
