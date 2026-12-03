"""Create or update the "slopbot-detector" prompt in Slopbot's Braintrust project.

The prompt reproduces one production check so it can be edited with Loop and iterated on in
the playground against slack-golden-v1:
  system   the chosen version's system prompt (default 1.4, the one with the regression)
  user     the same content wrapper detect() sends, with {{{input.text}}} for the row's text
           (triple braces: double braces HTML-escape the text, so the model would see &amp; for &)
  model    claude-opus-5-5, max_tokens 16000; effort is left at the model default (medium),
           which is what production uses
  output   structured output: the exact JSON schema detect() sends for SlopVerdict

Usage:
  uv run python scripts/push_prompt.py                  # slopbot-detector from prompt 1.4
  uv run python scripts/push_prompt.py --version 1.5    # same slug, another version's text
  uv run python scripts/push_prompt.py --dry-run        # print the prompt, send nothing

Running the prompt in the playground needs a provider for claude-opus-5-5 in Braintrust's
organization settings (an Anthropic key, or the LiteLLM gateway as a custom provider).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import anthropic  # noqa: E402
from dotenv import load_dotenv  # noqa: E402

from slopbot.config import DEFAULT_MODEL  # noqa: E402
from slopbot.detector import SlopVerdict  # noqa: E402
from slopbot.prompts import PROMPTS, system_prompt, wrap_content  # noqa: E402

PROMPT_SLUG = "slopbot-detector"
DEFAULT_VERSION = "1.4"
MAX_TOKENS = 16000  # same as production (Settings.max_tokens)
# detect() wraps the text like this; Braintrust fills in the dataset row's text, unescaped.
USER_TEMPLATE = wrap_content("{{{input.text}}}", 0)


def build_prompt_data(version: str = DEFAULT_VERSION, model: str = DEFAULT_MODEL) -> dict[str, Any]:
    return {
        "prompt": {
            "type": "chat",
            "messages": [
                {"role": "system", "content": system_prompt(version)},
                {"role": "user", "content": USER_TEMPLATE},
            ],
        },
        "options": {
            "model": model,
            "params": {
                "max_tokens": MAX_TOKENS,
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "SlopVerdict",
                        "description": SlopVerdict.__doc__,
                        "schema": anthropic.transform_schema(SlopVerdict),
                        "strict": True,
                    },
                },
            },
        },
    }


def describe(version: str) -> str:
    digest = hashlib.sha256(system_prompt(version).encode("utf-8")).hexdigest()
    return (
        f"Slopbot system prompt {version} (sha256 {digest[:12]}), with the production content "
        "wrapper and SlopVerdict structured output. Made by scripts/push_prompt.py."
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--version", default=DEFAULT_VERSION, choices=sorted(PROMPTS))
    parser.add_argument("--slug", default=PROMPT_SLUG)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--dry-run", action="store_true", help="print the prompt, send nothing")
    args = parser.parse_args(argv)

    body = {
        "name": args.slug,
        "slug": args.slug,
        "description": describe(args.version),
        "prompt_data": build_prompt_data(args.version, args.model),
        "tags": [f"prompt-{args.version}"],
    }
    if args.dry_run:
        print(json.dumps(body, indent=2, ensure_ascii=False))
        return 0

    load_dotenv(ROOT / ".env")
    from slopbot.config import get_settings

    settings = get_settings()
    key = os.getenv("BRAINTRUST_API_KEY")
    if not key:
        print("BRAINTRUST_API_KEY isn't set.", file=sys.stderr)
        return 2
    import httpx

    api = os.getenv("BRAINTRUST_API_URL", "https://api.braintrust.dev").rstrip("/")
    with httpx.Client(headers={"Authorization": f"Bearer {key}"}, timeout=60) as client:
        project_id = settings.braintrust_project_id
        if not project_id:  # returns the existing project when the name is taken
            r = client.post(f"{api}/v1/project", json={"name": settings.braintrust_project})
            r.raise_for_status()
            project_id = r.json()["id"]
        r = client.put(f"{api}/v1/prompt", json={"project_id": project_id, **body})
        if r.status_code >= 400:
            print(f"Braintrust refused the prompt: HTTP {r.status_code} {r.text}", file=sys.stderr)
            return 1
        prompt = r.json()
    print(
        f"Saved prompt {prompt['slug']!r} (id {prompt['id']}) in project {project_id}: "
        f"system prompt {args.version}, model {args.model}, SlopVerdict structured output."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
