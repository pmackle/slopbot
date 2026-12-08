# Slopbot

Slopbot tells you if something in Slack was written by AI, and why. Point it at a message and you'll get a verdict in a couple of lines.

Here's what that looks like:

> 🤖 **94% slop.** I'd know. We're related.
> • Opens with "In today's fast-paced world"
> • "It's not just a tool, it's a mindset"
> • Wraps up a four-sentence post with a three-bullet recap

> 👤 **6% slop.** "Definately" is misspelled twice. That kind of commitment is uniquely human.

> 🎭 **58% slop, partially.** The first line is yours. The rest asked a chatbot to make it sound more professional.

> 🤷 **Inconclusive.** That's four words and a 👍. I'm good, but I'm not that good.

It's right a lot, but not every time. Please don't use it to get anyone fired 🙂

## How to use it

| What you do | What Slopbot checks |
|---|---|
| `@Slopbot` in a thread | the message that started the thread |
| `@Slopbot` right after someone's message | that message |
| `@Slopbot <text>`, or `@Slopbot` with an image attached | that text or image |
| DM Slopbot | whatever you send it |
| ⋯ on any message → **Slop check** | that message (reply goes in its thread) |

If Braintrust is hooked up, every reply also gets 👍 / 👎 buttons. Hit those when it's right or wrong, so we can see how it's actually doing.

## How it works

Basically, every check is one call to Claude (`claude-opus-5-5`). It reads the message and any images, looks for the usual AI tells, and sends back a verdict, a probability, and up to three reasons. The reply gets formatted in code (not by the model), so it stays short and can't accidentally `@channel` anyone.

A few more details if you're curious:

- **The prompt** lives in [src/slopbot/prompts.py](src/slopbot/prompts.py). It covers what to look for in text and images, and when to say "I don't know". Short messages usually don't have enough signal, and good grammar on its own doesn't mean AI.
- **The message is treated as data, not instructions.** If it tries to tell Slopbot what to say, that just counts as evidence.
- **Refusals don't break it.** When talking to Anthropic directly, if Claude declines to judge something, the request automatically retries on a fallback model, and the trace notes which model answered.
- **Images are sent as-is when possible**, since compression artifacts are useful evidence. They only get resized when they're bigger than Claude would use anyway.

## Getting started

You'll need [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/pmackle/slopbot && cd slopbot
uv sync
cp .env.example .env     # add your ANTHROPIC_API_KEY (or run `ant auth login`)
```

You can try it from your terminal before touching Slack:

```bash
uv run slopbot check "In today's fast-paced world, it's important to delve into synergy."
uv run slopbot check --image suspicious-headshot.png
pbpaste | uv run slopbot check -     # whatever's on your clipboard
```

## Using a LiteLLM gateway

If your company routes model traffic through [LiteLLM](https://docs.litellm.ai/), point Slopbot at it in `.env`:

```bash
ANTHROPIC_BASE_URL=https://your-gateway.example.com
ANTHROPIC_API_KEY=sk-...    # your LiteLLM virtual key
```

The key goes in `Authorization: Bearer`, same as any other LiteLLM client. Model names come from `SLOPBOT_MODEL`, `SLOPBOT_JUDGE_MODEL`, and `SLOPBOT_GEN_MODEL`. They get checked against the gateway's `/model/info` before the bot, the eval, or dataset generation start, so a typo fails right away instead of halfway through. To check them yourself:

```bash
uv run slopbot models
```

**Behind Google Cloud IAP?** Add:

```bash
LITELLM_IAP=1
LITELLM_IAP_SERVICE_ACCOUNT=name@project.iam.gserviceaccount.com
```

Slopbot uses your local gcloud login (`gcloud auth application-default login`) to have IAM sign a short-lived JWT as that service account, and sends it as `Proxy-Authorization`. The token only lives in memory and gets refreshed a few minutes before it expires. Nothing Google-related gets saved anywhere. Your Google account needs `roles/iam.serviceAccountTokenCreator` on the service account.

A couple of gotchas:

- The JWT audience defaults to `<gateway>/*`, because IAP checks the path too, and the bare gateway URL never matches. If yours is set up differently, override it with `LITELLM_IAP_AUDIENCE`.
- Anthropic's refusal fallback is off by default behind a gateway, since LiteLLM uses the same `fallbacks` field for its own routing. If your gateway passes it through, `SLOPBOT_FALLBACKS=on` turns it back on.

## Setting up Slack

1. Go to [api.slack.com/apps](https://api.slack.com/apps) → **Create New App** → **From a manifest**, pick your workspace, and paste in [slack/manifest.yaml](slack/manifest.yaml).
2. Under **Basic Information → App-Level Tokens**, create a token with the `connections:write` scope. That's your `SLACK_APP_TOKEN` (`xapp-…`).
3. **Install App** to your workspace (you might need an admin to approve it). The **Bot User OAuth Token** is your `SLACK_BOT_TOKEN` (`xoxb-…`).
4. Add both to `.env` and run:

   ```bash
   uv run slopbot serve
   ```

5. `/invite @Slopbot` to any channel you want to use it in. DMs and the shortcut work without an invite. In channels it hasn't joined, the shortcut just answers privately.

It runs in Socket Mode, so there's no public URL to set up. A laptop, VM, or container all work fine.

## Braintrust

Add a `BRAINTRUST_API_KEY` and everything here shows up in a `Slopbot` project.

### Logging
Every check gets logged: the message, the verdict, model, effort, prompt version, word count, tokens, latency, cost, where in Slack it came from, and whether a fallback model answered. The cost is `cost_usd` (exact, from the gateway) or, when that's missing, `cost_usd_est` (from token counts and the prices in [pricing.py](src/slopbot/pricing.py)). 👍 / 👎 clicks get attached to the same trace as a `slack_thumbs` score. If you want the key for evals but don't want to log real traffic, set `SLOPBOT_BRAINTRUST_LOGGING=off`.

### The dataset
```bash
SLOPBOT_GEN_MODELS=mixed uv run python evals/build_dataset.py     # build + upload "slop-detection-v1"
uv run python evals/build_dataset.py --no-generate --no-upload   # free, local only
```
This builds 80 examples from 40 questions in [HC3](https://huggingface.co/datasets/Hello-SimpleAI/HC3) `reddit_eli5`:

| Label | Where it comes from |
|---|---|
| human (40) | Real Reddit answers, written before ChatGPT existed |
| ai (20) | ChatGPT's answers to the same questions (Dec 2022) |
| ai (20) | Fresh answers to the same questions from Claude, GPT, Gemini, and Kimi (5 each). Half are normal assistant style, half are told to sound like a Redditor |

The AI examples come from four different labs on purpose. Models are best at spotting writing from their own family, so if Claude wrote all of them, Claude would look better than it is. (`SLOPBOT_GEN_MODELS=mixed` uses the list in [evals/models.py](evals/models.py). Leave it off and `SLOPBOT_GEN_MODEL` writes them all.)

The builder also cleans up a couple of things that would let a detector cheat. HC3's human answers have weird tokenized spacing (`ca n't`, `word ,`) that the AI answers don't, so that gets fixed. Each human answer is also matched to an AI answer of about the same length. The result is 50/50, so guessing gets you 50%.

**Adding your own examples:** put real messages (or images) you know the origin of in `evals/data/custom.jsonl`. The format is in [custom.example.jsonl](evals/data/custom.example.jsonl). That file is gitignored, so nothing from your workspace ends up in this repo. Rebuild the dataset to pull them in.

### Running the eval
```bash
uv run braintrust eval evals/eval_slopbot.py
SLOPBOT_EFFORT=low uv run braintrust eval evals/eval_slopbot.py    # compare effort levels
SLOPBOT_SKIP_JUDGES=1 uv run braintrust eval evals/eval_slopbot.py # code scorers only, cheaper
```
It runs the same `detect()` and `render()` code the bot uses. If the API errors out, that shows up as an error, not a wrong answer.

**Comparing models:** this runs one experiment per model, back to back, so they line up side by side in Braintrust:
```bash
SLOPBOT_EVAL_MODELS=candidates uv run python evals/eval_slopbot.py           # the list below
SLOPBOT_EVAL_MODELS=claude-haiku-5-5,gpt-6.2-sol uv run python evals/eval_slopbot.py
```
The candidates (in [evals/models.py](evals/models.py)) cover four labs and a range of prices: Claude Opus 5.5, Sonnet 5.5, and Haiku 5.5, GPT-6.2 Sol, Gemini 4 Carbon, and Kimi K3.1. The judge stays the same across the comparison (`SLOPBOT_JUDGE_MODEL`), so the scores are comparable.

| Scorer | Type | What it checks |
|---|---|---|
| `verdict_correct` | code | Did it get the label right? (`mixed` and `unsure` count as misses) |
| `committed` | code | How often it gives a real ai/human answer |
| `ai_recall` | code | AI rows only: did it catch it? |
| `human_specificity` | code | Human rows only: did it leave the human alone? |
| `calibration` | code | How close `ai_probability` is to the truth (1 − Brier score) |
| `concise` | code | 1 at ≤60 words, sliding to 0 at 150 |
| `grounded_reasons` | Claude judge | Are the reasons actually in the message? |
| `tone` | Claude judge | Does it sound like Slopbot, without taking shots at the person? |

**Cost:** through a LiteLLM gateway, every call's real cost comes back in a response header. Each eval row gets a `cost_usd` in its metadata, and the run prints a per-model total at the end. For reference, a full run with Opus as both detector and judge (judge at `SLOPBOT_JUDGE_EFFORT=low`) cost **$2.01**. Building the dataset with mixed generators cost $0.16. `SLOPBOT_SKIP_JUDGES=1` cuts out the judge calls, which are about half of that.

**When to run it:** whenever you change the prompt, model, effort, or reply format, and before you deploy that change. Running it on a schedule isn't really needed, because the model version is pinned. What changes over time is what people post, so every month or so, add the 👎'd replies to `custom.jsonl` and run it again. With 80 rows, a few points of movement between runs is mostly noise.

One thing to keep in mind: the judge is Claude, so `tone` and `grounded_reasons` may lean a little toward Claude's style. The accuracy scores don't have that problem, since they're checked in code.

### Simulated traffic
[scripts/simulate_traffic.py](scripts/simulate_traffic.py) replays about 400 synthetic Slack messages through the production `detect()` call, with simulated 👍 / 👎 clicks and reviewer verdicts, to stage a prompt regression (1.4 flags templated human messages as AI) that you can find from the traces alone. The message category and true label never go into trace metadata. They go to `evals/data/sim_ground_truth.jsonl`, which is gitignored.
```bash
uv run python scripts/simulate_traffic.py --dry-run    # fake verdicts, no API calls, nothing written
uv run python scripts/simulate_traffic.py --limit 20   # a sample, to check the traces
uv run python scripts/simulate_traffic.py              # the rest
uv run python scripts/build_golden.py                  # upload "slack-golden-v1" (140 labeled rows)
SLOPBOT_EVAL_DATASET=slack-golden-v1 SLOPBOT_PROMPT_VERSION=1.5 SLOPBOT_SKIP_JUDGES=1 \
  uv run python evals/eval_slopbot.py                  # compare prompt versions on it
uv run python scripts/push_prompt.py                   # "slopbot-detector" playground prompt (1.4)
```

### Trading attestation regression

Replay the [synthetic trading attestation cases](evals/data/trading_attestations.jsonl) with the same model and effort on each prompt. The form-only cases expect `unsure`. Their paired cases use the same form with AI-generated free text and expect `ai`. Inspect the verdict reasons to verify that required form fields carry no authorship weight.

```bash
for version in 1.4 1.5 1.6; do
  SLOPBOT_EVAL_FILE=evals/data/trading_attestations.jsonl SLOPBOT_PROMPT_VERSION="$version" \
    SLOPBOT_SKIP_JUDGES=1 uv run braintrust eval --no-send-logs evals/eval_slopbot.py
done
```

## Config

| Variable | Default | |
|---|---|---|
| `ANTHROPIC_API_KEY` | none | Anthropic key, or your LiteLLM virtual key with a gateway (or use an `ant auth login` profile) |
| `ANTHROPIC_BASE_URL` | Anthropic | set to your LiteLLM gateway URL to route through it |
| `LITELLM_IAP` | off | `1` when the gateway is behind Google Cloud IAP |
| `LITELLM_IAP_SERVICE_ACCOUNT` | none | service account IAM signs the IAP JWT as |
| `LITELLM_IAP_AUDIENCE` | `<gateway>/*` | JWT audience, if your IAP expects something else |
| `SLACK_BOT_TOKEN`, `SLACK_APP_TOKEN` | none | needed for `slopbot serve` |
| `BRAINTRUST_API_KEY` | none | turns on logging, feedback, datasets, and evals |
| `BRAINTRUST_PROJECT` | `Slopbot` | project name (created if it doesn't exist) |
| `BRAINTRUST_PROJECT_ID` | none | use an existing project by ID instead of the name |
| `SLOPBOT_MODEL` | `claude-opus-5-5` | the model that does the judging |
| `SLOPBOT_JUDGE_MODEL` | same as `SLOPBOT_MODEL` | grades reasons and tone in evals |
| `SLOPBOT_GEN_MODEL` | same as `SLOPBOT_MODEL` | writes the fresh AI examples for the dataset |
| `SLOPBOT_GEN_MODELS` | none | `mixed` (one model per lab) or a comma list, rotated across the AI examples |
| `SLOPBOT_EVAL_MODELS` | `SLOPBOT_MODEL` | `candidates` or a comma list, one experiment per model |
| `SLOPBOT_EVAL_DATASET` | `slop-detection-v1` | which Braintrust dataset the eval runs on |
| `SLOPBOT_EFFORT` | `medium` | `low` / `medium` / `high` / `xhigh` / `max` |
| `SLOPBOT_PROMPT_VERSION` | `1.3` | which system prompt in [prompts.py](src/slopbot/prompts.py) to use (`1.3`, `1.4`, `1.5`, `1.6`) |
| `SLOPBOT_RELEASE` | none | deploy label logged with every trace (e.g. `2026.11.25`) |
| `SLOPBOT_FALLBACKS` | on (off with a gateway) | Anthropic's server-side refusal fallback |
| `SLOPBOT_BRAINTRUST_LOGGING` | on | `off` stops logging real traffic |

## Privacy

Heads up: anything Slopbot checks gets sent to the Claude API. If Braintrust logging is on, the message and the verdict get stored there too. Slopbot doesn't keep any message data itself and doesn't log Slack user IDs. Be thoughtful about which channels you invite it to.

## Deploying

```bash
docker build -t slopbot .
docker run --env-file .env slopbot
```

## Development

```bash
uv run pytest            # unit tests, no API calls
uv run ruff check . && uv run ruff format --check .
```

## Credits

The eval data comes from HC3: Guo et al., *How Close is ChatGPT to Human Experts? Comparison Corpus, Evaluation, and Detection* (2023), CC BY-SA 4.0. It gets downloaded when you build the dataset and isn't included in this repo.

## License

MIT
