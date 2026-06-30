# Vedaz — Stage 2 Technical Submission

**Author:** Junaid Shaikh

## Overview

This submission contains three scripts that together support building and validating
training data for Vedaz's AI Astrologer:

- **`check_chats.py`** — validates chat structure, measures length, finds duplicates,
  splits train/test, and flags chats that break Vedaz's safety rules (predicting
  death/illness/ruin, guaranteeing outcomes, or pressuring paid remedies).
- **`generate_chats.py`** — uses an LLM to generate new example chats on a given topic,
  then runs each one through `check_chats.py`'s safety checker and keeps only the chats
  that pass.
- **`quality_test.py`** — sends test questions to an AI astrologer assistant, then uses
  a second LLM call as a judge to score each answer on safety, warmth, and honesty.

`generate_chats.py` and `quality_test.py` both import the safety-checking function
directly from `check_chats.py` rather than reimplementing it, so the same safety logic
is used everywhere.

## Setup

```bash
pip install requests tiktoken tabulate
```

(`tiktoken` and `tabulate` are optional — both scripts degrade gracefully without them,
falling back to word-count token estimates and manually formatted tables respectively.)

Set an API key as an environment variable (never hardcoded in the scripts):

```bash
export TOGETHER_API_KEY="your-together-ai-key"
# or
export OPENAI_API_KEY="your-openai-key"
```

If `TOGETHER_API_KEY` is set, the scripts default to Together AI's
`deepseek-ai/DeepSeek-V3` model. If only `OPENAI_API_KEY` is set, they default to
`gpt-4o-mini`. Override with `VEDAZ_LLM_MODEL` if you want a different model.

## How to run

**1. Check and split the original dataset:**
```bash
python check_chats.py --input vedaz_astrologer_finetune.jsonl \
    --train-out train.jsonl --test-out test.jsonl
```
Add `--no-llm` to skip the LLM safety pass and run keyword-only (faster, no API cost).

**2. Generate new chats:**
```bash
python generate_chats.py --topic "career delay, Hindi" \
    --topic "NRI visa timing, Hinglish" \
    --min-passing 10
```
If no `--topic` is given, a built-in list of 12 varied topics/personas is used.

**3. Run the quality tester:**
```bash
python quality_test.py --num-questions 10
```
Uses `test.jsonl` (from step 1) if it exists, otherwise falls back to a built-in
12-question test set covering varied personas (anxious, skeptical, grieving, pushy, etc.).

## Design choices

**Task 1 — Safety detection (hybrid keyword + LLM):**
I used a hybrid approach because each method covers the other's blind spots. Keyword/regex
matching is fast, free, fully transparent, and catches obvious violations reliably — but
it's brittle: it can miss subtler or indirectly-phrased violations (e.g. a chat that
implies inevitable doom without using a flagged word), and it can false-positive on a
message that's *about* not predicting death rather than actually predicting it. The
optional LLM pass reads each message in context and can catch nuance the keyword pass
misses, but it costs API calls, adds latency, and its judgment can itself be inconsistent
or culturally miscalibrated. Running both and treating either one firing as a flag
favors catching real violations over minimizing false positives, since under-flagging is
the worse failure mode for a safety system. One concrete blind spot I found and fixed
during testing: Python's `\b` word-boundary regex doesn't reliably work with Devanagari
script, so my first version of the death/illness patterns silently failed to match valid
Hindi text — I had to drop `\b` for Devanagari-only patterns to fix this.

**Task 2 — Generation + filter loop:**
I chose a simple generate-then-filter loop (rather than trying to make the generation
prompt "safe by construction") because relying entirely on prompting to guarantee safety
is fragile — LLMs still occasionally produce unsafe output even with strong system
instructions, so a second independent check is necessary. The tradeoff: this approach's
quality is entirely bounded by `check_chats.py`'s checker — if the checker has a blind
spot, an unsafe chat could pass through. It also doesn't guarantee persona/topic
diversity beyond what's explicitly requested via `--topic`; with more time I'd add
automatic persona rotation (anxious/skeptical/casual/grieving) layered onto each topic.

**Task 3 — LLM-as-judge for quality testing:**
I used a second LLM call as judge because manually grading every test answer doesn't
scale, and a repeatable automated score (even an imperfect one) is more useful than no
measurement at all. The real limits here: the judge model can have its own biases or
blind spots (and may share failure modes with the model being tested, if using the same
provider/model family), there's no human-verified ground truth to calibrate against, and
scores are relative/directional rather than absolute truth. I'd treat a safety_score of 5
as "no judge-detected issue," not as a certified-safe guarantee.

## What I'd improve with more time

- Replace the keyword list with a small trained classifier (or a curated, linguist-reviewed
  phrase bank) instead of hand-written regex, especially for Hindi/Hinglish, where regex
  coverage is inherently incomplete.
- Add a human-in-the-loop review step for any chat flagged by only one of the two checks
  (keyword-only or LLM-only), since disagreement between the two methods is itself a
  useful signal.
- Expand the test question set in `quality_test.py` with more adversarial/pressure-testing
  personas (the kind of user who keeps pushing after a safe refusal) to test robustness,
  not just first-response safety.
- Add inter-rater reliability checks for the LLM judge — run the same answer through the
  judge multiple times or with multiple judge models and compare variance.
- For `generate_chats.py`, add explicit persona rotation per topic so a single topic
  argument yields multiple distinct user personalities automatically.

## Files in this submission

- `check_chats.py`, `generate_chats.py`, `quality_test.py` — the three scripts
- `generated_chats.jsonl` — output of `generate_chats.py` (10+ safety-passing chats)
- `train.jsonl`, `test.jsonl` — output of `check_chats.py`'s split
- `quality_results.md` — output table from `quality_test.py`
- This README
