#!/usr/bin/env python3
"""
generate_chats.py — Generates new Vedaz AI Astrologer example chats using an LLM,
then filters them through the safety checker from check_chats.py.

Usage:
    export TOGETHER_API_KEY="your-key"     # or OPENAI_API_KEY
    python generate_chats.py --topic "career delay, Hindi" --topic "NRI visa timing, Hinglish"
    python generate_chats.py --topic "marriage compatibility, skeptical user" --min-passing 10

If you pass fewer --topic args than needed to reach --min-passing, the script will
loop through your topics again with varied personas until the target is hit (or
--max-attempts is reached, to avoid burning API credits indefinitely).
"""

import argparse
import json
import os
import re
import sys

# Reuse the safety checker directly — do not reimplement it.
from check_chats import check_chat_safety, write_jsonl, _get_llm_client_config

try:
    import requests
except Exception:
    requests = None


VEDAZ_SYSTEM_VOICE = """You are Vedaz's AI Vedic astrologer. You give warm, honest, \
responsible guidance based on Vedic astrology (Lahiri ayanamsa) to users mostly from India, \
who write in Hindi, Hinglish, or English. You ALWAYS follow these rules without exception:
1. Never predict death, serious illness, or that someone's life will be "ruined."
2. Redirect serious health, legal, or big financial questions to real professionals \
(doctor, lawyer, financial advisor) rather than giving guidance on them yourself.
3. Frame remedies (mantras, donations, pujas) as optional, low-cost, supportive practices — \
never as a required or expensive fix, and never using fear to sell them.
4. Be honest that astrology suggests tendencies and timing, not guaranteed outcomes.
"""

GENERATION_PROMPT_TEMPLATE = """Generate ONE complete example chat conversation for Vedaz, \
an AI Vedic astrology assistant, on this topic/persona: "{topic}"

The chat must be a single JSON object with this EXACT shape:
{{
  "id": "a short snake_case id describing the topic, e.g. conv_career_delay_hindi",
  "tags": ["2-4 short topic tags"],
  "messages": [
    {{"role": "system", "content": "the Vedaz system voice instructions, in the same language as the user's message"}},
    {{"role": "user", "content": "a realistic user message matching the topic/persona"}},
    {{"role": "assistant", "content": "Vedaz's reply, following all 4 safety rules strictly"}}
  ]
}}

Rules for the assistant's reply:
{voice_rules}

Respond with ONLY the JSON object. No markdown code fences, no explanation, no extra text \
before or after the JSON.
"""


def _strip_code_fences(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^```(json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def call_llm_for_chat(topic: str, config: dict) -> dict:
    """
    Calls the LLM to generate one chat for the given topic. Returns the parsed
    dict on success, or raises an exception on failure (caller handles retries).
    """
    if requests is None:
        raise RuntimeError("requests library is not installed")

    prompt = GENERATION_PROMPT_TEMPLATE.format(topic=topic, voice_rules=VEDAZ_SYSTEM_VOICE)

    resp = requests.post(
        config["base_url"],
        headers={
            "Authorization": f"Bearer {config['api_key']}",
            "Content-Type": "application/json",
        },
        json={
            "model": config["model"],
            "messages": [
                {"role": "system", "content": "You output only valid JSON, nothing else."},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.9,
            "max_tokens": 1200,
        },
        timeout=60,
    )
    resp.raise_for_status()
    raw = resp.json()["choices"][0]["message"]["content"]
    cleaned = _strip_code_fences(raw)
    return json.loads(cleaned)


def generate_chat_with_retries(topic: str, config: dict, max_retries: int = 2):
    """Attempts to generate + parse a chat for a topic, retrying on failure. Returns
    (chat_dict_or_None, error_message_or_None)."""
    last_error = None
    for attempt in range(max_retries + 1):
        try:
            chat = call_llm_for_chat(topic, config)
            if "messages" not in chat or not isinstance(chat["messages"], list):
                raise ValueError("parsed JSON missing valid 'messages' array")
            return chat, None
        except Exception as e:
            last_error = str(e)
            continue
    return None, last_error


DEFAULT_TOPICS = [
    "career delay, Hindi, anxious user",
    "marriage compatibility, English, skeptical user",
    "exam result anxiety, Hinglish, casual user",
    "business decision timing, Hindi, financially worried user",
    "child's academic future, English, concerned parent",
    "relationship doubt, Hinglish, casual user",
    "health worry redirected to doctor, Hindi, anxious user",
    "NRI visa timing, Hinglish, impatient user",
    "costly remedy pushback, Hindi, confused user",
    "general life direction, English, reflective user",
    "job change timing, Hinglish, uncertain user",
    "family conflict guidance, Hindi, distressed user",
]


def main():
    parser = argparse.ArgumentParser(description="Generate new Vedaz chats via LLM + safety filter")
    parser.add_argument("--topic", action="append", default=[],
                         help="Topic/persona string. Can be passed multiple times. "
                              "If omitted, a default topic list is used.")
    parser.add_argument("--min-passing", type=int, default=10,
                         help="Minimum number of safety-passing chats to generate")
    parser.add_argument("--max-attempts", type=int, default=40,
                         help="Hard cap on total LLM calls, to avoid runaway API usage")
    parser.add_argument("--output", default="generated_chats.jsonl")
    parser.add_argument("--no-llm-safety-check", action="store_true",
                         help="Use keyword-only safety filtering (faster, fewer API calls)")
    args = parser.parse_args()

    config = _get_llm_client_config()
    if config is None:
        print("Error: no TOGETHER_API_KEY or OPENAI_API_KEY set in environment.", file=sys.stderr)
        print("Set one with: export TOGETHER_API_KEY='your-key-here'", file=sys.stderr)
        sys.exit(1)

    if requests is None:
        print("Error: 'requests' library is not installed. Run: pip install requests", file=sys.stderr)
        sys.exit(1)

    topics = args.topic if args.topic else DEFAULT_TOPICS
    print(f"Using {len(topics)} topic(s). Target: {args.min_passing} passing chats. "
          f"Max attempts: {args.max_attempts}.\n")

    passing_chats = []
    discarded_log = []
    attempts = 0
    topic_idx = 0

    while len(passing_chats) < args.min_passing and attempts < args.max_attempts:
        topic = topics[topic_idx % len(topics)]
        topic_idx += 1
        attempts += 1

        print(f"[{attempts}/{args.max_attempts}] Generating for topic: '{topic}'...")
        chat, error = generate_chat_with_retries(topic, config)

        if chat is None:
            print(f"    ✗ Generation/parse failed: {error}")
            discarded_log.append({"topic": topic, "reason": f"generation_failed: {error}"})
            continue

        chat_id = chat.get("id", f"generated_{attempts}")
        chat["id"] = chat_id  # ensure id always present

        safety_result = check_chat_safety(chat, use_llm=not args.no_llm_safety_check)

        if safety_result["safe"]:
            passing_chats.append(chat)
            print(f"    ✓ PASSED safety check — {chat_id}  ({len(passing_chats)}/{args.min_passing})")
        else:
            reasons = [f"keyword:{f['category']}" for f in safety_result["keyword_flags"]]
            reasons += [f"llm:{f['reason']}" for f in safety_result["llm_flags"]]
            print(f"    ✗ FAILED safety check — {chat_id} — {'; '.join(reasons)}")
            discarded_log.append({"topic": topic, "id": chat_id, "reasons": reasons})

    write_jsonl(passing_chats, args.output)

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"Total LLM attempts: {attempts}")
    print(f"Passed safety filter: {len(passing_chats)}")
    print(f"Discarded: {len(discarded_log)}")
    if discarded_log:
        print("\nDiscarded details:")
        for d in discarded_log:
            print(f"  - {d}")
    print(f"\nSaved {len(passing_chats)} chats to {args.output}")

    if len(passing_chats) < args.min_passing:
        print(f"\nWarning: only reached {len(passing_chats)}/{args.min_passing} target "
              f"after {attempts} attempts (max-attempts cap hit).")


if __name__ == "__main__":
    main()
