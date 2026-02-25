"""Test: Does seeding with a random concept improve creative writing diversity?

Three conditions, 5 samples each:
  1. Baseline: "Write a short story about loss" (no seed)
  2. System seed: Random concept in system message, same writing prompt
  3. User seed: Random concept prepended to the user message

Run: python examples/creative_writing_test.py
"""

import os
import sys

import anthropic
from dotenv import load_dotenv

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from concept_randomizer.core import ConceptRandomizer

load_dotenv()

MODEL = "claude-haiku-4-5-20251001"
MAX_TOKENS = 300
PROMPT = "Write a very short story (3-4 sentences) about loss."
N = 5


def baseline(client):
    """No seed. Just the prompt."""
    response = client.messages.create(
        model=MODEL,
        max_tokens=MAX_TOKENS,
        messages=[{"role": "user", "content": PROMPT}],
    )
    return response.content[0].text.strip()


def system_seed(client, concept):
    """Random concept planted in the system message."""
    response = client.messages.create(
        model=MODEL,
        max_tokens=MAX_TOKENS,
        system=f"Let the concept '{concept}' subtly influence your writing. Don't mention it directly unless it fits naturally.",
        messages=[{"role": "user", "content": PROMPT}],
    )
    return response.content[0].text.strip()


def user_seed(client, concept):
    """Random concept prepended to the user message."""
    response = client.messages.create(
        model=MODEL,
        max_tokens=MAX_TOKENS,
        messages=[{
            "role": "user",
            "content": f"Inspiration word: {concept}\n\n{PROMPT}",
        }],
    )
    return response.content[0].text.strip()


def main():
    client = anthropic.Anthropic()
    randomizer = ConceptRandomizer()
    concepts = randomizer.random_concepts(N * 2)  # N for system, N for user

    print("=" * 70)
    print(f"BASELINE: '{PROMPT}' x {N} (no seed)")
    print("=" * 70)
    for i in range(N):
        story = baseline(client)
        print(f"\n--- {i+1} ---")
        print(story)

    print("\n")
    print("=" * 70)
    print(f"SYSTEM SEED: concept in system message x {N}")
    print("=" * 70)
    for i in range(N):
        concept = concepts[i]
        story = system_seed(client, concept)
        print(f"\n--- {i+1} (seed: {concept}) ---")
        print(story)

    print("\n")
    print("=" * 70)
    print(f"USER SEED: 'Inspiration word: X' in user message x {N}")
    print("=" * 70)
    for i in range(N):
        concept = concepts[N + i]
        story = user_seed(client, concept)
        print(f"\n--- {i+1} (seed: {concept}) ---")
        print(story)

    print("\n")
    print("=" * 70)
    print("SYSTEM SEEDS:", ", ".join(concepts[:N]))
    print("USER SEEDS:  ", ", ".join(concepts[N:]))
    print("=" * 70)


if __name__ == "__main__":
    main()
