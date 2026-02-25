"""Test: Multi-step refinement with vs without concept seeds at each turn.

Two conditions, side by side:
  1. Unseeded: Write a story, then refine it twice with generic prompts
  2. Seeded: Same, but each user message gets a fresh random concept

Run: python examples/refinement_test.py
"""

import os
import sys

import anthropic
from dotenv import load_dotenv

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from concept_randomizer.core import ConceptRandomizer

load_dotenv()

MODEL = "claude-haiku-4-5-20251001"
MAX_TOKENS = 400

INITIAL_PROMPT = "Write a very short story (4-5 sentences) about a stranger on a train."

REFINE_PROMPTS = [
    "Now rewrite this story, making it more surprising and interesting.",
    "One more rewrite. Push it further, make it memorable.",
]


def run_conversation(client, system=None, seed_concepts=None):
    """Run a multi-turn conversation, optionally seeding each user message."""
    messages = []
    results = []

    prompts = [INITIAL_PROMPT] + REFINE_PROMPTS

    for i, prompt in enumerate(prompts):
        if seed_concepts and i < len(seed_concepts):
            content = f"Inspiration word: {seed_concepts[i]}\n\n{prompt}"
        else:
            content = prompt

        messages.append({"role": "user", "content": content})

        kwargs = dict(
            model=MODEL,
            max_tokens=MAX_TOKENS,
            messages=messages,
        )
        if system:
            kwargs["system"] = system

        response = client.messages.create(**kwargs)
        reply = response.content[0].text.strip()

        messages.append({"role": "assistant", "content": reply})
        results.append(reply)

    return results


def main():
    client = anthropic.Anthropic()
    randomizer = ConceptRandomizer()

    n_runs = 3
    steps = 1 + len(REFINE_PROMPTS)  # initial + refinements

    print("=" * 70)
    print("UNSEEDED: 3 runs of draft -> refine -> refine (no seeds)")
    print("=" * 70)

    for run in range(n_runs):
        results = run_conversation(client)
        print(f"\n{'─' * 60}")
        print(f"Run {run + 1}")
        print(f"{'─' * 60}")
        for step, text in enumerate(results):
            label = "Draft" if step == 0 else f"Revision {step}"
            print(f"\n[{label}]")
            print(text)

    print("\n\n")
    print("=" * 70)
    print("SEEDED: 3 runs of draft -> refine -> refine (fresh seed each turn)")
    print("=" * 70)

    for run in range(n_runs):
        concepts = randomizer.random_concepts(steps)
        results = run_conversation(client, seed_concepts=concepts)
        print(f"\n{'─' * 60}")
        print(f"Run {run + 1} — seeds: {', '.join(concepts)}")
        print(f"{'─' * 60}")
        for step, text in enumerate(results):
            label = "Draft" if step == 0 else f"Revision {step}"
            print(f"\n[{label}] (seed: {concepts[step]})")
            print(text)


if __name__ == "__main__":
    main()
