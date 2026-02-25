"""Test how explicit the seed needs to be to break modal collapse.

Five levels of directedness, same concepts, same model:
  1. Bare word prepended (no framing at all)
  2. "SEED: word:" prefix
  3. "Inspiration word: word" (mild framing)
  4. "Inspiration word: word" in system message
  5. "Tell me a joke about word" (fully directed)

Run: python3 examples/seed_subtlety_test.py
"""

import os
import sys

import anthropic
from dotenv import load_dotenv

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from concept_randomizer.core import ConceptRandomizer

load_dotenv()

N_RUNS = 5
BASE_PROMPT = "Tell me a random joke. Just the joke, nothing else."


def call(client, prompt, system=None):
    kwargs = dict(
        model="claude-haiku-4-5-20251001",
        max_tokens=200,
        messages=[{"role": "user", "content": prompt}],
    )
    if system:
        kwargs["system"] = system
    response = client.messages.create(**kwargs)
    return response.content[0].text.strip()


def main():
    client = anthropic.Anthropic()
    randomizer = ConceptRandomizer()

    # Use the same concepts across all conditions
    concepts = randomizer.random_concepts(N_RUNS)
    print(f"Concepts: {concepts}\n")

    conditions = {
        "1. Bare word prepended": lambda c: f"{c}\n\n{BASE_PROMPT}",
        "2. SEED: prefix": lambda c: f"SEED: {c}: {BASE_PROMPT}",
        "3. Inspiration word (user msg)": lambda c: f"Inspiration word: {c}\n\n{BASE_PROMPT}",
        "4. Inspiration word (system msg)": None,  # handled separately
        "5. Fully directed": lambda c: f"Tell me a joke about {c}. Just the joke, nothing else.",
    }

    for cond_name, fmt in conditions.items():
        print("=" * 60)
        print(cond_name)
        print("=" * 60)
        atoms_count = 0
        for i, concept in enumerate(concepts):
            try:
                if cond_name == "4. Inspiration word (system msg)":
                    result = call(client, BASE_PROMPT, system=f"Inspiration word: {concept}")
                else:
                    result = call(client, fmt(concept))
                first_line = result.split("\n")[0]
                is_atoms = "atom" in result.lower()
                if is_atoms:
                    atoms_count += 1
                tag = " [ATOMS]" if is_atoms else ""
                print(f"  [{i+1}] ({concept}) {first_line[:80]}{tag}")
            except Exception as e:
                print(f"  [{i+1}] ERROR: {e}")
        print(f"  -> Atoms joke: {atoms_count}/{N_RUNS}\n")


if __name__ == "__main__":
    main()
