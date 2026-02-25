"""Demo: Compare joke diversity with and without concept randomizer seeding.

Generates jokes two ways:
  1. Naive: "Tell me a random joke" (repeats tend to cluster)
  2. Seeded: Pick a random concept first, then ask for a joke about it

Run: python examples/joke_generator.py
"""

import os
import sys

import anthropic
from dotenv import load_dotenv

# Add parent dir so we can import concept_randomizer
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from concept_randomizer.core import ConceptRandomizer

load_dotenv()


def generate_joke_naive(client, index):
    """Ask the LLM for a random joke with no seeding."""
    response = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=200,
        messages=[{
            "role": "user",
            "content": "Tell me a random joke. Just the joke, nothing else.",
        }],
    )
    return response.content[0].text.strip()


def generate_joke_seeded(client, concept):
    """Ask the LLM for a joke seeded with a random concept."""
    response = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=200,
        messages=[{
            "role": "user",
            "content": f"Tell me a joke about: {concept}. Just the joke, nothing else.",
        }],
    )
    return response.content[0].text.strip()


def main():
    client = anthropic.Anthropic()
    randomizer = ConceptRandomizer()

    n = 10

    print("=" * 60)
    print("NAIVE: 'Tell me a random joke' x", n)
    print("=" * 60)
    naive_topics = []
    for i in range(n):
        joke = generate_joke_naive(client, i)
        print(f"\n--- Joke {i+1} ---")
        print(joke)
        naive_topics.append(joke[:50])

    print("\n")
    print("=" * 60)
    print("SEEDED: Random concept -> joke about it x", n)
    print("=" * 60)
    concepts = randomizer.random_concepts(n)
    for i, concept in enumerate(concepts):
        joke = generate_joke_seeded(client, concept)
        print(f"\n--- Joke {i+1} (concept: {concept}) ---")
        print(joke)

    print("\n")
    print("=" * 60)
    print("CONCEPTS USED:", ", ".join(concepts))
    print("=" * 60)


if __name__ == "__main__":
    main()
