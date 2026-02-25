"""Test: Does concept seeding improve diversity in scientific/technical writing?

Task: Write sections of a paper describing *this* project (concept_randomizer).
We give the model the same background context about the project, then ask it
to write specific sections multiple times.

Three conditions, 3 runs each:
  1. Baseline: "Write a Related Work section for this paper" (no seed)
  2. Seeded: Same, but a random concept is injected as a framing lens
  3. Multi-step seeded: Draft, then revise with a new seed each turn

Uses Claude Opus for higher writing quality.

Run: python examples/scientific_writing_test.py
"""

import os
import sys

import anthropic
from dotenv import load_dotenv

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from concept_randomizer.core import ConceptRandomizer

load_dotenv()

MODEL = "claude-opus-4-6"
MAX_TOKENS = 600

# Project context that every condition gets
PROJECT_CONTEXT = """
This paper describes a tool called Concept Randomizer. The problem: LLMs are
bad at generating random or diverse content. Ask for "a random joke" ten times
and you get the same joke. Ask 25 different models to write a metaphor about
time and they produce 71-82% similar outputs (NeurIPS 2025, "Artificial
Hivemind"). Temperature is weakly correlated with novelty.

Our approach: use word embedding geometry as an external randomness source.
Generate a random unit vector on the embedding hypersphere (from os.urandom),
find the nearest real word by cosine similarity, and use that as an LLM prompt
seed. We tested with GloVe (100d, 33K vocab) and pre-computed OpenAI
text-embedding-3-small (1536d, 89K concepts from DBpedia).

Results: 10/10 identical jokes without seeding vs 10/10 different jokes with
seeding. In multi-turn creative writing, unseeded refinement converges to the
same narrative template across runs; seeded refinement produces structurally
different stories at each revision.
"""

SECTION_PROMPT = (
    "Write a 'Related Work' section (2-3 paragraphs) for an academic paper "
    "about this project. Cite real, specific papers and systems where possible. "
    "Do not invent citations. Use an academic but readable tone."
)


def baseline(client):
    """No seed, just write the section."""
    response = client.messages.create(
        model=MODEL,
        max_tokens=MAX_TOKENS,
        messages=[{
            "role": "user",
            "content": f"{PROJECT_CONTEXT}\n\n{SECTION_PROMPT}",
        }],
    )
    return response.content[0].text.strip()


def seeded(client, concept):
    """Inject a random concept as a framing lens."""
    response = client.messages.create(
        model=MODEL,
        max_tokens=MAX_TOKENS,
        messages=[{
            "role": "user",
            "content": (
                f"Framing concept: {concept}\n"
                f"Use this concept as a lens or connection point when writing "
                f"the section. It should influence which related work you "
                f"emphasize and how you frame the contribution.\n\n"
                f"{PROJECT_CONTEXT}\n\n{SECTION_PROMPT}"
            ),
        }],
    )
    return response.content[0].text.strip()


def multistep_seeded(client, concepts):
    """Draft, then revise with a new seed at each step."""
    messages = []

    # Step 1: Draft with first seed
    messages.append({
        "role": "user",
        "content": (
            f"Framing concept: {concepts[0]}\n"
            f"Use this concept as a lens when writing.\n\n"
            f"{PROJECT_CONTEXT}\n\n{SECTION_PROMPT}"
        ),
    })
    r1 = client.messages.create(model=MODEL, max_tokens=MAX_TOKENS, messages=messages)
    draft = r1.content[0].text.strip()
    messages.append({"role": "assistant", "content": draft})

    # Step 2: Revise with second seed
    messages.append({
        "role": "user",
        "content": (
            f"New framing concept: {concepts[1]}\n\n"
            f"Revise the Related Work section. Incorporate a new angle "
            f"inspired by this concept. Don't just append; restructure "
            f"the argument."
        ),
    })
    r2 = client.messages.create(model=MODEL, max_tokens=MAX_TOKENS, messages=messages)
    revised = r2.content[0].text.strip()

    return draft, revised


def main():
    client = anthropic.Anthropic()
    randomizer = ConceptRandomizer()

    n_runs = 3

    # --- Baseline ---
    print("=" * 70)
    print(f"BASELINE: '{SECTION_PROMPT[:50]}...' x {n_runs} (no seed)")
    print("=" * 70)
    for i in range(n_runs):
        text = baseline(client)
        print(f"\n{'─' * 60}")
        print(f"Run {i + 1}")
        print(f"{'─' * 60}")
        print(text)

    # --- Single seed ---
    print("\n\n")
    print("=" * 70)
    print(f"SEEDED: same prompt, random concept as framing lens x {n_runs}")
    print("=" * 70)
    concepts = randomizer.random_concepts(n_runs)
    for i in range(n_runs):
        text = seeded(client, concepts[i])
        print(f"\n{'─' * 60}")
        print(f"Run {i + 1} (seed: {concepts[i]})")
        print(f"{'─' * 60}")
        print(text)

    # --- Multi-step seeded ---
    print("\n\n")
    print("=" * 70)
    print(f"MULTI-STEP SEEDED: draft + revise, new seed each turn x {n_runs}")
    print("=" * 70)
    for i in range(n_runs):
        pair = randomizer.random_concepts(2)
        draft, revised = multistep_seeded(client, pair)
        print(f"\n{'─' * 60}")
        print(f"Run {i + 1} — seeds: {pair[0]}, {pair[1]}")
        print(f"{'─' * 60}")
        print(f"\n[Draft] (seed: {pair[0]})")
        print(draft)
        print(f"\n[Revised] (seed: {pair[1]})")
        print(revised)

    print("\n")
    print("=" * 70)
    print("SINGLE SEEDS:", ", ".join(concepts))
    print("=" * 70)


if __name__ == "__main__":
    main()
