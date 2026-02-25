"""Test concept seeding across Claude, GPT, and Gemini.

Also tests whether the raw embedding vector works as a seed,
or if the concept word is what matters.

Four conditions per model, 3 runs each:
  1. No seed (baseline)
  2. Concept word only ("Inspiration word: stagecoach")
  3. Raw vector only ("Seed vector: [0.23, -0.11, ...]")
  4. Both word + vector

Run: python examples/multi_model_test.py
"""

import os
import sys

import numpy as np
from dotenv import load_dotenv

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from concept_randomizer.core import ConceptRandomizer

load_dotenv()

PROMPT = "Write a very short story (3-4 sentences) about loss."
N_RUNS = 3


def call_claude_haiku(prompt, system=None):
    import anthropic
    client = anthropic.Anthropic()
    kwargs = dict(
        model="claude-haiku-4-5-20251001",
        max_tokens=300,
        messages=[{"role": "user", "content": prompt}],
    )
    if system:
        kwargs["system"] = system
    response = client.messages.create(**kwargs)
    return response.content[0].text.strip()


def call_claude_sonnet(prompt, system=None):
    import anthropic
    client = anthropic.Anthropic()
    kwargs = dict(
        model="claude-sonnet-4-6",
        max_tokens=300,
        messages=[{"role": "user", "content": prompt}],
    )
    if system:
        kwargs["system"] = system
    response = client.messages.create(**kwargs)
    return response.content[0].text.strip()


def call_gpt4o_mini(prompt, system=None):
    from openai import OpenAI
    client = OpenAI()
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        max_tokens=300,
        messages=messages,
    )
    return response.choices[0].message.content.strip()


def call_gpt52(prompt, system=None):
    from openai import OpenAI
    client = OpenAI()
    response = client.responses.create(
        model="gpt-5.2",
        instructions=system or "",
        input=prompt,
    )
    return response.output_text.strip()


def call_gemini_flash(prompt, system=None):
    from google import genai
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    config = {}
    if system:
        config["system_instruction"] = system
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
        config=config,
    )
    return response.text.strip()


def call_gemini_pro(prompt, system=None):
    from google import genai
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    config = {}
    if system:
        config["system_instruction"] = system
    response = client.models.generate_content(
        model="gemini-3.1-pro-preview",
        contents=prompt,
        config=config,
    )
    return response.text.strip()


MODELS = {
    "Claude Haiku 4.5": call_claude_haiku,
    "Claude Sonnet 4.6": call_claude_sonnet,
    "GPT-4o-mini": call_gpt4o_mini,
    "GPT-5.2": call_gpt52,
    "Gemini 2.5 Flash": call_gemini_flash,
    "Gemini 3.1 Pro": call_gemini_pro,
}


def format_vector_short(vec, n=8):
    """Format a vector as a short string for the prompt."""
    parts = [f"{v:.4f}" for v in vec[:n]]
    return "[" + ", ".join(parts) + ", ...]"


def main():
    randomizer = ConceptRandomizer()

    # Pre-generate concepts and their vectors for consistency
    rng = np.random.default_rng()
    seeds = []
    for _ in range(N_RUNS):
        vec = rng.standard_normal(randomizer.embed_dim).astype(np.float32)
        vec /= np.linalg.norm(vec)
        similarities = randomizer.vectors @ vec
        best_idx = int(np.argmax(similarities))
        word = randomizer.words[best_idx]
        seeds.append((word, vec))

    for model_name, call_fn in MODELS.items():
        print("\n" + "=" * 70)
        print(f"MODEL: {model_name}")
        print("=" * 70)

        # Condition 1: No seed
        print(f"\n--- No seed ---")
        for i in range(N_RUNS):
            try:
                result = call_fn(PROMPT)
                print(f"\n[{i+1}] {result[:200]}...")
            except Exception as e:
                print(f"\n[{i+1}] ERROR: {e}")

        # Condition 2: Concept word only
        print(f"\n--- Concept word only ---")
        for i in range(N_RUNS):
            word, _ = seeds[i]
            prompt = f"Inspiration word: {word}\n\n{PROMPT}"
            try:
                result = call_fn(prompt)
                print(f"\n[{i+1}] (word: {word}) {result[:200]}...")
            except Exception as e:
                print(f"\n[{i+1}] ERROR: {e}")

        # Condition 3: Raw vector only
        print(f"\n--- Raw vector only ---")
        for i in range(N_RUNS):
            _, vec = seeds[i]
            vec_str = format_vector_short(vec, n=12)
            prompt = (
                f"Seed vector: {vec_str}\n"
                f"Use this numerical vector as creative inspiration.\n\n"
                f"{PROMPT}"
            )
            try:
                result = call_fn(prompt)
                print(f"\n[{i+1}] (vector: {vec_str[:40]}...) {result[:200]}...")
            except Exception as e:
                print(f"\n[{i+1}] ERROR: {e}")

        # Condition 4: Word + vector
        print(f"\n--- Word + vector ---")
        for i in range(N_RUNS):
            word, vec = seeds[i]
            vec_str = format_vector_short(vec, n=8)
            prompt = (
                f"Inspiration word: {word}\n"
                f"Embedding vector: {vec_str}\n\n"
                f"{PROMPT}"
            )
            try:
                result = call_fn(prompt)
                print(f"\n[{i+1}] (word: {word}) {result[:200]}...")
            except Exception as e:
                print(f"\n[{i+1}] ERROR: {e}")

    print("\n" + "=" * 70)
    print("SEEDS USED:")
    for i, (word, vec) in enumerate(seeds):
        print(f"  {i+1}. {word} -> {format_vector_short(vec, 6)}")
    print("=" * 70)


if __name__ == "__main__":
    main()
