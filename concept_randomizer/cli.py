"""Command-line interface for concept randomizer."""

import argparse
import sys

import numpy as np

from .core import ConceptRandomizer


def main():
    parser = argparse.ArgumentParser(
        description="Generate random concepts using embedding space geometry."
    )
    parser.add_argument(
        "-n", "--count",
        type=int,
        default=1,
        help="Number of random concepts to generate (default: 1)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducibility",
    )
    parser.add_argument(
        "--backend",
        type=str,
        default="glove",
        choices=["glove", "openai"],
        help="Embedding backend: glove (100d, default) or openai (1536d, needs datasets pkg)",
    )
    parser.add_argument(
        "--glove-path",
        type=str,
        default=None,
        help="Path to GloVe embeddings file",
    )
    parser.add_argument(
        "--show-similarity",
        action="store_true",
        help="Show cosine similarity score for each concept",
    )

    args = parser.parse_args()

    try:
        randomizer = ConceptRandomizer(backend=args.backend, glove_path=args.glove_path)
    except (FileNotFoundError, ImportError) as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    rng = np.random.default_rng(args.seed)

    for _ in range(args.count):
        if args.show_similarity:
            word, sim = randomizer.random_concept_with_similarity(rng=rng)
            print(f"{word}\t{sim:.4f}")
        else:
            print(randomizer.random_concept(rng=rng))


if __name__ == "__main__":
    main()
