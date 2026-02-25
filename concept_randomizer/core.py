"""Core concept randomizer: random vectors → nearest concept lookup."""

import numpy as np

from .embeddings import load_glove
from .vocabulary import filter_vocabulary


class ConceptRandomizer:
    """Generate random concepts by sampling directions in embedding space."""

    def __init__(self, backend="glove", glove_path=None):
        """Load embeddings and build the filtered vocabulary.

        Args:
            backend: "glove" (default, 100d) or "openai" (1536d, requires datasets pkg)
            glove_path: path to GloVe text file (only used with glove backend)
        """
        if backend == "openai":
            from .openai_embeddings import load_openai_embeddings
            self.words, self.vectors = load_openai_embeddings()
        else:
            raw_words, raw_vectors = load_glove(glove_path)
            self.words, self.vectors = filter_vocabulary(raw_words, raw_vectors)
        self.embed_dim = self.vectors.shape[1]
        self.vocab_size = len(self.words)

    def random_concept(self, rng=None):
        """Generate a single random concept.

        Samples a random unit vector on the hypersphere, then finds the
        nearest word by cosine similarity (= dot product on unit vectors).

        Args:
            rng: numpy random Generator (created if None)

        Returns:
            word: a random concept string
        """
        if rng is None:
            rng = np.random.default_rng()

        # Random direction: sample N(0,1) per dimension, normalize to unit sphere
        vec = rng.standard_normal(self.embed_dim).astype(np.float32)
        vec /= np.linalg.norm(vec)

        # Cosine similarity = dot product (vectors are pre-normalized)
        similarities = self.vectors @ vec
        best_idx = int(np.argmax(similarities))

        return self.words[best_idx]

    def random_concepts(self, n, rng=None):
        """Generate n random concepts.

        Args:
            n: number of concepts to generate
            rng: numpy random Generator (created if None)

        Returns:
            list of concept strings
        """
        if rng is None:
            rng = np.random.default_rng()

        return [self.random_concept(rng=rng) for _ in range(n)]

    def random_concept_with_similarity(self, rng=None):
        """Generate a random concept and return its similarity score.

        Useful for diagnostics — low similarity means the random vector
        landed far from any real concept.

        Returns:
            (word, similarity) tuple
        """
        if rng is None:
            rng = np.random.default_rng()

        vec = rng.standard_normal(self.embed_dim).astype(np.float32)
        vec /= np.linalg.norm(vec)

        similarities = self.vectors @ vec
        best_idx = int(np.argmax(similarities))

        return self.words[best_idx], float(similarities[best_idx])


# Module-level convenience — lazily initialized
_default_randomizer = None


def random_concept(seed=None):
    """Generate a single random concept (convenience function).

    Lazily loads embeddings on first call.
    """
    global _default_randomizer
    if _default_randomizer is None:
        _default_randomizer = ConceptRandomizer()

    rng = np.random.default_rng(seed)
    return _default_randomizer.random_concept(rng=rng)
