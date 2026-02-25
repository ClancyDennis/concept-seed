"""Load and manage GloVe embedding vectors."""

import os
import pathlib

import numpy as np

DEFAULT_GLOVE_DIR = pathlib.Path(__file__).parent.parent / "data"
GLOVE_FILENAME = "glove.6B.100d.txt"


def load_glove(glove_path=None, cache_dir=None):
    """Load GloVe vectors from text file, with numpy caching for fast reload.

    Returns:
        words: list of words (vocabulary)
        vectors: numpy array of shape (vocab_size, embed_dim), L2-normalized
    """
    if glove_path is None:
        glove_path = DEFAULT_GLOVE_DIR / GLOVE_FILENAME

    glove_path = pathlib.Path(glove_path)
    if not glove_path.exists():
        raise FileNotFoundError(
            f"GloVe file not found at {glove_path}\n"
            f"Run: bash scripts/download_glove.sh"
        )

    if cache_dir is None:
        cache_dir = glove_path.parent

    cache_dir = pathlib.Path(cache_dir)
    words_cache = cache_dir / "glove_words.npy"
    vectors_cache = cache_dir / "glove_vectors.npy"

    # Use cache if it exists and is newer than the source file
    if (
        words_cache.exists()
        and vectors_cache.exists()
        and words_cache.stat().st_mtime > glove_path.stat().st_mtime
    ):
        words = np.load(words_cache, allow_pickle=True).tolist()
        vectors = np.load(vectors_cache)
        return words, vectors

    # Parse the GloVe text file
    words = []
    vector_list = []

    with open(glove_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip().split(" ")
            word = parts[0]
            vec = np.array([float(x) for x in parts[1:]], dtype=np.float32)
            words.append(word)
            vector_list.append(vec)

    vectors = np.stack(vector_list)

    # L2-normalize so cosine similarity = dot product
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1, norms)  # avoid division by zero
    vectors = vectors / norms

    # Cache for fast reload
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(words_cache, np.array(words, dtype=object))
    np.save(vectors_cache, vectors)

    return words, vectors
