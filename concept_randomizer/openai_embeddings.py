"""Load pre-computed OpenAI embeddings from the Qdrant DBpedia dataset on HuggingFace.

Dataset: Qdrant/dbpedia-entities-openai3-text-embedding-3-small-1536-100K
Contains ~100K DBpedia entities embedded with text-embedding-3-small (1536d).
Free download, no API key needed.
"""

import pathlib
import re

import numpy as np

DEFAULT_CACHE_DIR = pathlib.Path(__file__).parent.parent / "data" / "openai"

DATASET_ID = "Qdrant/dbpedia-entities-openai3-text-embedding-3-small-1536-100K"
EMBEDDING_COL = "text-embedding-3-small-1536-embedding"

# Skip entries with disambiguation markers or overly specific qualifiers
_SKIP_PATTERN = re.compile(r"\(.*\)$")


def _clean_title(title):
    """Clean a DBpedia entity title into a usable concept string."""
    # Strip dbpedia prefix if present
    if title.startswith("<dbpedia:"):
        title = title[len("<dbpedia:"):]
    if title.endswith(">"):
        title = title[:-1]

    # Underscores to spaces
    title = title.replace("_", " ")

    return title.strip().lower()


def load_openai_embeddings(cache_dir=None):
    """Load pre-computed OpenAI embeddings from HuggingFace.

    Downloads the Qdrant DBpedia dataset on first run and caches as .npy files.

    Requires: pip install datasets

    Returns:
        words: list of concept strings
        vectors: numpy array of shape (N, 1536), L2-normalized
    """
    if cache_dir is None:
        cache_dir = DEFAULT_CACHE_DIR

    cache_dir = pathlib.Path(cache_dir)
    words_cache = cache_dir / "openai_words.npy"
    vectors_cache = cache_dir / "openai_vectors.npy"

    # Use cache if it exists
    if words_cache.exists() and vectors_cache.exists():
        words = np.load(words_cache, allow_pickle=True).tolist()
        vectors = np.load(vectors_cache)
        return words, vectors

    # Load from HuggingFace
    try:
        from datasets import load_dataset
    except ImportError:
        raise ImportError(
            "The 'datasets' package is required for the OpenAI backend.\n"
            "Install it with: pip install datasets"
        )

    print(f"Downloading {DATASET_ID} from HuggingFace (first run only)...")
    ds = load_dataset(DATASET_ID, split="train")

    words = []
    vector_list = []

    for row in ds:
        title = row.get("title", "")
        embedding = row.get(EMBEDDING_COL)

        if not title or embedding is None:
            continue

        cleaned = _clean_title(title)

        # Skip empty, very short, or disambiguation entries
        if len(cleaned) < 3:
            continue
        if _SKIP_PATTERN.search(cleaned):
            continue

        words.append(cleaned)
        vector_list.append(np.array(embedding, dtype=np.float32))

    vectors = np.stack(vector_list)

    # L2-normalize
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1, norms)
    vectors = vectors / norms

    # Cache
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(words_cache, np.array(words, dtype=object))
    np.save(vectors_cache, vectors)

    print(f"Cached {len(words)} concepts to {cache_dir}")
    return words, vectors
