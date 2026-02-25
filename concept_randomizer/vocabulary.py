"""Filter raw GloVe vocabulary down to interesting, recognizable concepts."""

import pathlib
import re

import numpy as np

# Try to load a set of known English words for filtering proper nouns/junk
_ENGLISH_WORDS = None

def _load_english_words():
    """Load known English words from system dictionary or bundled list."""
    global _ENGLISH_WORDS
    if _ENGLISH_WORDS is not None:
        return _ENGLISH_WORDS

    dict_paths = [
        pathlib.Path("/usr/share/dict/words"),
        pathlib.Path("/usr/share/dict/american-english"),
    ]

    for p in dict_paths:
        if p.exists():
            with open(p) as f:
                # Lowercase all, keep only purely alphabetic entries
                _ENGLISH_WORDS = {
                    w.strip().lower() for w in f if w.strip().isalpha()
                }
            return _ENGLISH_WORDS

    # Fallback: no filtering by dictionary
    _ENGLISH_WORDS = set()
    return _ENGLISH_WORDS

# Words that are too generic or structural to be interesting concepts
STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "shall", "can", "need", "dare", "ought",
    "used", "to", "of", "in", "for", "on", "with", "at", "by", "from",
    "as", "into", "through", "during", "before", "after", "above", "below",
    "between", "out", "off", "over", "under", "again", "further", "then",
    "once", "here", "there", "when", "where", "why", "how", "all", "both",
    "each", "few", "more", "most", "other", "some", "such", "no", "nor",
    "not", "only", "own", "same", "so", "than", "too", "very", "just",
    "because", "but", "and", "or", "if", "while", "although", "though",
    "that", "this", "these", "those", "i", "me", "my", "myself", "we",
    "our", "ours", "ourselves", "you", "your", "yours", "yourself", "he",
    "him", "his", "himself", "she", "her", "hers", "herself", "it", "its",
    "itself", "they", "them", "their", "theirs", "themselves", "what",
    "which", "who", "whom", "whose", "about", "also", "still", "even",
    "much", "many", "well", "back", "now", "up", "down", "got", "get",
    "like", "make", "made", "said", "say", "go", "went", "going", "come",
    "came", "take", "took", "know", "knew", "think", "thought", "see",
    "saw", "want", "give", "gave", "use", "find", "found", "tell", "told",
    "ask", "asked", "seem", "feel", "felt", "try", "leave", "left", "call",
    "called", "keep", "kept", "let", "put", "show", "shown", "mean",
    "turn", "turned", "start", "began", "begin", "run", "ran",
}

# Regex: valid concept words are alphabetic, 3+ chars, no digits/punctuation
_VALID_WORD = re.compile(r"^[a-z]{3,}$")


def filter_vocabulary(words, vectors, min_length=3, max_length=20, max_rank=50000):
    """Filter vocabulary to interesting, recognizable concept words.

    GloVe files are sorted by frequency (most common first), so word index
    is a proxy for rarity. We use max_rank to cut off the long tail of
    obscure proper nouns and junk.

    Args:
        words: list of words from GloVe
        vectors: corresponding embedding matrix (normalized)
        min_length: minimum word length
        max_length: maximum word length
        max_rank: only consider the top N most frequent words (default 50K)

    Returns:
        filtered_words: list of words that pass the filter
        filtered_vectors: corresponding embedding matrix
    """
    english = _load_english_words()
    keep_indices = []
    limit = min(len(words), max_rank)

    for i in range(limit):
        word = words[i]

        # Must be lowercase alphabetic, reasonable length
        if not _VALID_WORD.match(word):
            continue

        if len(word) < min_length or len(word) > max_length:
            continue

        # Skip stopwords
        if word in STOPWORDS:
            continue

        # If we have a dictionary, require the word to be in it
        # This filters out proper nouns, abbreviations, and junk
        if english and word not in english:
            continue

        keep_indices.append(i)

    keep_indices = np.array(keep_indices)
    filtered_words = [words[i] for i in keep_indices]
    filtered_vectors = vectors[keep_indices]

    return filtered_words, filtered_vectors
