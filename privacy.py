import hashlib
import numpy as np

# simple in-memory store mapping embedding hashes to pseudonyms
_pseudonym_store = {}


def _hash_embedding(embedding: np.ndarray) -> str:
    """Compute a SHA256 hash of the embedding array."""
    return hashlib.sha256(embedding.tobytes()).hexdigest()


def pseudonymize_embedding(embedding: np.ndarray) -> str:
    """Return a consistent pseudonym for a given embedding.

    If the embedding hasn't been seen before a new pseudonym is assigned.
    """
    h = _hash_embedding(embedding)
    if h not in _pseudonym_store:
        # assign sequential pseudonym label
        _pseudonym_store[h] = f"user_{len(_pseudonym_store) + 1}"
    return _pseudonym_store[h]


def lookup_pseudonym(embedding: np.ndarray) -> str:
    """Retrieve the pseudonym for an existing embedding or None."""
    h = _hash_embedding(embedding)
    return _pseudonym_store.get(h)


def clear_store():
    """Utility to clear the in-memory pseudonym store (testing/demo)."""
    _pseudonym_store.clear()
