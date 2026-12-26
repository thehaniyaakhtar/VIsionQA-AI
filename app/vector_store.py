"""A FAISS index and the details of each image, saved to disk together."""
import json
from threading import RLock

import faiss
import numpy as np

from app.config import EMBEDDING_DIM, INDEX_FILE, METADATA_FILE

_lock = RLock()


def _load():
    if INDEX_FILE.exists() and METADATA_FILE.exists():
        index = faiss.read_index(str(INDEX_FILE))
        metadata = json.loads(METADATA_FILE.read_text(encoding="utf-8"))
        if index.ntotal == len(metadata):
            return index, metadata
    return faiss.IndexFlatIP(EMBEDDING_DIM), []


index, metadata = _load()


def _save():
    faiss.write_index(index, str(INDEX_FILE))
    METADATA_FILE.write_text(json.dumps(metadata), encoding="utf-8")


def add_image(record, embedding):
    with _lock:
        index.add(embedding.reshape(1, -1))
        metadata.append(record)
        _save()


def remove_image(image_id):
    """Returns the removed record, or None if there was no such image."""
    with _lock:
        for position, record in enumerate(metadata):
            if record["id"] == image_id:
                index.remove_ids(np.array([position], dtype="int64"))
                del metadata[position]
                _save()
                return record
    return None


def list_images():
    with _lock:
        return list(reversed(metadata))


def search(embedding, top_k=5, exclude_id=None):
    with _lock:
        if not index.ntotal:
            return []
        wanted = min(top_k + (exclude_id is not None), index.ntotal)
        scores, positions = index.search(embedding.reshape(1, -1), wanted)
        matches = [
            {**metadata[position], "similarity": round(float(score), 4)}
            for score, position in zip(scores[0], positions[0])
            if position != -1 and metadata[position]["id"] != exclude_id
        ]
    return matches[:top_k]
