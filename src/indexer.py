"""Exercice 4 : index FAISS (produit scalaire sur vecteurs normalisés = cosinus)."""
import faiss
import numpy as np


def _preparer(vecteurs):
    v = np.array(vecteurs, dtype="float32", copy=True)
    if v.ndim == 1:
        v = v[None, :]
    faiss.normalize_L2(v)
    return v


def build_index(embeddings, chunks):
    """L'ordre des embeddings doit être celui des chunks."""
    v = _preparer(embeddings)
    if len(v) != len(chunks):
        raise ValueError(f"{len(v)} vecteurs pour {len(chunks)} chunks")
    index = faiss.IndexFlatIP(v.shape[1])
    index.add(v)
    assert index.ntotal == len(chunks)
    return index


def search(index, query_embedding, chunks, k=5):
    """Retourne [(chunk, score)] par score décroissant."""
    scores, ids = index.search(_preparer(query_embedding), k)
    return [(chunks[i], float(s)) for i, s in zip(ids[0], scores[0]) if i >= 0]


def afficher(resultats):
    for rang, (c, s) in enumerate(resultats, 1):
        print(f"{rang}. score={s:.3f} | {c['source']} | page {c['page']}\n{c['text'][:250]}\n")
