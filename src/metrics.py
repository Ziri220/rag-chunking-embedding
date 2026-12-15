"""Exercice 6 : métriques de Retrieval (version minimale, à compléter par Ex6)."""

def evaluate(retrieved_ids, relevant_ids, k):
    """Retourne (precision@k, recall@k, reciprocal_rank)."""
    top = list(retrieved_ids)[:k]
    rel = set(relevant_ids)
    hits = [i for i in top if i in rel]
    precision = len(hits) / k
    recall = len(set(hits)) / len(rel) if rel else 0.0
    rr = next((1 / r for r, i in enumerate(top, 1) if i in rel), 0.0)
    return precision, recall, rr