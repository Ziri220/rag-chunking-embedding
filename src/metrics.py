"""Exercice 6 : Precision@K, Recall@K, Reciprocal Rank, MRR et temps."""
import time


def evaluate(retrieved_ids, relevant_ids, k=5):
    """Retourne (precision@k, recall@k, reciprocal_rank).

    retrieved_ids : ids des passages récupérés, dans l'ordre (un id pertinent
                    identifie la preuve qu'il couvre, voir src/relevance.py).
    relevant_ids  : ids de référence, indépendants du découpage.
    """
    top, pertinents = list(retrieved_ids)[:k], set(relevant_ids)
    if not pertinents:
        return 0.0, 0.0, 0.0
    hits = [i for i in top if i in pertinents]
    precision = len(hits) / k
    recall = len(set(hits)) / len(pertinents)  # une preuve retrouvée est comptée une seule fois
    rr = next((1 / rang for rang, i in enumerate(top, 1) if i in pertinents), 0.0)
    return precision, recall, rr


def mrr(reciprocal_ranks):
    """MRR = moyenne des rangs réciproques sur l'ensemble des questions."""
    rr = list(reciprocal_ranks)
    return sum(rr) / len(rr) if rr else 0.0


def chrono(fonction, *args, **kwargs):
    """Retourne (résultat, durée en secondes)."""
    debut = time.perf_counter()
    resultat = fonction(*args, **kwargs)
    return resultat, time.perf_counter() - debut
