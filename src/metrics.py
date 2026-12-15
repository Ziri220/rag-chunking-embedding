"""Exercice 6 : Precision@K, Recall@K, Reciprocal Rank, MRR et temps."""
import time


def evaluate(retrieved_ids, relevant_ids, k=5):
    """retrieved_ids : ids dans l'ordre des résultats (doc_id par défaut).
    relevant_ids : ids de référence, indépendants du découpage.
    """
    top, pertinents = list(retrieved_ids)[:k], set(relevant_ids)
    if not pertinents:
        raise ValueError("aucune référence pour cette question")
    precision = sum(i in pertinents for i in top) / k
    recall = len(pertinents & set(top)) / len(pertinents)  # un document compté une seule fois
    rr = next((1 / rang for rang, i in enumerate(top, 1) if i in pertinents), 0.0)
    return precision, recall, rr


def mrr(reciprocal_ranks):
    return sum(reciprocal_ranks) / len(reciprocal_ranks)


def chrono(fonction, *args, **kwargs):
    """Retourne (résultat, durée en secondes)."""
    debut = time.perf_counter()
    resultat = fonction(*args, **kwargs)
    return resultat, time.perf_counter() - debut


def evaluer_questions(questions, rechercher, k=5):
    """questions : [{"question": str, "relevant_ids": [doc_id, ...]}]
    rechercher(question, k) -> [(chunk, score)]
    """
    scores, temps = [], []
    for q in questions:
        resultats, duree = chrono(rechercher, q["question"], k)
        scores.append(evaluate([c["doc_id"] for c, _ in resultats], q["relevant_ids"], k))
        temps.append(duree)
    n = len(scores)
    return {"precision": sum(s[0] for s in scores) / n,
            "recall": sum(s[1] for s in scores) / n,
            "mrr": mrr([s[2] for s in scores]),
            "temps_moyen_ms": 1000 * sum(temps) / n}
