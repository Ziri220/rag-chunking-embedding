"""Exercice 6 : valide les métriques et résume qualité + temps.
python scripts/run_ex6.py   (aucun modèle requis : utilise results/ex5_*.csv)
Écrit results/ex6_tests.txt, results/ex6_metriques.csv, results/ex6_temps.csv
"""
import sys
from pathlib import Path

import pandas as pd

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))
from src.metrics import evaluate, mrr

sortie, log = RACINE / "results", []


def verifier(nom, obtenu, attendu):
    ok = all(abs(a - b) < 1e-9 for a, b in zip(obtenu, attendu))
    log.append(f"{'OK ' if ok else 'ECHEC'} {nom} : obtenu={tuple(round(x, 4) for x in obtenu)} attendu={attendu}")
    assert ok, nom


# 1) Tests unitaires sur des cas calculables à la main
verifier("2 pertinents sur 5, premier au rang 2", evaluate(["x", "a", "y", "b", "z"], {"a", "b"}, 5), (0.4, 1.0, 0.5))
verifier("aucun pertinent", evaluate(["x", "y", "z"], {"a"}, 5), (0.0, 0.0, 0.0))
verifier("doublon compté une seule fois en rappel", evaluate(["a", "a", "x"], {"a", "b"}, 5), (0.4, 0.5, 1.0))
verifier("k=3 ignore le rang 4", evaluate(["x", "y", "z", "a"], {"a"}, 3), (0.0, 0.0, 0.0))
verifier("MRR de 3 questions", (mrr([1, 0.5, 0]),), (0.5,))

# 2) Recalcul des moyennes de l'Ex5 à partir des scores par question
par_q = pd.read_csv(sortie / "ex5_par_question.csv")
ex5 = pd.read_csv(sortie / "ex5_resultats.csv")
agg = par_q.groupby("config").agg(precision=("precision", "mean"), recall=("recall", "mean"),
                                  mrr_recalcule=("rr", "mean"), n_questions=("qid", "nunique")).reset_index()
fusion = ex5.merge(agg, left_on="id", right_on="config")
assert (abs(fusion["recall@5"] - fusion["recall"]) < 1e-3).all(), "rappel différent de l'Ex5"
assert (abs(fusion["mrr"] - fusion["mrr_recalcule"]) < 1e-3).all(), "MRR différent de l'Ex5"
log.append(f"OK  recalcul des 12 configurations : cohérent avec ex5_resultats.csv ({int(agg.n_questions.iloc[0])} questions)")

metriques = fusion[["id", "chunking", "embedding", "precision@5", "recall@5", "mrr", "n_chunks"]]
metriques.round(3).to_csv(sortie / "ex6_metriques.csv", index=False)
temps = ex5[["id", "chunking", "embedding", "n_chunks", "t_embed_s", "t_index_s", "t_search_ms"]]
temps.to_csv(sortie / "ex6_temps.csv", index=False)
(sortie / "ex6_tests.txt").write_text("\n".join(log) + "\n", encoding="utf-8")

print("\n".join(log))
print("\nQualité :\n", metriques.round(3).to_string(index=False))
print("\nTemps :\n", temps.to_string(index=False))
print("\nTemps moyens par embedding :\n",
      temps.groupby("embedding")[["t_embed_s", "t_index_s", "t_search_ms"]].mean().round(3))
