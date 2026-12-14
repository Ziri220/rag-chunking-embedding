"""python scripts/run_ex2.py  ->  results/ex2_stats.csv et results/ex2_exemples.txt"""
import csv
import json
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))
from src.chunkers import EXPERIENCES, chunk_paragraphs, statistiques

docs = json.loads((RACINE / "data/processed/docs.json").read_text(encoding="utf-8"))
resultats = {nom: f(docs, taille, ov) for nom, (f, taille, ov) in EXPERIENCES.items()}
resultats["P1"] = chunk_paragraphs(docs, 1000)

(RACINE / "results").mkdir(exist_ok=True)
lignes = [{"experience": n, **statistiques(c)} for n, c in resultats.items()]
with open(RACINE / "results/ex2_stats.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=lignes[0])
    w.writeheader()
    w.writerows(lignes)

entete = "".join(f"{k:>10}" for k in lignes[0])
print(entete)
for l in lignes:
    print("".join(f"{v:>10}" for v in l.values()))

with open(RACINE / "results/ex2_exemples.txt", "w", encoding="utf-8") as f:
    for nom, chunks in resultats.items():
        f.write(f"\n########## {nom} ##########\n")
        for i in (1, len(chunks) // 2, len(chunks) - 2):
            f.write(f"\n--- {chunks[i]['chunk_id']} ({chunks[i]['source']})\n{chunks[i]['text']}\n")

print("\nTrois exemples (C3) :")
c3 = resultats["C3"]
for i in (1, len(c3) // 2, len(c3) - 2):
    print(f"\n--- {c3[i]['chunk_id']}\n{c3[i]['text'][:300]}")
