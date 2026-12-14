"""python scripts/run_ex4.py         -> test rapide avec MiniLM
python scripts/run_ex4.py --tous  -> les 12 configurations chunking-embedding
"""
import json
import sys
from pathlib import Path

from sentence_transformers import SentenceTransformer

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))
from src.chunkers import chunk_chars, chunk_paragraphs, chunk_sentences, chunk_words
from src.indexer import afficher, build_index, search


class Copie:
    """Écrit à la fois dans le terminal et dans un fichier."""
    def __init__(self, *sorties):
        self.sorties = sorties

    def write(self, texte):
        for s in self.sorties:
            s.write(texte)

    def flush(self):
        for s in self.sorties:
            s.flush()


(RACINE / "results").mkdir(exist_ok=True)
fichier = open(RACINE / "results/ex4_recherche.txt", "w", encoding="utf-8")
sys.stdout = Copie(sys.__stdout__, fichier)

# nom : (identifiant, préfixe des requêtes, préfixe des passages)
MODELES = {"MiniLM": ("sentence-transformers/all-MiniLM-L6-v2", "", "")}
if "--tous" in sys.argv:
    MODELES["Multilingual-E5"] = ("intfloat/multilingual-e5-base", "query: ", "passage: ")
    MODELES["BGE-M3"] = ("BAAI/bge-m3", "", "")

# Questions provisoires, en attendant le jeu de questions commun
QUESTIONS = ["Qu'est-ce qu'un pare-feu ?",
             "Comment fonctionne une injection SQL ?",
             "Qu'est-ce qu'un rançongiciel ?"]

docs = json.loads((RACINE / "data/processed/docs.json").read_text(encoding="utf-8"))
CHUNKS = {"Caractères": chunk_chars(docs, 500, 100), "Mots": chunk_words(docs, 100, 20),
          "Phrases": chunk_sentences(docs, 5, 1), "Paragraphes": chunk_paragraphs(docs, 1000)}

for nom, (identifiant, pre_q, pre_p) in MODELES.items():
    modele = SentenceTransformer(identifiant)
    for technique, chunks in CHUNKS.items():
        vecteurs = modele.encode([pre_p + c["text"] for c in chunks], show_progress_bar=True)
        index = build_index(vecteurs, chunks)
        print(f"\n=== {technique} + {nom} : {index.ntotal} vecteurs indexés pour {len(chunks)} chunks ===")
        if technique == "Paragraphes":  # affichage du Top-5 pour une technique par modèle
            for q in QUESTIONS:
                print(f"\nQuestion : {q}")
                afficher(search(index, modele.encode([pre_q + q]), chunks, k=5))