"""Exercice 8 : pipeline RAG complet (Top-3 -> prompt -> LLM -> réponse avec sources).

python scripts/run_ex8.py                 -> configs E11 et E01
python scripts/run_ex8.py --configs E11   -> une seule configuration
À lancer sur Colab (GPU T4). Écrit results/ex8_reponses.json, ex8_evaluation.csv, ex8_resume.csv
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))
from src.embedder import Embedder
from src.experiments import CHUNKING, EMB, config_id
from src.indexer import build_index, search
from src.llm import charger_llm, repondre
from src.loader import load_docs
from src.metrics import evaluate
from src.relevance import to_eval_ids

K = 3
ap = argparse.ArgumentParser()
ap.add_argument("--configs", default="E11,E01")
ap.add_argument("--limite", type=int, default=0, help="tester sur les N premières questions")
ap.add_argument("--device", default="cuda")
args = ap.parse_args()

docs = load_docs()
questions = json.loads((RACINE / "questions/questions.json").read_text(encoding="utf-8"))
if args.limite:
    questions = questions[:args.limite]
generer = charger_llm()
sortie = RACINE / "results"
sortie.mkdir(exist_ok=True)

toutes, lignes = [], []
for cid in args.configs.split(","):
    chunking = next(c for c in CHUNKING if config_id(c, "MiniLM")[1:] and any(config_id(c, e) == cid for e in EMB))
    modele = next(e for e in EMB if config_id(chunking, e) == cid)
    chunks = CHUNKING[chunking](docs)
    emb = Embedder(EMB[modele], device=args.device)
    vecteurs, _ = emb.encode_passages([c["text"] for c in chunks])
    index = build_index(vecteurs, chunks)
    print(f"== {cid} : {chunking} + {modele} ({len(chunks)} chunks)")

    for q in questions:
        def rechercher(question, k, q=q):
            qv, _ = emb.encode_queries([question])
            return search(index, qv[0], chunks, k)

        r = repondre(q["question"], rechercher, generer, k=K)
        recuperes = [c for c, _ in rechercher(q["question"], K)]
        ids, rel = to_eval_ids(recuperes, q)
        p, rec, rr = evaluate(ids, rel, K)          # Context Precision@3 / Context Recall@3
        r.update({"config": cid, "qid": q["id"], "categorie": q["category"],
                  "passages": [{"chunk_id": c["chunk_id"], "texte": c["text"]} for c in recuperes]})
        toutes.append(r)
        lignes.append({"config": cid, "qid": q["id"], "categorie": q["category"], "question": q["question"],
                       "context_precision@3": round(p, 3), "context_recall@3": round(rec, 3),
                       "reponse": r["reponse"].replace("\n", " "), "sources": " ; ".join(r["sources"]),
                       "correction(0-2)": "", "fidelite(0-2)": "", "invention(oui/non)": "", "concision(0-2)": ""})
        print(f"{cid} {q['id']} CP@3={p:.2f} CR@3={rec:.2f} | {r['reponse'][:90]!r}")
    del emb

(sortie / "ex8_reponses.json").write_text(json.dumps(toutes, ensure_ascii=False, indent=1), encoding="utf-8")
df = pd.DataFrame(lignes)
df.to_csv(sortie / "ex8_evaluation.csv", index=False, encoding="utf-8-sig")
resume = df.groupby("config")[["context_precision@3", "context_recall@3"]].mean().round(3)
resume["nb_sans_reponse"] = df[df.reponse.str.contains("Je ne sais pas")].groupby("config").size()
resume = resume.fillna(0)
resume.to_csv(sortie / "ex8_resume.csv")
print("\n", resume)
