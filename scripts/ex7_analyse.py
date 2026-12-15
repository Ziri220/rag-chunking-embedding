import pandas as pd, matplotlib.pyplot as plt, pathlib

R = pathlib.Path("results")
df = pd.read_csv(R / "ex5_resultats.csv")
dfq = pd.read_csv(R / "ex5_par_question.csv")

# --- 9.1 Comparaison chunking (embedding fixé) ---
EMB_FIXE = "MiniLM"
t1 = (df[df.embedding == EMB_FIXE]
      [["chunking", "precision@5", "recall@5", "mrr", "n_chunks"]]
      .rename(columns={"chunking": "Chunking", "precision@5": "Precision@5",
                       "recall@5": "Recall@5", "mrr": "MRR", "n_chunks": "Nb. chunks"}))
t1.to_csv(R / "ex7_table_chunking.csv", index=False)
print(f"\nTable 9.1 (embedding = {EMB_FIXE})\n", t1.round(3).to_string(index=False))

# --- 9.2 Comparaison embeddings (chunking fixé = meilleur Recall@5 en moyenne) ---
CH_FIXE = df.groupby("chunking")["recall@5"].mean().idxmax()
t2 = (df[df.chunking == CH_FIXE]
      [["embedding", "precision@5", "recall@5", "mrr", "t_search_ms"]]
      .rename(columns={"embedding": "Embedding", "precision@5": "Precision@5",
                       "recall@5": "Recall@5", "mrr": "MRR", "t_search_ms": "Temps moyen (ms)"}))
t2.to_csv(R / "ex7_table_embedding.csv", index=False)
print(f"\nTable 9.2 (chunking = {CH_FIXE})\n", t2.round(3).to_string(index=False))

# --- Graphe 1 : Recall@5 par chunking (par embedding) ---
p = df.pivot(index="chunking", columns="embedding", values="recall@5")
p.plot(kind="bar", figsize=(8, 4.5), title="Recall@5 par technique de chunking")
plt.ylabel("Recall@5"); plt.xticks(rotation=0); plt.tight_layout()
plt.savefig(R / "ex7_recall_chunking.png", dpi=150); plt.close()

# --- Graphe 2 : Recall@5 par embedding (par chunking) ---
p = df.pivot(index="embedding", columns="chunking", values="recall@5")
p.plot(kind="bar", figsize=(8, 4.5), title="Recall@5 par modèle d'embedding")
plt.ylabel("Recall@5"); plt.xticks(rotation=0); plt.tight_layout()
plt.savefig(R / "ex7_recall_embedding.png", dpi=150); plt.close()

# --- Graphe 3 : qualité vs temps ---
fig, ax = plt.subplots(figsize=(7, 5))
for emb, g in df.groupby("embedding"):
    ax.scatter(g["t_search_ms"], g["recall@5"], s=80, label=emb)
    for _, r in g.iterrows():
        ax.annotate(r["id"], (r["t_search_ms"], r["recall@5"]), fontsize=8,
                    xytext=(4, 4), textcoords="offset points")
ax.set_xlabel("Temps moyen de recherche (ms)"); ax.set_ylabel("Recall@5")
ax.set_title("Qualité vs temps"); ax.legend(); plt.tight_layout()
plt.savefig(R / "ex7_qualite_vs_temps.png", dpi=150); plt.close()

# --- Bonus : Recall par catégorie de question ---
cat = dfq.pivot_table(index="category", columns="config", values="recall", aggfunc="mean")
cat.round(3).to_csv(R / "ex7_recall_par_categorie.csv")
print("\nRecall par catégorie (moyenne par config)\n", cat.round(2).to_string())