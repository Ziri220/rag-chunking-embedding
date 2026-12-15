"""Exercice 8 : question -> Top-3 -> prompt -> LLM -> réponse avec sources."""

MODELE = "Qwen/Qwen2.5-1.5B-Instruct"  # petit modèle libre et multilingue ; GPU conseillé

CONSIGNE = ("Tu réponds en français, de façon concise, uniquement à partir du contexte. "
            "Cite les passages utilisés sous la forme [1], [2]. Si la réponse n'est pas "
            "dans le contexte, réponds : « Je ne sais pas d'après les documents. »")


def construire_messages(question, resultats):
    contexte = "\n\n".join(f"[{i}] (source : {c['source']})\n{c['text']}"
                           for i, (c, _) in enumerate(resultats, 1))
    return [{"role": "system", "content": CONSIGNE},
            {"role": "user", "content": f"Contexte :\n{contexte}\n\nQuestion : {question}"}]


def charger_llm(modele=MODELE):
    from transformers import pipeline
    generateur = pipeline("text-generation", model=modele, device_map="auto")

    def generer(messages):
        sortie = generateur(messages, max_new_tokens=300, do_sample=False, return_full_text=False)
        return sortie[0]["generated_text"].strip()
    return generer


def repondre(question, rechercher, generer, k=3):
    """rechercher(question, k) -> [(chunk, score)] ; generer(messages) -> str"""
    resultats = rechercher(question, k)
    return {"question": question,
            "reponse": generer(construire_messages(question, resultats)),
            "sources": [f"[{i}] {c['source']} (score {s:.3f})"
                        for i, (c, s) in enumerate(resultats, 1)]}
