"""Exercice 2 : quatre stratégies de chunking.

Chaque fonction prend la liste des documents de docs.json et retourne des chunks
{chunk_id, doc_id, source, page, text}.
"""
import re

TITRE = re.compile(r"^=+ .* =+$")


def _fenetres(spans, taille, overlap):
    """Regroupe des unités (début, fin) par 'taille', avec 'overlap' unités communes."""
    if not 0 <= overlap < taille:
        raise ValueError("il faut 0 <= overlap < taille")
    res, i = [], 0
    while i < len(spans):
        groupe = spans[i:i + taille]
        res.append((groupe[0][0], groupe[-1][1]))
        if i + taille >= len(spans):
            break
        i += taille - overlap
    return res


def _chunks(docs, decouper):
    res = []
    for d in docs:
        textes = [t.strip() for t in decouper(d["text"]) if t.strip()]
        for i, t in enumerate(textes):
            res.append({"chunk_id": f"{d['doc_id']}_p{d.get('page')}_c{i:04d}",
                        "doc_id": d["doc_id"], "source": d["source"],
                        "page": d.get("page"), "text": t})
    return res


def _spans_phrases(texte):
    # Une phrase finit par . ! ? … ou par un retour à la ligne (titres, listes)
    return [m.span() for m in re.finditer(r"\S[^\n]*?(?:[.!?…](?=\s|$)|(?=\n)|$)", texte)]


def chunk_chars(docs, size=500, overlap=100):
    def f(t):
        return [t[a:b] for a, b in _fenetres([(i, i + 1) for i in range(len(t))], size, overlap)]
    return _chunks(docs, f)


def chunk_words(docs, size=100, overlap=20):
    def f(t):
        mots = [m.span() for m in re.finditer(r"\S+", t)]
        return [t[a:b] for a, b in _fenetres(mots, size, overlap)]
    return _chunks(docs, f)


def chunk_sentences(docs, size=5, overlap=1):
    def f(t):
        return [t[a:b] for a, b in _fenetres(_spans_phrases(t), size, overlap)]
    return _chunks(docs, f)


def _subdiviser(paragraphe, max_chars):
    """Paragraphe trop long : on coupe entre phrases, et entre mots si une phrase dépasse la limite."""
    unites = []
    for a, b in _spans_phrases(paragraphe):
        if b - a <= max_chars:
            unites.append(paragraphe[a:b])
        else:
            courant = ""
            for mot in paragraphe[a:b].split():
                if courant and len(courant) + 1 + len(mot) > max_chars:
                    unites.append(courant)
                    courant = mot
                else:
                    courant = f"{courant} {mot}".strip()
            unites.append(courant)
    res = []
    for u in unites:
        if res and len(res[-1]) + 1 + len(u) <= max_chars:
            res[-1] += " " + u
        else:
            res.append(u)
    return res


def chunk_paragraphs(docs, max_chars=1000):
    """Regroupe les paragraphes (lignes) jusqu'à max_chars. Un titre reste avec le texte qui suit."""
    def f(t):
        unites, titres = [], []
        for ligne in (l.strip() for l in t.split("\n")):
            if not ligne:
                continue
            if TITRE.match(ligne):
                titres.append(ligne)
                continue
            bloc = "\n".join(titres + [ligne])
            titres = []
            unites += [bloc] if len(bloc) <= max_chars else _subdiviser(bloc, max_chars)
        unites += titres
        res = []
        for u in unites:
            if res and len(res[-1]) + 1 + len(u) <= max_chars:
                res[-1] += "\n" + u
            else:
                res.append(u)
        return res
    return _chunks(docs, f)


EXPERIENCES = {
    "C1": (chunk_chars, 200, 0), "C2": (chunk_chars, 500, 0),
    "C3": (chunk_chars, 500, 100), "C4": (chunk_chars, 1000, 200),
    "W1": (chunk_words, 50, 0), "W2": (chunk_words, 100, 0),
    "W3": (chunk_words, 100, 20), "W4": (chunk_words, 200, 40),
    "S1": (chunk_sentences, 3, 0), "S2": (chunk_sentences, 5, 0),
    "S3": (chunk_sentences, 5, 1), "S4": (chunk_sentences, 8, 2),
}


def statistiques(chunks):
    car = [len(c["text"]) for c in chunks]
    mots = [len(c["text"].split()) for c in chunks]
    return {"nb": len(chunks),
            "car_moy": round(sum(car) / len(car)), "car_min": min(car), "car_max": max(car),
            "mots_moy": round(sum(mots) / len(mots)), "mots_min": min(mots), "mots_max": max(mots)}
