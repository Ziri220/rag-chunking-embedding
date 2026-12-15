import re, unicodedata

def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s.lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", s)

def to_eval_ids(chunks, q):
    """Retourne (retrieved_ids, relevant_ids) pour metrics.evaluate."""
    ev = q["evidence"]
    relevant = {f"{q['id']}#{i}" for i in range(len(ev))}
    ids = []
    for c in chunks:
        t, hit = norm(c["text"]), None
        for i, e in enumerate(ev):
            if c["doc_id"] == e["doc_id"] and any(norm(k) in t for k in e["keywords"]):
                hit = f"{q['id']}#{i}"
                break
        ids.append(hit or f"x:{c['chunk_id']}")   # non pertinent
    return ids, relevant
