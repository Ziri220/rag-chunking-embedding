import json, collections
from src.loader import load_docs
from src.relevance import norm

full = collections.defaultdict(str)
for d in load_docs():
    full[d["doc_id"]] += "\n\n" + d["text"]

Q = json.load(open("questions/questions.json", encoding="utf-8"))
print(len(Q), "questions")
for q in Q:
    for i, e in enumerate(q["evidence"]):
        paras = norm(full[e["doc_id"]]).split("\n\n")
        counts = {k: sum(norm(k) in p for p in paras) for k in e["keywords"]}
        ok = "OK " if any(counts.values()) else "KO "
        print(ok, q["id"], e["doc_id"], counts)