import json, time, pathlib
import numpy as np, pandas as pd, torch
from src.loader import load_docs
from src import chunkers
from src.embedder import Embedder
from src.indexer import build_index, search
from src.metrics import evaluate
from src.relevance import to_eval_ids

CACHE = pathlib.Path("cache"); CACHE.mkdir(exist_ok=True)
CHUNKING = {
    "Character-based": lambda d: chunkers.chunk_chars(d, size=500, overlap=100),
    "Word-based": lambda d: chunkers.chunk_words(d, size=100, overlap=20),
    "Sentence-based": lambda d: chunkers.chunk_sentences(d, size=5, overlap=1),
    "Paragraph-based": lambda d: chunkers.chunk_paragraphs(d, max_chars=1000),
}
EMB = {"MiniLM": "minilm", "Multilingual-E5": "e5", "BGE-M3": "bge-m3"}

def config_id(c, e):
    return f"E{list(CHUNKING).index(c) * 3 + list(EMB).index(e) + 1:02d}"

def run(k=5, only=None, questions_path="questions/questions.json"):
    docs = load_docs()
    Q = json.load(open(questions_path, encoding="utf-8"))
    chunks_by = {n: f(docs) for n, f in CHUNKING.items()}
    rows, perq = [], []

    for ename, ekey in EMB.items():
        todo = [c for c in CHUNKING if only is None or config_id(c, ename) in only]
        if not todo:
            continue
        emb = Embedder(ekey)
        emb.encode_passages(["warm-up"] * 8)
        qv, t_q = emb.encode_queries([q["question"] for q in Q])

        for cname in todo:
            eid, chunks = config_id(cname, ename), chunks_by[cname]
            f_npy, f_t = CACHE / f"{eid}.npy", CACHE / f"{eid}.json"
            if f_npy.exists() and f_t.exists() and len(np.load(f_npy, mmap_mode="r")) == len(chunks):
                vecs, t_emb = np.load(f_npy), json.loads(f_t.read_text())["t_emb"]
            else:
                vecs, t_emb = emb.encode_passages([c["text"] for c in chunks])
                np.save(f_npy, vecs); f_t.write_text(json.dumps({"t_emb": t_emb}))

            t0 = time.perf_counter()
            index = build_index(vecs, chunks)
            t_idx = time.perf_counter() - t0

            P, R, RR, ts = [], [], [], []
            for q, qvec in zip(Q, qv):
                t0 = time.perf_counter()
                res = search(index, qvec, chunks, k)
                ts.append(time.perf_counter() - t0)
                got = [c for c, _ in res]
                ids, rel = to_eval_ids(got, q)
                p, r, rr = evaluate(ids, rel, k)
                P.append(p); R.append(r); RR.append(rr)
                perq.append({"config": eid, "qid": q["id"], "category": q["category"],
                             "precision": p, "recall": r, "rr": rr,
                             "retrieved": "|".join(c["chunk_id"] for c in got)})

            rows.append({"id": eid, "chunking": cname, "embedding": ename,
                         "n_chunks": len(chunks), "precision@5": np.mean(P),
                         "recall@5": np.mean(R), "mrr": np.mean(RR),
                         "t_embed_s": round(t_emb, 2), "t_index_s": round(t_idx, 4),
                         "t_search_ms": round((np.mean(ts) + t_q / len(Q)) * 1000, 2)})
            print(eid, cname, ename, "R@5=%.3f MRR=%.3f" % (np.mean(R), np.mean(RR)))
        del emb; torch.cuda.empty_cache()

    return pd.DataFrame(rows).round(4), pd.DataFrame(perq)