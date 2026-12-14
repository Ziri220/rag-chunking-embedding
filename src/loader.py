import json, re, sys, unicodedata, pathlib

def clean_text(t: str, pdf: bool = False) -> str:
    t = unicodedata.normalize("NFC", t)
    t = t.replace("\u00a0", " ").replace("\u200b", "").replace("\ufeff", "")
    t = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", t)      # caractères de contrôle
    t = t.replace("\r\n", "\n").replace("\r", "\n")
    if pdf:
        t = re.sub(r"(\w)-\n(\w)", r"\1\2", t)               # césures: "sécu-\nrité"
        t = re.sub(r"(?<!\n)\n(?!\n)", " ", t)               # retours à la ligne de mise en page
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r" ?\n ?", "\n", t)
    t = re.sub(r"\n{3,}", "\n\n", t)                         # garde les paragraphes (\n\n)
    return t.strip()

def _doc_id(path: pathlib.Path) -> str:
    m = re.match(r"(doc\d+)", path.stem)
    return m.group(1) if m else path.stem

def load_corpus(raw_dir="data/raw", min_chars=20):
    docs = []
    for p in sorted(pathlib.Path(raw_dir).iterdir()):
        did = _doc_id(p)
        if p.suffix.lower() == ".txt":
            text = clean_text(p.read_text(encoding="utf-8", errors="ignore"))
            if len(text) >= min_chars:
                docs.append({"doc_id": did, "source": p.name, "page": None, "text": text})
        elif p.suffix.lower() == ".pdf":
            import pymupdf                                    # import local: pas requis si pas de PDF
            with pymupdf.open(p) as pdf:
                for i, page in enumerate(pdf, 1):
                    text = clean_text(page.get_text(), pdf=True)
                    if len(text) >= min_chars:
                        docs.append({"doc_id": did, "source": p.name, "page": i, "text": text})
    return docs

def save_docs(docs, path="data/processed/docs.json"):
    out = pathlib.Path(path); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(docs, ensure_ascii=False, indent=1), encoding="utf-8")

def load_docs(path="data/processed/docs.json"):
    return json.loads(pathlib.Path(path).read_text(encoding="utf-8"))

def inspect(docs, n=3, width=400):
    print(f"{len(docs)} documents/pages | {len({d['doc_id'] for d in docs})} fichiers")
    for d in docs[:n]:
        print(f"\n--- {d['doc_id']} | {d['source']} | page={d['page']} | {len(d['text'])} car.")
        print(d["text"][:width])

if __name__ == "__main__":
    docs = load_corpus()
    save_docs(docs)
    inspect(docs)