import time
import numpy as np

MODELS = {
    "minilm": "sentence-transformers/all-MiniLM-L6-v2",
    "e5": "intfloat/multilingual-e5-base",
    "bge-m3": "BAAI/bge-m3",
}
PREFIXES = {  # E5 exige des préfixes ; les autres aucun
    "minilm": ("", ""),
    "e5": ("passage: ", "query: "),
    "bge-m3": ("", ""),
}

class Embedder:
    def __init__(self, key, device="cuda", fp16=True, max_seq_length=512):
        from sentence_transformers import SentenceTransformer
        self.key = key
        self.model = SentenceTransformer(MODELS[key], device=device)
        self.model.max_seq_length = max_seq_length
        if fp16 and device == "cuda":
            self.model.half()
        self.p_pref, self.q_pref = PREFIXES[key]
        self.dim = self.model.get_sentence_embedding_dimension()

    def _encode(self, texts, prefix, batch_size=32):
        t0 = time.perf_counter()
        v = self.model.encode([prefix + t for t in texts], batch_size=batch_size,
                              normalize_embeddings=True, show_progress_bar=False,
                              convert_to_numpy=True)
        return v.astype("float32"), time.perf_counter() - t0

    def encode_passages(self, texts, batch_size=32):
        return self._encode(texts, self.p_pref, batch_size)   # (vecteurs, secondes)

    def encode_queries(self, texts, batch_size=32):
        return self._encode(texts, self.q_pref, batch_size)

def cosine(a, b):
    return float(np.dot(a, b))   # vecteurs déjà normalisés L2