import re
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def tokenize(text):
    return re.findall(r"[a-zA-ZÀ-ÿ0-9]+", str(text).lower())

class BM25Index:
    """Implementasi BM25 ringkas tanpa dependensi eksternal tambahan."""
    def __init__(self, corpus_tokens, k1=1.5, b=0.75):
        self.corpus = corpus_tokens
        self.k1, self.b = k1, b
        self.doc_len = np.array([len(x) for x in corpus_tokens], dtype=float)
        self.avgdl = float(self.doc_len.mean()) if len(self.doc_len) else 0.0
        self.n_docs = len(corpus_tokens)
        self.df = {}
        for tokens in corpus_tokens:
            for term in set(tokens):
                self.df[term] = self.df.get(term, 0) + 1
        self.tf = []
        for tokens in corpus_tokens:
            counts = {}
            for term in tokens:
                counts[term] = counts.get(term, 0) + 1
            self.tf.append(counts)

    def get_scores(self, query_tokens):
        scores = np.zeros(self.n_docs, dtype=float)
        if not self.n_docs or self.avgdl == 0:
            return scores
        for term in query_tokens:
            df = self.df.get(term, 0)
            if not df:
                continue
            idf = np.log(1 + (self.n_docs - df + 0.5) / (df + 0.5))
            for i, counts in enumerate(self.tf):
                freq = counts.get(term, 0)
                if not freq:
                    continue
                denom = freq + self.k1 * (1 - self.b + self.b * self.doc_len[i] / self.avgdl)
                scores[i] += idf * (freq * (self.k1 + 1)) / denom
        return scores

class RetrievalEngine:
    """Lexical + dense retrieval. E5 model is loaded lazily when requested."""
    def __init__(self, df, embedding_model="intfloat/multilingual-e5-small"):
        self.df = df.reset_index(drop=True).copy()
        self.texts = (self.df["title"].fillna("") + ". " + self.df["content"].fillna("")).tolist()
        self.tokens = [tokenize(t) for t in self.texts]
        self.bm25 = BM25Index(self.tokens)
        self.tfidf = TfidfVectorizer(ngram_range=(1,2), min_df=1, max_features=100000)
        self.tfidf_matrix = self.tfidf.fit_transform(self.texts)
        self.embedding_model_name = embedding_model
        self._model = None
        self._embeddings = None

    def _load_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.embedding_model_name)
        return self._model

    def build_embeddings(self, batch_size=32):
        model = self._load_model()
        passages = ["passage: " + t for t in self.texts]
        self._embeddings = model.encode(
            passages, batch_size=batch_size, normalize_embeddings=True,
            show_progress_bar=True
        )
        return self._embeddings

    def search(self, query, method="Hybrid RRF", top_k=10, category="Semua", rrf_k=60):
        if not str(query).strip():
            return pd.DataFrame()
        candidate = self.df.copy()
        allowed = np.ones(len(self.df), dtype=bool)
        if category != "Semua" and "kategori" in self.df:
            allowed = self.df["kategori"].astype(str).str.lower().eq(category.lower()).to_numpy()
        if not allowed.any():
            return pd.DataFrame()

        q_tokens = tokenize(query)
        bm_scores = np.asarray(self.bm25.get_scores(q_tokens), dtype=float)
        tf_scores = cosine_similarity(self.tfidf.transform([query]), self.tfidf_matrix).ravel()

        if method == "BM25":
            scores = bm_scores
        elif method == "TF-IDF":
            scores = tf_scores
        else:
            sem_scores = self.semantic_scores(query)
            if method == "Semantic Search":
                scores = sem_scores
            else:
                # Reciprocal Rank Fusion uses ranks, not raw incomparable scores.
                bm_rank = np.empty(len(bm_scores), dtype=int)
                sem_rank = np.empty(len(sem_scores), dtype=int)
                bm_rank[np.argsort(-bm_scores)] = np.arange(1, len(bm_scores)+1)
                sem_rank[np.argsort(-sem_scores)] = np.arange(1, len(sem_scores)+1)
                scores = 1/(rrf_k + bm_rank) + 1/(rrf_k + sem_rank)

        idx = np.where(allowed)[0]
        idx = idx[np.argsort(-scores[idx])[:int(top_k)]]
        result = candidate.iloc[idx].copy()
        result["score"] = scores[idx]
        result["method"] = method
        result["snippet"] = result["content"].fillna("").str.slice(0, 360)
        return result.sort_values("score", ascending=False).reset_index(drop=True)

    def semantic_scores(self, query):
        if self._embeddings is None:
            self.build_embeddings()
        model = self._load_model()
        q = model.encode(["query: " + query], normalize_embeddings=True)
        return np.asarray(self._embeddings @ q[0], dtype=float)

def load_dataset(path):
    df = pd.read_csv(path)
    required = {"doc_id", "title", "url", "content", "crawl_date", "kategori"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Kolom wajib tidak ditemukan: {sorted(missing)}")
    df = df.dropna(subset=["doc_id", "title", "url", "content"]).copy()
    df["kategori"] = df["kategori"].astype(str).str.lower().str.strip()
    return df
