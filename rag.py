"""
utils/rag.py

Retrieval-Augmented Generation (RAG) for CyberMind.

Instead of relying solely on what the model memorized during training,
RAG retrieves the most relevant Q&A pairs from your collected dataset
and injects them into the prompt as context.

This dramatically improves:
  - Factual accuracy on specific CVEs and techniques
  - Up-to-date answers (just add new data, no retraining needed)
  - Grounding (model cites what it was given)

Architecture:
  1. At startup: embed all collected Q&A pairs using a small sentence encoder
  2. At query time: embed the user question, find top-K nearest neighbors
  3. Insert those K examples into the prompt before the user's question
  4. The LM generates an answer conditioned on both the context and question

Two retrieval modes:
  - "bm25"   : fast keyword-based search (no extra dependencies)
  - "dense"  : semantic embedding search (needs sentence-transformers)
"""

import os
import json
import math
import logging
import numpy as np
from typing import Optional
from collections import defaultdict, Counter

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────
# BM25 RETRIEVER (no dependencies beyond stdlib)
# ─────────────────────────────────────────────────────────────

class BM25Retriever:
    """
    BM25 (Best Match 25) retrieval — the standard IR baseline.

    Better than simple TF-IDF because it:
      - Saturates term frequency (a word appearing 100x isn't 100x better than 10x)
      - Normalises by document length (avoids bias toward long documents)

    Parameters k1, b are standard BM25 defaults.
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.corpus: list[dict] = []
        self.tf: list[Counter] = []
        self.df: Counter = Counter()
        self.idf: dict = {}
        self.avgdl: float = 0.0
        self._built = False

    def _tokenize(self, text: str) -> list[str]:
        """Simple whitespace + lowercase tokenizer."""
        return [w.lower() for w in text.split() if len(w) > 2]

    def index(self, documents: list[dict]):
        """
        Build BM25 index over a list of dicts with 'instruction' and 'output' keys.
        Call once at startup.
        """
        self.corpus = documents
        self.tf = []
        self.df = Counter()

        for doc in documents:
            text = doc.get("instruction", "") + " " + doc.get("output", "")
            tokens = self._tokenize(text)
            tf = Counter(tokens)
            self.tf.append(tf)
            for term in set(tokens):
                self.df[term] += 1

        # Compute IDF for each term
        N = len(documents)
        for term, df in self.df.items():
            self.idf[term] = math.log((N - df + 0.5) / (df + 0.5) + 1)

        self.avgdl = sum(sum(tf.values()) for tf in self.tf) / max(len(self.tf), 1)
        self._built = True
        logger.info(f"BM25: indexed {N:,} documents, {len(self.df):,} unique terms")

    def retrieve(self, query: str, top_k: int = 3) -> list[dict]:
        """Return top-k most relevant documents for a query."""
        if not self._built:
            return []

        query_tokens = self._tokenize(query)
        scores = np.zeros(len(self.corpus))

        for token in query_tokens:
            if token not in self.idf:
                continue
            idf = self.idf[token]
            for i, tf in enumerate(self.tf):
                f = tf.get(token, 0)
                dl = sum(tf.values())
                dl_ratio = dl / self.avgdl
                numerator = f * (self.k1 + 1)
                denominator = f + self.k1 * (1 - self.b + self.b * dl_ratio)
                scores[i] += idf * (numerator / denominator)

        top_indices = np.argsort(scores)[::-1][:top_k]
        return [
            {**self.corpus[i], "_score": float(scores[i])}
            for i in top_indices
            if scores[i] > 0
        ]


# ─────────────────────────────────────────────────────────────
# DENSE RETRIEVER (semantic search)
# ─────────────────────────────────────────────────────────────

class DenseRetriever:
    """
    Dense retrieval using sentence embeddings.
    Requires: pip install sentence-transformers

    Uses cosine similarity between query and document embeddings.
    Embeddings are computed once and cached to disk.
    """

    DEFAULT_MODEL = "all-MiniLM-L6-v2"  # Fast, good quality, 22M params

    def __init__(self, model_name: str = DEFAULT_MODEL, cache_dir: str = ".cache"):
        self.model_name = model_name
        self.cache_dir = cache_dir
        self.model = None
        self.corpus: list[dict] = []
        self.embeddings: Optional[np.ndarray] = None
        self._built = False

    def _load_model(self):
        try:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(self.model_name, cache_folder=self.cache_dir)
            logger.info(f"Loaded embedding model: {self.model_name}")
        except ImportError:
            raise ImportError(
                "Dense retrieval requires sentence-transformers:\n"
                "  pip install sentence-transformers"
            )

    def index(self, documents: list[dict], batch_size: int = 256):
        """Embed all documents and build index. Caches to disk."""
        cache_path = os.path.join(self.cache_dir, "rag_embeddings.npy")
        corpus_path = os.path.join(self.cache_dir, "rag_corpus.jsonl")

        if os.path.exists(cache_path) and os.path.exists(corpus_path):
            logger.info("Loading cached embeddings...")
            self.embeddings = np.load(cache_path)
            with open(corpus_path) as f:
                self.corpus = [json.loads(l) for l in f]
            self._built = True
            logger.info(f"Dense retriever: {len(self.corpus):,} documents loaded from cache")
            return

        if self.model is None:
            self._load_model()

        self.corpus = documents
        texts = [
            d.get("instruction", "") + " " + d.get("output", "")[:200]
            for d in documents
        ]

        logger.info(f"Embedding {len(texts):,} documents...")
        self.embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True,  # L2-normalize for cosine via dot product
        )

        # Save to cache
        os.makedirs(self.cache_dir, exist_ok=True)
        np.save(cache_path, self.embeddings)
        with open(corpus_path, "w") as f:
            for doc in self.corpus:
                f.write(json.dumps(doc) + "\n")

        self._built = True
        logger.info(f"Dense retriever: indexed {len(texts):,} documents")

    def retrieve(self, query: str, top_k: int = 3) -> list[dict]:
        """Return top-k semantically similar documents."""
        if not self._built or self.model is None:
            return []

        query_emb = self.model.encode(
            [query], convert_to_numpy=True, normalize_embeddings=True
        )
        # Dot product of normalized vectors = cosine similarity
        scores = (self.embeddings @ query_emb.T).squeeze()
        top_indices = np.argsort(scores)[::-1][:top_k]

        return [
            {**self.corpus[i], "_score": float(scores[i])}
            for i in top_indices
        ]


# ─────────────────────────────────────────────────────────────
# RAG PIPELINE
# ─────────────────────────────────────────────────────────────

class RAGPipeline:
    """
    Full RAG pipeline: index documents, retrieve context, format prompt.

    Usage:
        rag = RAGPipeline(mode="bm25")
        rag.build_index("data/raw")
        augmented_prompt = rag.augment_prompt("How does Kerberoasting work?")
        # Pass augmented_prompt to your LM instead of the raw question
    """

    CONTEXT_TEMPLATE = (
        "### Relevant Context:\n"
        "{context}\n\n"
    )

    def __init__(
        self,
        mode: str = "bm25",        # "bm25" or "dense"
        top_k: int = 2,             # Number of context examples to retrieve
        max_context_chars: int = 800,  # Max chars per retrieved example
        cache_dir: str = ".cache",
    ):
        self.mode = mode
        self.top_k = top_k
        self.max_context_chars = max_context_chars

        if mode == "dense":
            self.retriever = DenseRetriever(cache_dir=cache_dir)
        else:
            self.retriever = BM25Retriever()

        self._indexed = False

    def build_index(self, data_dir: str):
        """Load all instruction JSONL files and build the retrieval index."""
        documents = []
        for fname in ["synthetic_instruction.jsonl", "mitre_instruction.jsonl",
                      "nvd_instruction.jsonl", "se_instruction.jsonl"]:
            path = os.path.join(data_dir, fname)
            if not os.path.exists(path):
                continue
            with open(path) as f:
                for line in f:
                    try:
                        documents.append(json.loads(line.strip()))
                    except Exception:
                        pass

        if not documents:
            logger.warning("No documents found for RAG index. Run data collection first.")
            return

        logger.info(f"Building {self.mode} index over {len(documents):,} documents...")
        self.retriever.index(documents)
        self._indexed = True

    def retrieve(self, query: str) -> list[dict]:
        """Retrieve relevant documents for a query."""
        if not self._indexed:
            return []
        return self.retriever.retrieve(query, top_k=self.top_k)

    def format_context(self, retrieved: list[dict]) -> str:
        """Format retrieved documents into a context string."""
        if not retrieved:
            return ""

        parts = []
        for i, doc in enumerate(retrieved, 1):
            answer = doc.get("output", "")
            if len(answer) > self.max_context_chars:
                answer = answer[:self.max_context_chars].rsplit(". ", 1)[0] + "."
            source = doc.get("source", "")
            parts.append(f"[{i}] {answer}")

        return self.CONTEXT_TEMPLATE.format(context="\n\n".join(parts))

    def augment_prompt(
        self,
        question: str,
        system_prompt: str = "",
        include_context: bool = True,
    ) -> str:
        """
        Build a RAG-augmented prompt.

        Without RAG:
            ### System: ...
            ### Question: How does Kerberoasting work?
            ### Answer:

        With RAG:
            ### System: ...
            ### Relevant Context:
            [1] Kerberoasting is an attack where...
            [2] Mitigations include gMSA accounts...
            ### Question: How does Kerberoasting work?
            ### Answer:
        """
        context_str = ""
        if include_context:
            retrieved = self.retrieve(question)
            context_str = self.format_context(retrieved)

        prompt_parts = []
        if system_prompt:
            prompt_parts.append(f"### System:\n{system_prompt}\n")
        if context_str:
            prompt_parts.append(context_str)
        prompt_parts.append(f"### Question:\n{question}\n\n### Answer:\n")

        return "\n".join(prompt_parts)

    def get_index_size(self) -> int:
        """Return number of indexed documents."""
        if isinstance(self.retriever, BM25Retriever):
            return len(self.retriever.corpus)
        elif isinstance(self.retriever, DenseRetriever):
            return len(self.retriever.corpus)
        return 0
