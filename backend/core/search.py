import re
import math
import numpy as np
from typing import List, Dict, Any, Tuple

# Optional Gemini client
try:
    import google.generativeai as genai
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False

class BM25Retriever:
    """
    In-memory BM25Okapi implementation for sparse retrieval.
    """
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.documents = []
        self.corpus_size = 0
        self.avg_doc_len = 0.0
        self.doc_lens = []
        self.doc_freqs = {}
        self.idf = {}

    def fit(self, documents: List[Dict[str, Any]]):
        self.documents = documents
        self.corpus_size = len(documents)
        if self.corpus_size == 0:
            return
            
        self.doc_lens = []
        self.doc_freqs = {}
        
        # Tokenize corpus
        tokenized_corpus = []
        for doc in documents:
            tokens = self._tokenize(doc["content"])
            tokenized_corpus.append(tokens)
            self.doc_lens.append(len(tokens))
            
            # Record frequencies
            unique_tokens = set(tokens)
            for token in unique_tokens:
                self.doc_freqs[token] = self.doc_freqs.get(token, 0) + 1
                
        self.avg_doc_len = sum(self.doc_lens) / self.corpus_size
        
        # Calculate IDF
        for token, freq in self.doc_freqs.items():
            # Standard BM25 IDF
            self.idf[token] = math.log(1.0 + (self.corpus_size - freq + 0.5) / (freq + 0.5))

    def _tokenize(self, text: str) -> List[str]:
        return re.findall(r'\b\w+\b', text.lower())

    def search(self, query: str, top_k: int = 10) -> List[Tuple[Dict[str, Any], float]]:
        """
        Calculates BM25 score for the query against all fitted documents.
        """
        if not self.documents:
            return []
            
        query_tokens = self._tokenize(query)
        scores = []
        
        for idx, doc in enumerate(self.documents):
            doc_tokens = self._tokenize(doc["content"])
            doc_len = self.doc_lens[idx]
            
            # Precalculate term frequency in document
            tf = {}
            for token in doc_tokens:
                tf[token] = tf.get(token, 0) + 1
                
            score = 0.0
            for token in query_tokens:
                if token not in tf:
                    continue
                
                # BM25 formula components
                tf_val = tf[token]
                idf_val = self.idf.get(token, 0.0)
                numerator = tf_val * (self.k1 + 1.0)
                denominator = tf_val + self.k1 * (1.0 - self.b + self.b * (doc_len / self.avg_doc_len))
                
                score += idf_val * (numerator / denominator)
                
            scores.append((doc, score))
            
        # Sort by score descending
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]


class VectorStoreRetriever:
    """
    NumPy-based vector store for dense retrieval.
    Falls back to TF-IDF representations if no Gemini API Key is configured.
    """
    def __init__(self, api_key: str = None):
        self.documents = []
        self.embeddings = None
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY")
        self.use_gemini = False
        
        if self.api_key and GEMINI_AVAILABLE:
            try:
                genai.configure(api_key=self.api_key)
                # Test client
                _ = genai.get_model("models/text-embedding-004")
                self.use_gemini = True
                print("Dense retrieval configured with Gemini API Embeddings.")
            except Exception as e:
                print(f"Gemini API initialization failed. Falling back to local TF-IDF dense embeddings. Error: {e}")

    def fit(self, documents: List[Dict[str, Any]]):
        self.documents = documents
        if not documents:
            self.embeddings = None
            return
            
        if self.use_gemini:
            # Multi-document batch embedding request
            try:
                contents = [doc["content"] for doc in documents]
                # Embed in chunks of 100 to avoid limits
                all_vectors = []
                for i in range(0, len(contents), 100):
                    batch = contents[i:i+100]
                    result = genai.embed_content(
                        model="models/text-embedding-004",
                        content=batch,
                        task_type="retrieval_document"
                    )
                    all_vectors.extend(result["embedding"])
                self.embeddings = np.array(all_vectors)
                return
            except Exception as e:
                print(f"Failed to fetch Gemini Embeddings, fallback to TF-IDF: {e}")
                
        # TF-IDF Fallback Vectorizer
        self._build_tfidf_vectors(documents)

    def _build_tfidf_vectors(self, documents: List[Dict[str, Any]]):
        # Extract vocab
        vocab = set()
        tokenized_docs = []
        for doc in documents:
            tokens = re.findall(r'\b\w+\b', doc["content"].lower())
            tokenized_docs.append(tokens)
            vocab.update(tokens)
            
        self.vocab = list(vocab)
        self.vocab_index = {word: idx for idx, word in enumerate(self.vocab)}
        
        # Calculate IDF
        num_docs = len(documents)
        idf = np.zeros(len(self.vocab))
        for tokens in tokenized_docs:
            unique = set(tokens)
            for token in unique:
                idf[self.vocab_index[token]] += 1
        self.idf = np.log((num_docs + 1) / (idf + 1.0)) + 1.0 # smoothed idf
        
        # Create vectors
        vectors = []
        for tokens in tokenized_docs:
            vec = np.zeros(len(self.vocab))
            for token in tokens:
                vec[self.vocab_index[token]] += 1
            # Normalize vector
            vec = vec * self.idf
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec = vec / norm
            vectors.append(vec)
            
        self.embeddings = np.array(vectors)

    def _get_query_embedding(self, query: str) -> np.ndarray:
        if self.use_gemini:
            try:
                result = genai.embed_content(
                    model="models/text-embedding-004",
                    content=query,
                    task_type="retrieval_query"
                )
                return np.array(result["embedding"])
            except Exception as e:
                print(f"Failed to get Gemini embedding for query: {e}. Falling back to TF-IDF.")
                
        # TF-IDF Fallback
        tokens = re.findall(r'\b\w+\b', query.lower())
        vec = np.zeros(len(self.vocab))
        for token in tokens:
            if token in self.vocab_index:
                vec[self.vocab_index[token]] += 1
        vec = vec * self.idf
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        return vec

    def search(self, query: str, top_k: int = 10) -> List[Tuple[Dict[str, Any], float]]:
        if not self.documents or self.embeddings is None:
            return []
            
        q_vec = self._get_query_embedding(query)
        
        # Calculate cosine similarity
        if self.use_gemini:
            # L2 normalized cosine similarity
            dots = np.dot(self.embeddings, q_vec)
            norms = np.linalg.norm(self.embeddings, axis=1) * np.linalg.norm(q_vec)
            scores = np.divide(dots, norms, out=np.zeros_like(dots), where=norms!=0)
        else:
            # TF-IDF vectors are already normalized
            scores = np.dot(self.embeddings, q_vec)
            
        results = []
        for idx, score in enumerate(scores):
            results.append((self.documents[idx], float(score)))
            
        results.sort(key=lambda x: x[1], reverse=True)
        return results[:top_k]

import os # Ensure os is imported

class HybridSearchFusion:
    """
    Fuses sparse search (BM25) and dense search (Vector) results using Reciprocal Rank Fusion (RRF).
    """
    @staticmethod
    def reciprocal_rank_fusion(
        vector_results: List[Tuple[Dict[str, Any], float]], 
        bm25_results: List[Tuple[Dict[str, Any], float]], 
        rrf_constant: int = 60,
        top_k: int = 10
    ) -> List[Dict[str, Any]]:
        """
        RRF Formula: RRF(d) = sum_{m in M} 1 / (k + rank_m(d))
        """
        rrf_scores = {}
        doc_map = {}
        
        # Map IDs to doc reference
        def get_doc_id(doc):
            return doc.get("id") or doc.get("content")[:50]
            
        # Process Vector Results
        for rank, (doc, score) in enumerate(vector_results, start=1):
            doc_id = get_doc_id(doc)
            doc_map[doc_id] = doc
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + (1.0 / (rrf_constant + rank))
            # Keep trace of individual ranks/scores
            doc["vector_rank"] = rank
            doc["vector_score"] = round(score, 4)
            
        # Process BM25 Results
        for rank, (doc, score) in enumerate(bm25_results, start=1):
            doc_id = get_doc_id(doc)
            doc_map[doc_id] = doc
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + (1.0 / (rrf_constant + rank))
            doc["bm25_rank"] = rank
            doc["bm25_score"] = round(score, 4)
            
        # Compile and Sort fused results
        fused_results = []
        for doc_id, rrf_score in rrf_scores.items():
            doc = doc_map[doc_id].copy()
            doc["rrf_score"] = round(rrf_score, 6)
            
            # Fill missing ranks
            if "vector_rank" not in doc:
                doc["vector_rank"] = "-"
                doc["vector_score"] = 0.0
            if "bm25_rank" not in doc:
                doc["bm25_rank"] = "-"
                doc["bm25_score"] = 0.0
                
            fused_results.append(doc)
            
        fused_results.sort(key=lambda x: x["rrf_score"], reverse=True)
        return fused_results[:top_k]
