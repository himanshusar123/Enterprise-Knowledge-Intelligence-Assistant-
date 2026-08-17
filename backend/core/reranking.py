import re
from typing import List, Dict, Any

class CrossEncoderReranker:
    """
    Reranks documents using a joint query-context relevance evaluator.
    Simulates a Cross-Encoder by examining fine-grained term positioning,
    consecutive word overlaps, and heading significance.
    """
    @classmethod
    def score_relevance(cls, query: str, content: str) -> float:
        """
        Computes a joint relevance score between query and document content.
        Looks at term density, token proximity, and structural highlights (headers).
        """
        query_lower = query.lower()
        content_lower = content.lower()
        
        # Clean words list
        query_words = re.findall(r'\b\w+\b', query_lower)
        if not query_words:
            return 0.0
            
        # 1. Exact Phrase Match
        phrase_score = 0.0
        if query_lower in content_lower:
            phrase_score = 0.4  # strong signal
            
        # 2. Token overlap and density
        matched_words = 0
        word_indices = []
        for word in query_words:
            if word in content_lower:
                matched_words += 1
                # Find all match indices for proximity check
                indices = [m.start() for m in re.finditer(re.escape(word), content_lower)]
                word_indices.extend(indices)
                
        overlap_ratio = matched_words / len(query_words)
        
        # 3. Header bonus: matches in Markdown headers (`#`, `##`)
        header_bonus = 0.0
        headers = re.findall(r'^\s*#+\s+(.*)$', content, re.MULTILINE)
        for h in headers:
            h_lower = h.lower()
            h_matches = sum(1 for w in query_words if w in h_lower)
            if h_matches > 0:
                header_bonus += 0.15 * (h_matches / len(query_words))
                
        # 4. Proximity / Cluster Score
        # If words in the query appear close to each other in the document, it's highly relevant.
        proximity_score = 0.0
        if len(word_indices) > 1:
            word_indices.sort()
            # Calculate average distance between consecutive matched positions
            gaps = [word_indices[i+1] - word_indices[i] for i in range(len(word_indices)-1)]
            avg_gap = sum(gaps) / len(gaps)
            # Smaller gap = higher proximity score (cap at 150 chars for close matches)
            if avg_gap < 150:
                proximity_score = 0.2 * (1.0 - (avg_gap / 150.0))
                
        # Aggregate scores
        raw_score = (overlap_ratio * 0.4) + phrase_score + proximity_score + header_bonus
        # Normalize and cap between 0.0 and 1.0
        final_score = min(max(raw_score, 0.05), 0.99)
        return round(final_score, 4)

    @classmethod
    def rerank(cls, query: str, documents: List[Dict[str, Any]], top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Reranks input documents based on joint relevance.
        Adds ranking change metadata to show position shifts.
        """
        scored_docs = []
        for index, doc in enumerate(documents, start=1):
            score = cls.score_relevance(query, doc["content"])
            doc_copy = doc.copy()
            doc_copy["rerank_score"] = score
            doc_copy["hybrid_rank"] = index  # track starting rank (from hybrid fusion)
            scored_docs.append(doc_copy)
            
        # Re-sort by cross-encoder score
        scored_docs.sort(key=lambda x: x["rerank_score"], reverse=True)
        
        # Calculate rank changes
        reranked_docs = []
        for index, doc in enumerate(scored_docs[:top_k], start=1):
            doc["rerank_rank"] = index
            rank_change = doc["hybrid_rank"] - index
            doc["rank_change"] = f"+{rank_change}" if rank_change > 0 else (str(rank_change) if rank_change < 0 else "0")
            reranked_docs.append(doc)
            
        return reranked_docs
