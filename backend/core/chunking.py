import re
from typing import List, Dict, Any

class AdvancedChunker:
    @staticmethod
    def fixed_size_chunking(text: str, chunk_size: int = 400, chunk_overlap: int = 50) -> List[Dict[str, Any]]:
        """
        Splits text into fixed-size character windows with a specified overlap.
        """
        chunks = []
        if not text:
            return chunks
            
        start = 0
        chunk_idx = 0
        text_len = len(text)
        
        while start < text_len:
            end = min(start + chunk_size, text_len)
            chunk_text = text[start:end]
            
            chunks.append({
                "id": f"fixed_{chunk_idx}",
                "content": chunk_text,
                "start_char": start,
                "end_char": end,
                "metadata": {
                    "strategy": "Fixed-Size",
                    "chunk_index": chunk_idx,
                    "length": len(chunk_text)
                }
            })
            chunk_idx += 1
            if end >= text_len:
                break
            start += (chunk_size - chunk_overlap)
            
        return chunks

    @staticmethod
    def recursive_chunking(text: str, chunk_size: int = 400, chunk_overlap: int = 50, separators: List[str] = None) -> List[Dict[str, Any]]:
        """
        Splits text recursively using a list of separators to keep semantic structures (paragraphs, sentences) intact.
        """
        if separators is None:
            separators = ["\n\n", "\n", ". ", " ", ""]
            
        chunks = []
        chunk_idx = 0
        
        def _split_text(subtext: str, start_offset: int, current_seps: List[str]) -> List[Dict[str, Any]]:
            nonlocal chunk_idx
            if len(subtext) <= chunk_size or not current_seps:
                # Base case: text is small enough or we ran out of separators
                # Trim whitespace but adjust offsets accordingly
                trimmed = subtext.strip()
                diff_start = subtext.find(trimmed) if trimmed else 0
                actual_start = start_offset + (diff_start if diff_start != -1 else 0)
                actual_end = actual_start + len(trimmed)
                
                if trimmed:
                    chunks.append({
                        "id": f"recursive_{chunk_idx}",
                        "content": trimmed,
                        "start_char": actual_start,
                        "end_char": actual_end,
                        "metadata": {
                            "strategy": "Recursive",
                            "chunk_index": chunk_idx,
                            "length": len(trimmed)
                        }
                    })
                    chunk_idx += 1
                return
                
            separator = current_seps[0]
            remaining_seps = current_seps[1:]
            
            # Split by the current separator
            if separator == "":
                # Character fallback
                parts = [subtext[i:i+chunk_size] for i in range(0, len(subtext), chunk_size - chunk_overlap)]
                current_offset = start_offset
                for part in parts:
                    _split_text(part, current_offset, remaining_seps)
                    current_offset += (len(part) - chunk_overlap)
            else:
                parts = subtext.split(separator)
                current_offset = start_offset
                buffer = ""
                buffer_start = current_offset
                
                for i, part in enumerate(parts):
                    # Re-add separator except for the last part if not ended with it
                    part_with_sep = part + (separator if i < len(parts) - 1 else "")
                    
                    if len(buffer) + len(part_with_sep) > chunk_size:
                        # Flush current buffer
                        if buffer:
                            _split_text(buffer, buffer_start, remaining_seps)
                        
                        # Handle overlap
                        # Find where to start the next buffer to include overlap from the end of current buffer
                        if chunk_overlap > 0 and len(buffer) > chunk_overlap:
                            overlap_str = buffer[-chunk_overlap:]
                            # Simple approach: find first separator in overlap space or just take characters
                            overlap_index = len(buffer) - chunk_overlap
                            buffer = buffer[overlap_index:] + part_with_sep
                            buffer_start = buffer_start + overlap_index
                        else:
                            buffer = part_with_sep
                            buffer_start = current_offset
                    else:
                        if not buffer:
                            buffer_start = current_offset
                        buffer += part_with_sep
                        
                    current_offset += len(part_with_sep)
                    
                if buffer:
                    _split_text(buffer, buffer_start, remaining_seps)

        _split_text(text, 0, separators)
        return chunks

    @classmethod
    def parent_child_chunking(cls, text: str, parent_size: int = 1000, child_size: int = 200, overlap: int = 30) -> List[Dict[str, Any]]:
        """
        Creates large parent chunks and splits each parent chunk into smaller child chunks.
        The child chunks retain a reference to their parent chunk's ID.
        """
        parents = cls.recursive_chunking(text, chunk_size=parent_size, chunk_overlap=overlap)
        all_chunks = []
        child_global_idx = 0
        
        for parent in parents:
            parent_id = f"parent_{parent['id'].split('_')[1]}"
            parent_chunk = {
                "id": parent_id,
                "content": parent["content"],
                "start_char": parent["start_char"],
                "end_char": parent["end_char"],
                "metadata": {
                    "strategy": "Parent-Child (Parent)",
                    "length": len(parent["content"])
                }
            }
            # Add parent first
            all_chunks.append(parent_chunk)
            
            # Split parent text into child chunks
            children = cls.recursive_chunking(parent["content"], chunk_size=child_size, chunk_overlap=overlap)
            for child in children:
                child_id = f"child_{child_global_idx}"
                all_chunks.append({
                    "id": child_id,
                    "parent_id": parent_id,
                    "content": child["content"],
                    # Offsets relative to the absolute text
                    "start_char": parent["start_char"] + child["start_char"],
                    "end_char": parent["start_char"] + child["end_char"],
                    "metadata": {
                        "strategy": "Parent-Child (Child)",
                        "parent_id": parent_id,
                        "length": len(child["content"])
                    }
                })
                child_global_idx += 1
                
        return all_chunks

    @staticmethod
    def _calculate_cosine_similarity(text1: str, text2: str) -> float:
        """
        Calculates cosine similarity between two sentences based on word-level TF-IDF-like vectors.
        """
        words1 = re.findall(r'\w+', text1.lower())
        words2 = re.findall(r'\w+', text2.lower())
        
        if not words1 or not words2:
            return 0.0
            
        vocab = set(words1 + words2)
        
        # Calculate term frequencies
        tf1 = {word: words1.count(word) for word in vocab}
        tf2 = {word: words2.count(word) for word in vocab}
        
        dot_product = sum(tf1[word] * tf2[word] for word in vocab)
        magnitude1 = sum(tf1[word] ** 2 for word in vocab) ** 0.5
        magnitude2 = sum(tf2[word] ** 2 for word in vocab) ** 0.5
        
        if magnitude1 == 0 or magnitude2 == 0:
            return 0.0
            
        return dot_product / (magnitude1 * magnitude2)

    @classmethod
    def semantic_chunking(cls, text: str, similarity_threshold: float = 0.35, max_chunk_size: int = 600) -> List[Dict[str, Any]]:
        """
        Splits text at semantic boundaries by examining similarity between adjacent sentences.
        If similarity falls below a threshold, a chunk boundary is created.
        """
        # Split text into sentences using simple regex
        sentence_ends = re.compile(r'(?<!\w\.\w.)(?<![A-Z][a-z]\.)(?<=\.|\?)\s')
        sentences = [s.strip() for s in sentence_ends.split(text) if s.strip()]
        
        if not sentences:
            return []
            
        chunks = []
        current_chunk = []
        current_chunk_len = 0
        chunk_idx = 0
        start_char = 0
        
        # Track similarities for UI reporting
        similarities = []
        
        for i in range(len(sentences)):
            sentence = sentences[i]
            current_chunk.append(sentence)
            current_chunk_len += len(sentence) + 1 # +1 for space/punctuation
            
            # Check transition to next sentence
            if i < len(sentences) - 1:
                next_sentence = sentences[i + 1]
                similarity = cls._calculate_cosine_similarity(sentence, next_sentence)
                similarities.append(similarity)
                
                # Split condition: similarity drops below threshold or max size reached
                if similarity < similarity_threshold or current_chunk_len + len(next_sentence) > max_chunk_size:
                    chunk_text = " ".join(current_chunk)
                    end_char = start_char + len(chunk_text)
                    
                    chunks.append({
                        "id": f"semantic_{chunk_idx}",
                        "content": chunk_text,
                        "start_char": start_char,
                        "end_char": end_char,
                        "metadata": {
                            "strategy": "Semantic",
                            "chunk_index": chunk_idx,
                            "length": len(chunk_text),
                            "avg_similarity_score": round(sum(similarities[-len(current_chunk):]) / len(current_chunk), 3) if current_chunk else 1.0,
                            "split_reason": "Low Similarity" if similarity < similarity_threshold else "Max Size Limit"
                        }
                    })
                    
                    # Update parameters for next chunk
                    chunk_idx += 1
                    # Find start of next chunk in original text
                    start_char = text.find(next_sentence, end_char - 10)
                    if start_char == -1:
                        # Fallback
                        start_char = end_char
                    current_chunk = []
                    current_chunk_len = 0
                    
        # Flush last chunk
        if current_chunk:
            chunk_text = " ".join(current_chunk)
            end_char = start_char + len(chunk_text)
            chunks.append({
                "id": f"semantic_{chunk_idx}",
                "content": chunk_text,
                "start_char": start_char,
                "end_char": end_char,
                "metadata": {
                    "strategy": "Semantic",
                    "chunk_index": chunk_idx,
                    "length": len(chunk_text),
                    "avg_similarity_score": round(sum(similarities[-len(current_chunk):]) / len(current_chunk), 3) if similarities else 1.0,
                    "split_reason": "End of Text"
                }
            })
            
        return chunks
