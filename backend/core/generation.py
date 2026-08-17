import os
from typing import List, Dict, Any

# Optional Gemini client
try:
    import google.generativeai as genai
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False

class GroundedGenerator:
    """
    Generates grounded responses based on context passages.
    Utilizes Gemini API if key is available, else falls back to a structured, 
    rule-based grounding engine that extracts and builds a synthetic summary.
    """
    def __init__(self, api_key: str = None):
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY")
        self.use_gemini = False
        
        if self.api_key and GEMINI_AVAILABLE:
            try:
                genai.configure(api_key=self.api_key)
                self.model = genai.GenerativeModel("gemini-1.5-flash")
                self.use_gemini = True
                print("Response generator configured with Gemini API (gemini-1.5-flash).")
            except Exception as e:
                print(f"Gemini API initialization for generation failed: {e}")

    def generate_response(self, query: str, context_chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Creates a prompt containing the context chunks, requests the LLM to write 
        a grounded response, and tracks the exact citation mappings.
        """
        if not context_chunks:
            return {
                "answer": "No relevant context was found in the enterprise knowledge sources to answer this query.",
                "sources_used": [],
                "is_mock": True
            }

        # Build context prompt text
        context_str = ""
        sources_used = []
        
        for idx, doc in enumerate(context_chunks, start=1):
            source_info = f"[{idx}] Source: {doc['source']} ({doc['source_type']})"
            context_str += f"{source_info}\nContent: {doc['content']}\n\n"
            
            # Record source info for output mapping
            sources_used.append({
                "index": idx,
                "source": doc["source"],
                "source_type": doc["source_type"],
                "id": doc.get("id"),
                "snippet": doc["content"][:150] + "..."
            })
            
        if self.use_gemini:
            # Construct a rigorous prompt instructing the model to ground its answer and cite sources
            prompt = (
                "You are an Enterprise Knowledge Assistant. Answer the user query using ONLY the provided context blocks. "
                "For every fact or statement you make, you MUST cite the source index (e.g. [1], [2]) at the end of the sentence. "
                "Do not reference any information outside of the provided context. If the context does not contain enough information, "
                "answer based on what is available, and state what is missing.\n\n"
                f"Context Blocks:\n{context_str}\n"
                f"User Query: {query}\n\n"
                "Answer (be professional, clear, and ensure all claims have citation tags):"
            )
            
            try:
                response = self.model.generate_content(prompt)
                return {
                    "answer": response.text,
                    "sources_used": sources_used,
                    "is_mock": False
                }
            except Exception as e:
                print(f"Gemini generation failed, falling back to mock: {e}")
                
        # Mock/Synthetic Grounded Generator
        return self._generate_mock_response(query, context_chunks, sources_used)

    def _generate_mock_response(self, query: str, context_chunks: List[Dict[str, Any]], sources_used: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Generates a synthetic grounded response by parsing and extracting key facts 
        directly from the retrieved chunks.
        """
        answer_parts = []
        answer_parts.append("### Enterprise Knowledge Assistant (Simulated Grounded Response)\n")
        answer_parts.append("Based on the retrieved enterprise sources, here is what was found:\n")
        
        # Categorize facts by source type
        hr_policies = [c for c in context_chunks if c["source_type"] == "HR_Policy_Document"]
        it_tickets = [c for c in context_chunks if c["source_type"] == "IT_Tickets_Database"]
        ops_records = [c for c in context_chunks if c["source_type"] == "Operations_CSV"]
        
        # Helper to find index of a chunk in sources_used
        def get_cite_idx(doc_id):
            for item in sources_used:
                if item["id"] == doc_id:
                    return f"[{item['index']}]"
            return ""

        if hr_policies:
            answer_parts.append("\n**HR Policies & Guidelines:**")
            for doc in hr_policies:
                cite = get_cite_idx(doc["id"])
                # Extract sections or key sentences
                lines = doc["content"].split("\n")
                summary_lines = []
                for line in lines:
                    if line.startswith("## ") or "allowance" in line.lower() or "stipend" in line.lower() or "reimburse" in line.lower() or "pto" in line.lower() or "limit" in line.lower() or "model" in line.lower():
                        clean_line = line.replace("##", "").strip()
                        if clean_line:
                            summary_lines.append(f" - {clean_line} {cite}")
                if not summary_lines:
                    # Fallback first line of content
                    summary_lines.append(f" - {lines[0]} {cite}")
                answer_parts.extend(summary_lines[:3]) # Limit to 3 items per doc
                
        if it_tickets:
            answer_parts.append("\n**IT Support & Infrastructure Tickets:**")
            for doc in it_tickets:
                cite = get_cite_idx(doc["id"])
                content = doc["content"]
                # Parse standard ticket representation
                title_match = re.search(r"IT Ticket ([^:]+): (.*)", content)
                status_match = re.search(r"Status: ([^|]+) \| Priority: ([^|]+) \| Department: ([^\n]+)", content)
                assignee_match = re.search(r"Assigned to: ([^|]+) \|", content)
                
                if title_match and status_match:
                    t_id = title_match.group(1).strip()
                    title = title_match.group(2).strip()
                    status = status_match.group(1).strip()
                    priority = status_match.group(2).strip()
                    dept = status_match.group(3).strip()
                    assignee = assignee_match.group(1).strip() if assignee_match else "Unassigned"
                    
                    answer_parts.append(
                        f" - **Ticket {t_id}** (Dept: *{dept}*, Priority: *{priority}*, Status: *{status}*): "
                        f"\"{title}\" is currently assigned to {assignee}. {cite}"
                    )
                else:
                    answer_parts.append(f" - {doc['content'].split(chr(10))[0]} {cite}")
                    
        if ops_records:
            answer_parts.append("\n**Operations & Logistics Records:**")
            for doc in ops_records:
                cite = get_cite_idx(doc["id"])
                content = doc["content"]
                # Parse product record
                prod_match = re.search(r"Product Operational Record for (.*) \((.*)\):", content)
                stock_match = re.search(r"Inventory Stock Level: (\d+) units \| Pending Shipments: (\d+) units", content)
                loc_match = re.search(r"Warehouse Location: ([^|]+) \| Supplier: (.*)", content)
                
                if prod_match and stock_match:
                    name = prod_match.group(1).strip()
                    p_id = prod_match.group(2).strip()
                    stock = stock_match.group(1).strip()
                    pending = stock_match.group(2).strip()
                    loc = loc_match.group(1).strip() if loc_match else "Unknown"
                    
                    answer_parts.append(
                        f" - **Product {name}** ({p_id}): Current stock level is {stock} units, with "
                        f"{pending} pending shipments. Located in {loc}. {cite}"
                    )
                else:
                    answer_parts.append(f" - {doc['content'].split(chr(10))[0]} {cite}")
                    
        answer_parts.append("\n\n*Note: This response was generated synthetically by the fallback grounding engine using retrieved context because no valid Google Gemini API Key was found in the environment.*")
        
        return {
            "answer": "\n".join(answer_parts),
            "sources_used": sources_used,
            "is_mock": True
        }
