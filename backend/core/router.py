import re
from typing import List, Dict, Any

class QueryRouter:
    # Keyword categories for routing
    HR_KEYWORDS = [
        "policy", "remote", "hybrid", "wfh", "allowance", "stipend", "reimbursement", 
        "benefits", "pto", "vacation", "sick leave", "wellness", "insurance", "travel", 
        "expense", "hotel", "mileage", "learning", "stipend", "probation", "subsidy", "hr"
    ]
    
    IT_KEYWORDS = [
        "ticket", "vpn", "laptop", "license", "network", "latency", "access", "password", 
        "database", "monitor", "outlook", "email", "it-", "it support", "resolved", "pending", 
        "assignee", "error", "403", "hardware"
    ]
    
    OPS_KEYWORDS = [
        "product", "stock", "shipment", "warehouse", "location", "supplier", "inventory", 
        "prod-", "furniture", "electronics", "accessories", "shipped", "ordered", "stock level"
    ]

    @classmethod
    def route_query(cls, query: str) -> Dict[str, Any]:
        """
        Analyzes a user query and returns routing decisions, extracted keywords, 
        and identified entities (like ticket IDs or product codes).
        """
        query_lower = query.lower()
        
        # Extract specific entities using regex
        ticket_ids = re.findall(r'\bit-\d{3}\b', query_lower)
        product_ids = re.findall(r'\bprod-\d{3}\b', query_lower)
        policy_ids = re.findall(r'\bpolicy\s+\d{3}\b', query_lower)
        
        # Score query categories based on keyword presence
        hr_score = sum(1 for kw in cls.HR_KEYWORDS if kw in query_lower)
        it_score = sum(1 for kw in cls.IT_KEYWORDS if kw in query_lower)
        ops_score = sum(1 for kw in cls.OPS_KEYWORDS if kw in query_lower)
        
        # Adjust scores based on specific regex entities detected
        if policy_ids:
            hr_score += 5
        if ticket_ids:
            it_score += 5
        if product_ids:
            ops_score += 5
            
        selected_sources = []
        routing_reasons = []
        
        # Determine routing based on threshold scores
        if hr_score > 0:
            selected_sources.append("HR_DOCS")
            routing_reasons.append(f"HR keywords detected (score: {hr_score})")
        if it_score > 0:
            selected_sources.append("IT_TICKETS")
            routing_reasons.append(f"IT support keywords/entities detected (score: {it_score})")
        if ops_score > 0:
            selected_sources.append("OPERATIONAL_CSV")
            routing_reasons.append(f"Operational/product keywords/entities detected (score: {ops_score})")
            
        # Fallback if no keywords matched: route to all for safety
        if not selected_sources:
            selected_sources = ["HR_DOCS", "IT_TICKETS", "OPERATIONAL_CSV"]
            routing_reasons.append("No specific keywords matched. Routed to all sources for complete search.")
            
        # Extract search keywords (simple token filter)
        stop_words = {"what", "is", "the", "and", "are", "there", "any", "with", "my", "to", "for", "of", "in", "a", "an", "on"}
        tokens = re.findall(r'\b\w+\b', query_lower)
        search_keywords = [token for token in tokens if token not in stop_words and len(token) > 2]
        
        return {
            "query": query,
            "selected_sources": selected_sources,
            "routing_reasons": "; ".join(routing_reasons),
            "entities": {
                "ticket_ids": [t.upper() for t in ticket_ids],
                "product_ids": [p.upper() for p in product_ids],
                "policy_ids": [pl.upper() for pl in policy_ids]
            },
            "extracted_keywords": list(set(search_keywords))
        }
