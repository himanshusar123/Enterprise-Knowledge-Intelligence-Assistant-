import os
import sqlite3
import pandas as pd
from typing import List, Dict, Any
from .chunking import AdvancedChunker

class HRRetriever:
    def __init__(self, policies_dir: str = "backend/data/hr_policies"):
        self.policies_dir = policies_dir

    def retrieve_all_documents(self, chunking_strategy: str = "Recursive") -> List[Dict[str, Any]]:
        """
        Reads all text policy files in the directory and chunks them based on selected strategy.
        """
        all_chunks = []
        if not os.path.exists(self.policies_dir):
            return all_chunks
            
        for filename in os.listdir(self.policies_dir):
            if filename.endswith(".txt"):
                file_path = os.path.join(self.policies_dir, filename)
                with open(file_path, "r", encoding="utf-8") as f:
                    content = f.read()
                
                # Apply selected chunking strategy
                if chunking_strategy == "Fixed-Size":
                    raw_chunks = AdvancedChunker.fixed_size_chunking(content, chunk_size=450, chunk_overlap=50)
                elif chunking_strategy == "Parent-Child":
                    # We will return the child chunks, which reference parent IDs
                    raw_chunks = AdvancedChunker.parent_child_chunking(content, parent_size=1000, child_size=250)
                elif chunking_strategy == "Semantic":
                    raw_chunks = AdvancedChunker.semantic_chunking(content, similarity_threshold=0.35)
                else: # Recursive (Default)
                    raw_chunks = AdvancedChunker.recursive_chunking(content, chunk_size=450, chunk_overlap=50)
                
                for chunk in raw_chunks:
                    # Append source metadata
                    chunk["source"] = filename
                    chunk["source_type"] = "HR_Policy_Document"
                    chunk["metadata"]["last_updated"] = self._extract_last_updated(content)
                    all_chunks.append(chunk)
                    
        return all_chunks

    def _extract_last_updated(self, text: str) -> str:
        match = re.search(r"Last Updated:\s*([\d-]+)", text)
        return match.group(1) if match else "2026-08-01"

import re # Ensure re is imported for regex extraction

class ITTicketsRetriever:
    def __init__(self, db_path: str = "backend/data/tickets.db"):
        self.db_path = db_path

    def retrieve_tickets(self, filters: Dict[str, Any] = None) -> List[Dict[str, Any]]:
        """
        Queries IT tickets from SQLite and formats each row as a text document for RAG ingestion.
        Supports structured filtering (e.g. by ticket_id or department).
        """
        documents = []
        if not os.path.exists(self.db_path):
            return documents
            
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        query = "SELECT ticket_id, title, description, priority, status, department, assignee, created_date FROM tickets"
        params = []
        
        if filters:
            conditions = []
            if "ticket_ids" in filters and filters["ticket_ids"]:
                placeholders = ",".join(["?"] * len(filters["ticket_ids"]))
                conditions.append(f"ticket_id IN ({placeholders})")
                params.extend(filters["ticket_ids"])
            if "department" in filters and filters["department"]:
                conditions.append("department = ?")
                params.append(filters["department"])
                
            if conditions:
                query += " WHERE " + " AND ".join(conditions)
                
        cursor.execute(query, params)
        rows = cursor.fetchall()
        
        for row in rows:
            t_id, title, desc, priority, status, dept, assignee, created_date = row
            
            # Format row as rich text context chunk
            content = (
                f"IT Ticket {t_id}: {title}\n"
                f"Description: {desc}\n"
                f"Status: {status} | Priority: {priority} | Department: {dept}\n"
                f"Assigned to: {assignee} | Created on: {created_date}"
            )
            
            documents.append({
                "id": f"ticket_{t_id}",
                "content": content,
                "source": "tickets.db",
                "source_type": "IT_Tickets_Database",
                "metadata": {
                    "ticket_id": t_id,
                    "priority": priority,
                    "status": status,
                    "department": dept,
                    "assignee": assignee,
                    "created_date": created_date
                }
            })
            
        conn.close()
        return documents


class OpsCSVRetriever:
    def __init__(self, csv_path: str = "backend/data/ops_data.csv"):
        self.csv_path = csv_path

    def retrieve_ops_data(self, product_ids: List[str] = None) -> List[Dict[str, Any]]:
        """
        Reads operational spreadsheet and converts rows to narrative document chunks.
        """
        documents = []
        if not os.path.exists(self.csv_path):
            return documents
            
        df = pd.read_csv(self.csv_path)
        
        # Filter if product_ids are given
        if product_ids:
            df = df[df["product_id"].isin(product_ids)]
            
        for _, row in df.iterrows():
            prod_id = row["product_id"]
            name = row["product_name"]
            category = row["category"]
            stock = row["stock_level"]
            pending = row["pending_shipments"]
            loc = row["warehouse_location"]
            supplier = row["supplier"]
            updated = row["last_updated"]
            
            # Format row as rich text context chunk
            content = (
                f"Product Operational Record for {name} ({prod_id}):\n"
                f"Category: {category}\n"
                f"Inventory Stock Level: {stock} units | Pending Shipments: {pending} units\n"
                f"Warehouse Location: {loc} | Supplier: {supplier}\n"
                f"Last Database Sync: {updated}"
            )
            
            documents.append({
                "id": f"ops_{prod_id}",
                "content": content,
                "source": "ops_data.csv",
                "source_type": "Operations_CSV",
                "metadata": {
                    "product_id": prod_id,
                    "category": category,
                    "stock_level": int(stock),
                    "pending_shipments": int(pending),
                    "warehouse_location": loc,
                    "supplier": supplier,
                    "last_updated": updated
                }
            })
            
        return documents
