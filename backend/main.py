import os
from fastapi import FastAPI, Query, Body, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import List, Dict, Any, Optional

# Core imports
from core.router import QueryRouter
from core.retrieval import HRRetriever, ITTicketsRetriever, OpsCSVRetriever
from core.search import BM25Retriever, VectorStoreRetriever, HybridSearchFusion
from core.reranking import CrossEncoderReranker
from core.generation import GroundedGenerator

app = FastAPI(title="Enterprise Knowledge Intelligence Assistant", version="1.0")

# Input models
class QueryRequest(BaseModel):
    query: str
    chunking_strategy: Optional[str] = "Recursive"
    api_key: Optional[str] = None

class ChunkRequest(BaseModel):
    text: str
    chunk_size: Optional[int] = 400
    chunk_overlap: Optional[int] = 50
    similarity_threshold: Optional[float] = 0.35

# Endpoint to query the Advanced RAG Pipeline
@app.post("/api/query")
async def run_rag_pipeline(request: QueryRequest):
    query = request.query
    strategy = request.chunking_strategy or "Recursive"
    api_key = request.api_key
    
    # 1. Query Analysis & Routing
    router_decision = QueryRouter.route_query(query)
    selected_sources = router_decision["selected_sources"]
    entities = router_decision["entities"]
    
    # 2. Multi-Source Knowledge Retrieval
    raw_documents = []
    
    # HR policies
    if "HR_DOCS" in selected_sources:
        hr_retriever = HRRetriever()
        raw_documents.extend(hr_retriever.retrieve_all_documents(strategy))
        
    # IT Tickets SQL DB
    if "IT_TICKETS" in selected_sources:
        it_retriever = ITTicketsRetriever()
        # Build SQL filters from extracted entities
        filters = {}
        if entities.get("ticket_ids"):
            filters["ticket_ids"] = entities["ticket_ids"]
        # Add basic department filter if found in query
        for dept in ["HR", "Sales", "Marketing", "Engineering", "Finance", "Operations"]:
            if dept.lower() in query.lower():
                filters["department"] = dept
                break
        raw_documents.extend(it_retriever.retrieve_tickets(filters))
        
    # Operations CSV
    if "OPERATIONAL_CSV" in selected_sources:
        ops_retriever = OpsCSVRetriever()
        raw_documents.extend(ops_retriever.retrieve_ops_data(entities.get("product_ids")))
        
    if not raw_documents:
        # If nothing returned, ingest everything as fallback
        hr_retriever = HRRetriever()
        it_retriever = ITTicketsRetriever()
        ops_retriever = OpsCSVRetriever()
        raw_documents.extend(hr_retriever.retrieve_all_documents(strategy))
        raw_documents.extend(it_retriever.retrieve_tickets())
        raw_documents.extend(ops_retriever.retrieve_ops_data())
        
    # 3. Dense & Sparse Hybrid Search indexing
    bm25 = BM25Retriever()
    bm25.fit(raw_documents)
    
    vector_store = VectorStoreRetriever(api_key=api_key)
    vector_store.fit(raw_documents)
    
    # Search top 15 from each
    vector_results_tuples = vector_store.search(query, top_k=15)
    bm25_results_tuples = bm25.search(query, top_k=15)
    
    # Format search results for output reporting
    vector_results = [{"doc": doc, "score": score} for doc, score in vector_results_tuples]
    bm25_results = [{"doc": doc, "score": score} for doc, score in bm25_results_tuples]
    
    # 4. Hybrid Search Fusion (RRF)
    hybrid_results = HybridSearchFusion.reciprocal_rank_fusion(
        vector_results_tuples,
        bm25_results_tuples,
        rrf_constant=60,
        top_k=10
    )
    
    # 5. Cross-Encoder Reranking
    reranked_results = CrossEncoderReranker.rerank(query, hybrid_results, top_k=5)
    
    # 6. Grounded Response Generation
    generator = GroundedGenerator(api_key=api_key)
    generation_result = generator.generate_response(query, reranked_results)
    
    return {
        "router_decision": router_decision,
        "raw_retrieved_count": len(raw_documents),
        "vector_search_results": vector_results[:10],
        "bm25_search_results": bm25_results[:10],
        "hybrid_fused_results": hybrid_results,
        "reranked_results": reranked_results,
        "generation": generation_result
    }

# Endpoint for side-by-side chunking simulation
@app.post("/api/chunk")
async def chunk_simulator(request: ChunkRequest):
    text = request.text
    if not text.strip():
        raise HTTPException(status_code=400, detail="Text content cannot be empty")
        
    from core.chunking import AdvancedChunker
    
    fixed = AdvancedChunker.fixed_size_chunking(text, request.chunk_size, request.chunk_overlap)
    recursive = AdvancedChunker.recursive_chunking(text, request.chunk_size, request.chunk_overlap)
    parent_child = AdvancedChunker.parent_child_chunking(text, parent_size=request.chunk_size*2, child_size=request.chunk_size//2)
    semantic = AdvancedChunker.semantic_chunking(text, request.similarity_threshold)
    
    return {
        "fixed": fixed,
        "recursive": recursive,
        "parent_child": parent_child,
        "semantic": semantic
    }

# Endpoint to fetch raw data contents for explorer dashboard
@app.get("/api/data")
async def get_raw_data():
    it_retriever = ITTicketsRetriever()
    ops_retriever = OpsCSVRetriever()
    
    # Load raw text from HR files
    hr_policies = {}
    policies_dir = "backend/data/hr_policies"
    if os.path.exists(policies_dir):
        for filename in os.listdir(policies_dir):
            if filename.endswith(".txt"):
                file_path = os.path.join(policies_dir, filename)
                with open(file_path, "r", encoding="utf-8") as f:
                    hr_policies[filename] = f.read()
                    
    return {
        "hr_policies": hr_policies,
        "it_tickets": it_retriever.retrieve_tickets(),
        "ops_records": ops_retriever.retrieve_ops_data()
    }

# Serve frontend static assets
frontend_dir = os.path.abspath("frontend")
if os.path.exists(frontend_dir):
    app.mount("/", StaticFiles(directory=frontend_dir, html=True), name="frontend")
else:
    @app.get("/")
    async def fallback_root():
        return {"status": "FastAPI is running. Frontend folder not found."}
