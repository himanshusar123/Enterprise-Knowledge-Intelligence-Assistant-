document.addEventListener("DOMContentLoaded", () => {
    // ----------------------------------------------------
    // State Variables
    // ----------------------------------------------------
    let explorerData = null;
    let geminiApiKey = sessionStorage.getItem("gemini_api_key") || "";

    // ----------------------------------------------------
    // Element Selectors
    // ----------------------------------------------------
    const tabs = document.querySelectorAll(".nav-btn");
    const tabContents = document.querySelectorAll(".tab-content");
    const toggleApiKey = document.getElementById("toggle-api-key");
    const apiKeyContainer = document.querySelector(".api-key-container");
    const apiKeyInput = document.getElementById("gemini-api-key");
    const saveApiKeyBtn = document.getElementById("save-api-key");
    const envBadge = document.getElementById("env-badge");

    // Dashboard Selectors
    const submitQueryBtn = document.getElementById("submit-query");
    const userQueryInput = document.getElementById("user-query");
    const chunkStrategySelect = document.getElementById("chunk-strategy-select");
    const pipelineLoading = document.getElementById("pipeline-loading");
    const pipelineOutput = document.getElementById("pipeline-output");
    const groundedAnswer = document.getElementById("grounded-answer");
    const citationsContainer = document.getElementById("citations-container");
    const stepRouting = document.getElementById("step-routing-content");
    const stepRetrieval = document.getElementById("step-retrieval-content");
    const stepHybrid = document.getElementById("step-hybrid-content");
    const stepRerank = document.getElementById("step-rerank-content");
    const bm25ResultsList = document.getElementById("bm25-results-list");
    const vectorResultsList = document.getElementById("vector-results-list");
    const rerankTableBody = document.getElementById("rerank-table-body");
    const genMethodBadge = document.getElementById("gen-method");
    const suggestChips = document.querySelectorAll(".suggest-chip");

    // Chunking Sandbox Selectors
    const sandboxText = document.getElementById("sandbox-text");
    const sandboxChunkSize = document.getElementById("sandbox-chunk-size");
    const sandboxOverlap = document.getElementById("sandbox-overlap");
    const sandboxThreshold = document.getElementById("sandbox-threshold");
    const runChunkingSimBtn = document.getElementById("run-chunking-sim");
    const colFixed = document.getElementById("col-fixed");
    const colRecursive = document.getElementById("col-recursive");
    const colParentChild = document.getElementById("col-parentchild");
    const colSemantic = document.getElementById("col-semantic");
    
    // Explorer Selectors
    const explorerSourceBtns = document.querySelectorAll(".source-item-btn");
    const explorerContent = document.getElementById("explorer-content");
    const viewerTitle = document.getElementById("viewer-title");
    const viewerIcon = document.getElementById("viewer-icon");
    const hrFilesMenu = document.getElementById("hr-files-menu");

    // Modal Selectors
    const citationModal = document.getElementById("citation-modal");
    const modalSourceTitle = document.getElementById("modal-source-title");
    const modalSourceType = document.getElementById("modal-source-type");
    const modalSourceFile = document.getElementById("modal-source-file");
    const modalSourceContent = document.getElementById("modal-source-content");
    const closeModal = document.getElementById("close-modal");

    // ----------------------------------------------------
    // Initial Setup
    // ----------------------------------------------------
    if (geminiApiKey) {
        apiKeyInput.value = geminiApiKey;
        updateEnvBadge(true);
    }
    
    // Pre-populate Sandbox Sample text
    sandboxText.value = `# General Policy Statement
The organization values open communication, professional growth, and physical well-being. This document sets out several key operational benefits that apply to all full-time standard employment contracts.

## 1. Professional Development
Continuing education keeps our employees highly competitive. The organization provides $2,000 annually per employee as a direct Professional Learning stipend. You may spend this on courses, technical bootcamps, and relevant certifications.

## 2. Workplace Health Stipend
All remote and hybrid employees can submit expense requests for up to $500 for ergonomic office furniture. This includes items such as sit-stand tables, orthopedic support chairs, keyboards, and monitor mounts. All items purchased with this allowance remain organization property.

## 3. Wellness & PTO
We mandate a healthy work-life integration. All staff are allocated 15 days of PTO initially. Up to 5 unused PTO days can be rolled over to the next year. Rollovers exceeding this cap will be lost without financial compensation.
`;

    loadExplorerData();

    // ----------------------------------------------------
    // Tab Navigation
    // ----------------------------------------------------
    tabs.forEach(tab => {
        tab.addEventListener("click", () => {
            tabs.forEach(t => t.classList.remove("active"));
            tabContents.forEach(c => c.classList.remove("active-tab"));

            tab.classList.add("active");
            const targetTab = tab.getAttribute("data-tab");
            document.getElementById(`${targetTab}-tab`).classList.add("active-tab");

            // Fetch explorer data if switching to database explorer
            if (targetTab === "explorer" && !explorerData) {
                loadExplorerData();
            }
        });
    });

    // Suggested query chips
    suggestChips.forEach(chip => {
        chip.addEventListener("click", () => {
            userQueryInput.value = chip.textContent;
            executePipeline();
        });
    });

    // ----------------------------------------------------
    // API Key Management
    // ----------------------------------------------------
    toggleApiKey.addEventListener("click", () => {
        apiKeyContainer.classList.toggle("expanded");
    });

    saveApiKeyBtn.addEventListener("click", () => {
        geminiApiKey = apiKeyInput.value.trim();
        sessionStorage.setItem("gemini_api_key", geminiApiKey);
        apiKeyContainer.classList.remove("expanded");
        updateEnvBadge(!!geminiApiKey);
        alert("API Key updated. RAG pipeline will use this key for the next query.");
    });

    function updateEnvBadge(hasKey) {
        if (hasKey) {
            envBadge.textContent = "Gemini API Active";
            envBadge.className = "badge active-badge";
        } else {
            envBadge.textContent = "Local Offline Mode";
            envBadge.className = "badge inactive-badge";
        }
    }

    // ----------------------------------------------------
    // API: Run RAG Pipeline
    // ----------------------------------------------------
    submitQueryBtn.addEventListener("click", executePipeline);
    userQueryInput.addEventListener("keydown", (e) => {
        if (e.key === "Enter") executePipeline();
    });

    function executePipeline() {
        const query = userQueryInput.value.trim();
        if (!query) return;

        pipelineLoading.classList.remove("hidden");
        pipelineOutput.classList.add("hidden");

        const payload = {
            query: query,
            chunking_strategy: chunkStrategySelect.value,
            api_key: geminiApiKey || null
        };

        fetch("/api/query", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload)
        })
        .then(res => {
            if (!res.ok) throw new Error("API call failed");
            return res.json();
        })
        .then(data => {
            renderPipelineOutput(data);
        })
        .catch(err => {
            console.error(err);
            alert("Error running pipeline. Make sure the backend server is running.");
        })
        .finally(() => {
            pipelineLoading.classList.add("hidden");
        });
    }

    function renderPipelineOutput(data) {
        pipelineOutput.classList.remove("hidden");

        // 1. Render Grounded LLM Response
        genMethodBadge.textContent = data.generation.is_mock ? "Mock Fallback Generator" : "Gemini 1.5 Flash API";
        genMethodBadge.className = data.generation.is_mock ? "gen-method-badge inactive-badge" : "gen-method-badge active-badge";
        
        // Render text and replace citation markers like [1] with interactive buttons
        let answerText = data.generation.answer;
        const citationRegex = /\[(\d+)\]/g;
        
        // Wrap citations with styled HTML buttons
        answerText = answerText.replace(citationRegex, (match, num) => {
            return `<span class="cite-tag" data-citation-num="${num}">${match}</span>`;
        });
        
        groundedAnswer.innerHTML = answerText;

        // Render Citations list at the bottom
        citationsContainer.innerHTML = "";
        data.generation.sources_used.forEach(source => {
            const item = document.createElement("div");
            item.className = "citation-item";
            item.innerHTML = `
                <div class="cite-num">${source.index}</div>
                <div class="cite-details">
                    <div class="cite-source-meta">
                        <span>Source ID: ${source.id}</span>
                        <span class="source-file-badge">${source.source}</span>
                    </div>
                    <div class="cite-snippet">${source.snippet}</div>
                </div>
            `;
            
            // Clicking citation card pops open detailed content
            item.addEventListener("click", () => {
                showCitationDetails(source, data.reranked_results);
            });
            citationsContainer.appendChild(item);
        });

        // Add event listeners to the inline answer cite tags
        document.querySelectorAll(".cite-tag").forEach(tag => {
            tag.addEventListener("click", () => {
                const num = parseInt(tag.getAttribute("data-citation-num"));
                const source = data.generation.sources_used.find(s => s.index === num);
                if (source) {
                    showCitationDetails(source, data.reranked_results);
                }
            });
        });

        // 2. Render Pipeline intermediate stages summary
        const route = data.router_decision;
        stepRouting.innerHTML = `
            <strong>Sources:</strong> ${route.selected_sources.join(", ")}<br>
            <strong>Reason:</strong> ${route.routing_reasons}<br>
            <strong>Keywords:</strong> ${route.extracted_keywords.slice(0, 4).join(", ")}
        `;

        stepRetrieval.innerHTML = `
            <strong>Matched raw passages:</strong> ${data.raw_retrieved_count} entries.<br>
            <em>Loaded from targeted database sources.</em>
        `;

        stepHybrid.innerHTML = `
            <strong>Dense Vector:</strong> 10 hits<br>
            <strong>Sparse BM25:</strong> 10 hits<br>
            <strong>Fused list:</strong> RRF score calculated.
        `;

        stepRerank.innerHTML = `
            <strong>Evaluated:</strong> Top 10 fused<br>
            <strong>Reranked:</strong> Top 5 selected<br>
            <em>Cross-Encoder joint scoring complete.</em>
        `;

        // 3. Render Sparse vs Dense hit list
        bm25ResultsList.innerHTML = "";
        data.bm25_search_results.forEach((hit, i) => {
            const item = document.createElement("div");
            item.className = "search-hit-item";
            item.innerHTML = `
                <div class="hit-header">
                    <span>Rank ${i+1} | ${hit.doc.source_type}</span>
                    <span class="hit-score">BM25: ${hit.score.toFixed(2)}</span>
                </div>
                <div class="hit-snippet" title="${hit.doc.content}">${hit.doc.content}</div>
            `;
            bm25ResultsList.appendChild(item);
        });

        vectorResultsList.innerHTML = "";
        data.vector_search_results.forEach((hit, i) => {
            const item = document.createElement("div");
            item.className = "search-hit-item";
            item.innerHTML = `
                <div class="hit-header">
                    <span>Rank ${i+1} | ${hit.doc.source_type}</span>
                    <span class="hit-score">Score: ${hit.score.toFixed(4)}</span>
                </div>
                <div class="hit-snippet" title="${hit.doc.content}">${hit.doc.content}</div>
            `;
            vectorResultsList.appendChild(item);
        });

        // 4. Render Reranker table comparing hybrid rank vs reranked rank
        rerankTableBody.innerHTML = "";
        data.reranked_results.forEach(doc => {
            const tr = document.createElement("tr");
            
            // Format rank change indicator
            let shiftHtml = "";
            const shiftVal = parseInt(doc.rank_change);
            if (shiftVal > 0) {
                shiftHtml = `<span class="rank-shift shift-up"><span class="material-icons-round" style="font-size:14px">arrow_upward</span>${doc.rank_change}</span>`;
            } else if (shiftVal < 0) {
                shiftHtml = `<span class="rank-shift shift-down"><span class="material-icons-round" style="font-size:14px">arrow_downward</span>${doc.rank_change}</span>`;
            } else {
                shiftHtml = `<span class="rank-shift shift-zero">0</span>`;
            }

            tr.innerHTML = `
                <td><span class="rank-badge">${doc.hybrid_rank}</span></td>
                <td><span class="rank-badge" style="background-color: var(--color-green-glow); color: var(--color-green);">${doc.rerank_rank}</span></td>
                <td>${shiftHtml}</td>
                <td><span class="rerank-score">${doc.rerank_score.toFixed(3)}</span></td>
                <td class="rerank-doc-info">
                    <span class="rerank-doc-source">${doc.source} (${doc.source_type})</span>
                    <span class="rerank-doc-text" title="${doc.content}">${doc.content}</span>
                </td>
            `;
            rerankTableBody.appendChild(tr);
        });
    }

    // Modal popup content builder
    function showCitationDetails(source, rerankedDocs) {
        // Find full text matching citation id
        const doc = rerankedDocs.find(d => d.id === source.id);
        const fullText = doc ? doc.content : source.snippet;

        modalSourceTitle.textContent = `Citation details for index [${source.index}]`;
        modalSourceType.textContent = source.source_type;
        modalSourceFile.textContent = source.source;
        modalSourceContent.textContent = fullText;
        
        citationModal.classList.remove("hidden");
    }

    closeModal.addEventListener("click", () => {
        citationModal.classList.add("hidden");
    });

    window.addEventListener("click", (e) => {
        if (e.target === citationModal) {
            citationModal.classList.add("hidden");
        }
    });

    // ----------------------------------------------------
    // API: Run Chunking Sandbox
    // ----------------------------------------------------
    runChunkingSimBtn.addEventListener("click", () => {
        const text = sandboxText.value.trim();
        if (!text) return;

        const payload = {
            text: text,
            chunk_size: parseInt(sandboxChunkSize.value) || 400,
            chunk_overlap: parseInt(sandboxOverlap.value) || 50,
            similarity_threshold: parseFloat(sandboxThreshold.value) || 0.35
        };

        fetch("/api/chunk", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload)
        })
        .then(res => {
            if (!res.ok) throw new Error("Chunk request failed");
            return res.json();
        })
        .then(data => {
            renderChunkSimulator(data);
        })
        .catch(err => {
            console.error(err);
            alert("Chunk simulation failed.");
        });
    });

    function renderChunkSimulator(data) {
        // Update column headers counts
        document.getElementById("count-fixed").textContent = `${data.fixed.length} chunks`;
        document.getElementById("count-recursive").textContent = `${data.recursive.length} chunks`;
        document.getElementById("count-parentchild").textContent = `${data.parent_child.filter(c => c.id.startsWith("child")).length} children`;
        document.getElementById("count-semantic").textContent = `${data.semantic.length} chunks`;

        // Render Fixed size list
        colFixed.innerHTML = "";
        data.fixed.forEach(chunk => {
            const el = document.createElement("div");
            el.className = "chunk-node";
            el.innerHTML = `
                <div class="chunk-content">${escapeHtml(chunk.content)}</div>
                <div class="chunk-node-meta">
                    <span>Index: ${chunk.metadata.chunk_index}</span>
                    <span>Len: ${chunk.metadata.length}</span>
                </div>
            `;
            colFixed.appendChild(el);
        });

        // Render Recursive list
        colRecursive.innerHTML = "";
        data.recursive.forEach(chunk => {
            const el = document.createElement("div");
            el.className = "chunk-node";
            el.innerHTML = `
                <div class="chunk-content">${escapeHtml(chunk.content)}</div>
                <div class="chunk-node-meta">
                    <span>Index: ${chunk.metadata.chunk_index}</span>
                    <span>Len: ${chunk.metadata.length}</span>
                </div>
            `;
            colRecursive.appendChild(el);
        });

        // Render Parent Child list
        colParentChild.innerHTML = "";
        data.parent_child.forEach(chunk => {
            const el = document.createElement("div");
            const isChild = chunk.id.startsWith("child");
            el.className = isChild ? "chunk-node child-chunk-node" : "chunk-node parent-chunk-node";
            
            if (isChild) {
                el.innerHTML = `
                    <div class="chunk-content"><strong>Child Chunk:</strong> ${escapeHtml(chunk.content)}</div>
                    <div class="chunk-node-meta">
                        <span>Parent Ref: ${chunk.metadata.parent_id}</span>
                        <span>Len: ${chunk.metadata.length}</span>
                    </div>
                `;
            } else {
                el.innerHTML = `
                    <div class="chunk-content"><strong>Parent Node:</strong> ${escapeHtml(chunk.content.substring(0, 100))}...</div>
                    <div class="chunk-node-meta">
                        <span>Parent ID: ${chunk.id}</span>
                        <span>Len: ${chunk.metadata.length}</span>
                    </div>
                `;
            }
            colParentChild.appendChild(el);
        });

        // Render Semantic list
        colSemantic.innerHTML = "";
        data.semantic.forEach(chunk => {
            const el = document.createElement("div");
            el.className = "chunk-node";
            el.innerHTML = `
                <div class="chunk-content">${escapeHtml(chunk.content)}</div>
                <div class="chunk-node-meta">
                    <span>Score: ${chunk.metadata.avg_similarity_score}</span>
                    <span>Len: ${chunk.metadata.length}</span>
                </div>
            `;
            colSemantic.appendChild(el);
        });
    }

    // Helper to escape HTML tags to avoid breaks
    function escapeHtml(text) {
        return text
            .replace(/&/g, "&amp;")
            .replace(/</g, "&lt;")
            .replace(/>/g, "&gt;")
            .replace(/"/g, "&quot;")
            .replace(/'/g, "&#039;");
    }

    // ----------------------------------------------------
    // API: Database Explorer
    // ----------------------------------------------------
    explorerSourceBtns.forEach(btn => {
        btn.addEventListener("click", () => {
            explorerSourceBtns.forEach(b => b.classList.remove("active"));
            btn.classList.add("active");
            
            const source = btn.getAttribute("data-source");
            renderExplorerViewer(source);
        });
    });

    function loadExplorerData() {
        fetch("/api/data")
        .then(res => {
            if (!res.ok) throw new Error("Data load failed");
            return res.json();
        })
        .then(data => {
            explorerData = data;
            // Trigger rendering of active button
            const activeBtn = document.querySelector(".source-item-btn.active");
            if (activeBtn) {
                renderExplorerViewer(activeBtn.getAttribute("data-source"));
            }
        })
        .catch(err => {
            console.error(err);
            explorerContent.innerHTML = `<p class="placeholder-text" style="color:var(--color-orange)">Error loading database contents. Please ensure API is active.</p>`;
        });
    }

    function renderExplorerViewer(source) {
        if (!explorerData) {
            explorerContent.innerHTML = `<p class="placeholder-text">Loading database structure...</p>`;
            return;
        }

        hrFilesMenu.innerHTML = "";
        hrFilesMenu.style.display = "none";

        if (source === "hr") {
            viewerTitle.textContent = "HR Policy Documents";
            viewerIcon.textContent = "description";
            viewerIcon.className = "material-icons-round icon-purple";
            
            hrFilesMenu.style.display = "flex";
            
            // Build sub-tabs for HR policy markdown files
            const files = Object.keys(explorerData.hr_policies);
            if (files.length === 0) {
                explorerContent.innerHTML = "<p class='placeholder-text'>No policy documents found.</p>";
                return;
            }

            files.forEach((file, index) => {
                const subBtn = document.createElement("button");
                subBtn.className = index === 0 ? "hr-tab-btn active" : "hr-tab-btn";
                subBtn.textContent = file;
                subBtn.addEventListener("click", () => {
                    document.querySelectorAll(".hr-tab-btn").forEach(b => b.classList.remove("active"));
                    subBtn.classList.add("active");
                    explorerContent.innerHTML = `<pre style="white-space: pre-wrap; font-family: var(--font-body);">${escapeHtml(explorerData.hr_policies[file])}</pre>`;
                });
                hrFilesMenu.appendChild(subBtn);
            });

            // Initial trigger
            explorerContent.innerHTML = `<pre style="white-space: pre-wrap; font-family: var(--font-body);">${escapeHtml(explorerData.hr_policies[files[0]])}</pre>`;
        }
        
        else if (source === "it") {
            viewerTitle.textContent = "IT Tickets Database (SQLite: tickets)";
            viewerIcon.textContent = "dns";
            viewerIcon.className = "material-icons-round icon-blue";

            const tickets = explorerData.it_tickets;
            if (tickets.length === 0) {
                explorerContent.innerHTML = "<p class='placeholder-text'>SQL table is empty.</p>";
                return;
            }

            let tableHtml = `
                <table class="data-table">
                    <thead>
                        <tr>
                            <th>Ticket ID</th>
                            <th>Priority</th>
                            <th>Status</th>
                            <th>Department</th>
                            <th>Assignee</th>
                            <th>Title & Description</th>
                        </tr>
                    </thead>
                    <tbody>
            `;

            tickets.forEach(ticket => {
                const m = ticket.metadata;
                // Parse out desc from formatted content
                const desc = ticket.content;
                tableHtml += `
                    <tr>
                        <td><strong>${m.ticket_id}</strong></td>
                        <td><span class="badge ${m.priority === 'High' || m.priority === 'Critical' ? 'active-badge' : 'inactive-badge'}">${m.priority}</span></td>
                        <td>${m.status}</td>
                        <td>${m.department}</td>
                        <td>${m.assignee}</td>
                        <td>
                            <div style="font-weight:600">${escapeHtml(ticket.content.split(chr(10))[0])}</div>
                            <div style="color:var(--text-muted); font-size:11px">${escapeHtml(ticket.content.split(chr(10))[1])}</div>
                        </td>
                    </tr>
                `;
            });

            tableHtml += "</tbody></table>";
            explorerContent.innerHTML = tableHtml;
        }

        else if (source === "ops") {
            viewerTitle.textContent = "Product Operations CSV (ops_data.csv)";
            viewerIcon.textContent = "table_chart";
            viewerIcon.className = "material-icons-round icon-orange";

            const records = explorerData.ops_records;
            if (records.length === 0) {
                explorerContent.innerHTML = "<p class='placeholder-text'>CSV file is empty.</p>";
                return;
            }

            let tableHtml = `
                <table class="data-table">
                    <thead>
                        <tr>
                            <th>Product ID</th>
                            <th>Product Name</th>
                            <th>Category</th>
                            <th>Stock Level</th>
                            <th>Pending Shipments</th>
                            <th>Warehouse Location</th>
                            <th>Supplier</th>
                        </tr>
                    </thead>
                    <tbody>
            `;

            records.forEach(record => {
                const m = record.metadata;
                tableHtml += `
                    <tr>
                        <td><strong>${m.product_id}</strong></td>
                        <td>${escapeHtml(record.content.split(chr(10))[0].replace("Product Operational Record for ", "").split(" (")[0])}</td>
                        <td>${m.category}</td>
                        <td>${m.stock_level} units</td>
                        <td>${m.pending_shipments} pending</td>
                        <td>${m.warehouse_location}</td>
                        <td>${m.supplier}</td>
                    </tr>
                `;
            });

            tableHtml += "</tbody></table>";
            explorerContent.innerHTML = tableHtml;
        }
    }

    // Helper for table splits newline lookup
    function chr(code) {
        return String.fromCharCode(code);
    }
});
