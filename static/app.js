document.addEventListener("DOMContentLoaded", function () {
  // DOM Elements - Left Panel
  var dropzone = document.getElementById("dropzone");
  var fileInput = document.getElementById("fileInput");
  var docList = document.getElementById("docList");
  var docCount = document.getElementById("docCount");
  var indexedChunksCount = document.getElementById("indexedChunksCount");
  var bm25ChunksCount = document.getElementById("bm25ChunksCount");
  var btnIndex = document.getElementById("btnIndex");
  var chunkSizeInput = document.getElementById("chunkSize");
  var chunkOverlapInput = document.getElementById("chunkOverlap");
  var btnClearDb = document.getElementById("btnClearDb");
  var statusText = document.getElementById("statusText");

  // DOM Elements - Mode Selector
  var modeGroup = document.getElementById("modeGroup");
  var modeButtons = modeGroup.querySelectorAll(".mode-btn");
  var modeDesc = document.getElementById("modeDesc");
  var currentMode = "fast"; // FAST is selected by default

  var modeDescriptions = {
    fast: "<strong>FAST (Default):</strong> Direct semantic vector search via ChromaDB for rapid, lightweight retrieval.",
    heavy: "<strong>HEAVY:</strong> Hybrid Dense + BM25 keyword retrieval fused with RRF (k=60) and Cross-Encoder reranking.",
    auto: "<strong>AUTO:</strong> Algorithmic query complexity scoring to choose Fast or Heavy, with quality-based escalation."
  };

  // DOM Elements - Query & Results
  var queryForm = document.getElementById("queryForm");
  var queryInput = document.getElementById("queryInput");
  var btnSubmit = document.getElementById("btnSubmit");
  var topKSelect = document.getElementById("topKSelect");

  var welcomeBox = document.getElementById("welcomeBox");
  var answerCard = document.getElementById("answerCard");
  var auditBanner = document.getElementById("auditBanner");
  var modeTag = document.getElementById("modeTag");
  var escalationTag = document.getElementById("escalationTag");
  var auditReason = document.getElementById("auditReason");
  var userQueryDisplay = document.getElementById("userQueryDisplay");
  var answerBody = document.getElementById("answerBody");
  var responseMeta = document.getElementById("responseMeta");

  var sourcesDrawer = document.getElementById("sourcesDrawer");
  var sourcesToggle = document.getElementById("sourcesToggle");
  var sourcesContent = document.getElementById("sourcesContent");
  var sourceCount = document.getElementById("sourceCount");
  var toast = document.getElementById("toast");

  // Toast Notification
  function showToast(msg, type) {
    toast.textContent = msg;
    toast.className = "toast show " + (type || "");
    setTimeout(function () {
      toast.className = "toast";
    }, 3200);
  }

  // HTML escaping utility
  function escapeHtml(text) {
    if (!text) return "";
    var div = document.createElement("div");
    div.textContent = text;
    return div.innerHTML;
  }

  // Handle Mode Switch
  modeButtons.forEach(function (btn) {
    btn.addEventListener("click", function () {
      modeButtons.forEach(function (b) { b.classList.remove("active"); });
      this.classList.add("active");
      currentMode = this.getAttribute("data-mode");
      modeDesc.innerHTML = modeDescriptions[currentMode] || "";
    });
  });

  // Load Status from Server
  function loadStatus() {
    fetch("/api/status")
      .then(function (res) { return res.json(); })
      .then(function (data) {
        indexedChunksCount.textContent = data.indexed_chunks || 0;
        if (bm25ChunksCount) {
          bm25ChunksCount.textContent = data.bm25_indexed_chunks || 0;
        }
        if (statusText) {
          statusText.textContent = data.groq_configured ? "Groq Connected" : "Local Mode (No Groq Key)";
        }
      })
      .catch(function () {
        if (statusText) statusText.textContent = "Server Offline";
      });
  }

  // Load Documents List
  function loadDocuments() {
    fetch("/api/documents")
      .then(function (res) { return res.json(); })
      .then(function (data) {
        var docs = data.documents || [];
        docCount.textContent = docs.length;

        if (docs.length === 0) {
          docList.innerHTML = '<p class="muted">No documents uploaded yet.</p>';
          return;
        }

        var html = "";
        for (var i = 0; i < docs.length; i++) {
          var d = docs[i];
          html += '<div class="file-item">';
          html += '  <span class="name" title="' + escapeHtml(d.name) + '">' + escapeHtml(d.name) + '</span>';
          html += '  <span class="meta">' + d.size_kb + ' KB</span>';
          html += '  <button class="delete-btn" data-name="' + escapeHtml(d.name) + '" title="Remove document">&times;</button>';
          html += '</div>';
        }
        docList.innerHTML = html;

        // Attach delete listeners
        var deleteBtns = docList.querySelectorAll(".delete-btn");
        deleteBtns.forEach(function (btn) {
          btn.addEventListener("click", function () {
            var fname = this.getAttribute("data-name");
            if (confirm('Remove "' + fname + '" and purge its indexed chunks?')) {
              deleteDocument(fname);
            }
          });
        });
      })
      .catch(function () {
        docList.innerHTML = '<p class="muted">Failed to load documents.</p>';
      });
  }

  // Upload File
  function uploadFile(file) {
    var formData = new FormData();
    formData.append("file", file);

    return fetch("/api/upload", { method: "POST", body: formData })
      .then(function (res) { return res.json(); })
      .then(function (data) {
        if (data.success) {
          showToast("Uploaded " + file.name, "success");
        } else {
          showToast(data.detail || "Upload failed", "error");
        }
        loadDocuments();
        loadStatus();
      })
      .catch(function (err) {
        showToast("Upload error: " + err.message, "error");
      });
  }

  // Delete Document
  function deleteDocument(fname) {
    var formData = new FormData();
    formData.append("filename", fname);

    fetch("/api/delete_document", { method: "POST", body: formData })
      .then(function (res) { return res.json(); })
      .then(function (data) {
        if (data.success) {
          showToast("Deleted " + fname, "success");
        } else {
          showToast(data.detail || "Delete failed", "error");
        }
        loadDocuments();
        loadStatus();
      })
      .catch(function (err) {
        showToast("Delete failed: " + err.message, "error");
      });
  }

  // Dropzone Events
  dropzone.addEventListener("click", function () {
    fileInput.click();
  });

  fileInput.addEventListener("change", function () {
    var files = fileInput.files;
    for (var i = 0; i < files.length; i++) {
      uploadFile(files[i]);
    }
    fileInput.value = "";
  });

  dropzone.addEventListener("dragover", function (e) {
    e.preventDefault();
    dropzone.classList.add("dragover");
  });

  dropzone.addEventListener("dragleave", function () {
    dropzone.classList.remove("dragover");
  });

  dropzone.addEventListener("drop", function (e) {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    var files = e.dataTransfer.files;
    for (var i = 0; i < files.length; i++) {
      uploadFile(files[i]);
    }
  });

  // Index Button
  btnIndex.addEventListener("click", function () {
    var chunkSize = parseInt(chunkSizeInput.value) || 1000;
    var chunkOverlap = parseInt(chunkOverlapInput.value) || 200;

    btnIndex.disabled = true;
    btnIndex.textContent = "Indexing...";

    fetch("/api/index", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ chunk_size: chunkSize, chunk_overlap: chunkOverlap })
    })
      .then(function (res) { return res.json(); })
      .then(function (data) {
        if (data.success) {
          showToast("Indexed " + data.chunks_indexed + " chunks in " + data.time_seconds + "s", "success");
        } else {
          showToast(data.message || data.detail || "Indexing failed", "error");
        }
        loadStatus();
      })
      .catch(function (err) {
        showToast("Indexing error: " + err.message, "error");
      })
      .finally(function () {
        btnIndex.disabled = false;
        btnIndex.textContent = "Build Retrieval Indices";
      });
  });

  // Clear Database
  btnClearDb.addEventListener("click", function () {
    if (!confirm("Clear all vector embeddings and BM25 index?")) return;
    fetch("/api/clear", { method: "POST" })
      .then(function (res) { return res.json(); })
      .then(function (data) {
        showToast(data.message || "Indices cleared", "success");
        loadStatus();
      })
      .catch(function () {
        showToast("Failed to clear indices", "error");
      });
  });

  // Query Form Submission
  queryForm.addEventListener("submit", function (e) {
    e.preventDefault();
    var query = queryInput.value.trim();
    if (!query) return;

    var topK = parseInt(topKSelect.value) || 3;

    btnSubmit.disabled = true;
    btnSubmit.textContent = "Retrieving...";

    fetch("/api/query", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        query: query,
        top_k: topK,
        mode: currentMode
      })
    })
      .then(function (res) { return res.json(); })
      .then(function (data) {
        if (data.detail) {
          showToast(data.detail, "error");
          return;
        }

        welcomeBox.style.display = "none";
        answerCard.style.display = "flex";

        userQueryDisplay.textContent = query;
        answerBody.textContent = data.answer;

        // Mode and Transparency Tagging
        var modeUsed = (data.mode_used || "fast").toUpperCase();
        modeTag.textContent = modeUsed;
        modeTag.className = "mode-tag " + modeUsed.toLowerCase();

        if (data.escalated) {
          escalationTag.style.display = "inline-block";
        } else {
          escalationTag.style.display = "none";
        }

        auditReason.textContent = data.reason || "";

        // Metadata display
        var metaText = data.response_time + "s | " + data.model_used;
        if (data.analysis && data.analysis.complexity_score !== undefined) {
          metaText += " | Complexity Score: " + data.analysis.complexity_score;
        }
        responseMeta.textContent = metaText;

        // Render Supporting Sources
        var sources = data.sources || [];
        sourceCount.textContent = sources.length;

        if (sources.length > 0) {
          sourcesDrawer.style.display = "block";
          sourcesContent.style.display = "none";
          sourcesToggle.querySelector(".toggle-icon").textContent = "▼";

          var html = "";
          for (var i = 0; i < sources.length; i++) {
            var s = sources[i];
            var meta = s.metadata || {};
            var name = meta.source_name || meta.source || "Document";
            var page = meta.page || 1;

            var scoreLabel = "";
            if (s.rerank_score !== undefined) {
              scoreLabel = "Rerank Score: " + s.rerank_score;
            } else if (s.similarity !== undefined) {
              scoreLabel = "Similarity: " + (s.similarity * 100).toFixed(1) + "%";
            } else if (s.bm25_score !== undefined) {
              scoreLabel = "BM25 Score: " + s.bm25_score;
            }

            html += '<div class="source-item">';
            html += '  <div class="source-header">';
            html += '    <strong>' + escapeHtml(name) + ' (Page ' + page + ')</strong>';
            html += '    <span>' + escapeHtml(scoreLabel) + '</span>';
            html += '  </div>';
            html += '  <div class="source-snippet">' + escapeHtml(s.text || "") + '</div>';
            html += '</div>';
          }
          sourcesContent.innerHTML = html;
        } else {
          sourcesDrawer.style.display = "none";
        }
      })
      .catch(function (err) {
        showToast("Query error: " + err.message, "error");
      })
      .finally(function () {
        btnSubmit.disabled = false;
        btnSubmit.textContent = "Ask";
      });
  });

  // Toggle Sources Accordion
  sourcesToggle.addEventListener("click", function () {
    var isHidden = sourcesContent.style.display === "none";
    sourcesContent.style.display = isHidden ? "flex" : "none";
    this.querySelector(".toggle-icon").textContent = isHidden ? "▲" : "▼";
  });

  // Initial Load
  loadStatus();
  loadDocuments();
});
