import os
import sys
import io
from pathlib import Path
from starlette.testclient import TestClient

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from app import app, vector_store, bm25_retriever, document_manager

client = TestClient(app)

def test_api_suite():
    print("=" * 70)
    print("🧪 API ENDPOINTS & EDGE CASES VERIFICATION")
    print("=" * 70)

    # 1. System Status Endpoint
    print("\n--- [Test 1] GET /api/status ---")
    res = client.get("/api/status")
    assert res.status_code == 200, f"Expected 200, got {res.status_code}"
    data = res.json()
    assert data["status"] == "online"
    print(f"  ✓ Status: {data['status']}, Chunks in DB: {data['indexed_chunks']}")

    # 2. Upload Sample Document
    print("\n--- [Test 2] POST /api/upload (Valid Document) ---")
    sample_content = b"Photosynthesis occurs in chloroplasts. Electric current is charge per unit time."
    res = client.post("/api/upload", files={"file": ("test_doc.txt", io.BytesIO(sample_content), "text/plain")})
    assert res.status_code == 200, f"Upload failed: {res.text}"
    print(f"  ✓ Upload response: {res.json()['message']}")

    # 3. Document Listing
    print("\n--- [Test 3] GET /api/documents ---")
    res = client.get("/api/documents")
    assert res.status_code == 200
    docs = res.json()["documents"]
    doc_names = [d["name"] for d in docs]
    assert "test_doc.txt" in doc_names, "Uploaded document missing in listing"
    print(f"  ✓ Found {len(docs)} documents in listing including 'test_doc.txt'")

    # 4. Ingestion / Indexing
    print("\n--- [Test 4] POST /api/index ---")
    res = client.post("/api/index", json={"chunk_size": 500, "chunk_overlap": 50})
    assert res.status_code == 200
    idx_data = res.json()
    assert idx_data["success"] is True
    print(f"  ✓ Indexing success: {idx_data['chunks_indexed']} chunks indexed")

    # 5. Fast Mode Query via API
    print("\n--- [Test 5] POST /api/query (FAST mode) ---")
    res = client.post("/api/query", json={"query": "What is photosynthesis?", "mode": "fast", "top_k": 2})
    assert res.status_code == 200
    q_data = res.json()
    assert q_data["mode_used"] == "fast"
    assert len(q_data["sources"]) > 0
    print(f"  ✓ Mode: {q_data['mode_used']}, Answer preview: {q_data['answer'][:80]}...")

    # 6. Heavy Mode Query via API
    print("\n--- [Test 6] POST /api/query (HEAVY mode) ---")
    res = client.post("/api/query", json={"query": "Explain chloroplasts and electric current", "mode": "heavy", "top_k": 2})
    assert res.status_code == 200
    q_data = res.json()
    assert q_data["mode_used"] == "heavy"
    print(f"  ✓ Mode: {q_data['mode_used']}, Sources retrieved: {len(q_data['sources'])}")

    # 7. Auto Mode Query via API
    print("\n--- [Test 7] POST /api/query (AUTO mode) ---")
    res = client.post("/api/query", json={"query": "Define electric current.", "mode": "auto", "top_k": 2})
    assert res.status_code == 200
    q_data = res.json()
    assert q_data["requested_mode"] == "auto"
    print(f"  ✓ Requested: {q_data['requested_mode']}, Used: {q_data['mode_used']}, Reason: {q_data['reason']}")

    # 8. Edge Case: Empty Query
    print("\n--- [Test 8] Edge Case: Empty Query ---")
    res = client.post("/api/query", json={"query": "   ", "mode": "fast"})
    assert res.status_code == 400, f"Expected 400 for empty query, got {res.status_code}"
    print(f"  ✓ Correctly rejected empty query with 400: {res.json()['detail']}")

    # 9. Edge Case: Invalid Mode
    print("\n--- [Test 9] Edge Case: Invalid Mode ---")
    res = client.post("/api/query", json={"query": "Define photosynthesis", "mode": "super_ai"})
    assert res.status_code == 400, f"Expected 400 for invalid mode, got {res.status_code}"
    print(f"  ✓ Correctly rejected invalid mode with 400: {res.json()['detail']}")

    # 10. Edge Case: Empty PDF / Corrupt Document Ingestion
    print("\n--- [Test 10] Edge Case: Empty PDF Ingestion ---")
    empty_pdf = io.BytesIO(b"%PDF-1.4\n%%EOF")
    res = client.post("/api/upload", files={"file": ("empty_sample.pdf", empty_pdf, "application/pdf")})
    assert res.status_code == 200
    # Delete the empty test doc
    client.post("/api/delete_document", data={"filename": "empty_sample.pdf"})
    print("  ✓ Handled empty PDF without crash")

    # 11. Document Deletion via API
    print("\n--- [Test 11] POST /api/delete_document ---")
    res = client.post("/api/delete_document", data={"filename": "test_doc.txt"})
    assert res.status_code == 200
    print(f"  ✓ Deletion response: {res.json()['message']}")

    # 12. Edge Case: Deleting Non-existent Document
    print("\n--- [Test 12] Edge Case: Delete Non-existent File ---")
    res = client.post("/api/delete_document", data={"filename": "non_existent_file.pdf"})
    assert res.status_code == 404
    print(f"  ✓ Correctly returned 404 for missing file: {res.json()['detail']}")

    print("\n" + "=" * 70)
    print("🎉 ALL API & EDGE CASE TESTS PASSED PERFECTLY!")
    print("=" * 70)

if __name__ == "__main__":
    test_api_suite()

