import os
import hashlib
from pathlib import Path
from typing import List, Dict, Any, Optional
from langchain_community.document_loaders import PyPDFLoader, PyMuPDFLoader, TextLoader
from langchain_core.documents import Document

def compute_file_hash(file_path: Path) -> str:
    """Computes SHA-256 hash of a file for duplicate detection."""
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(8192):
            hasher.update(chunk)
    return hasher.hexdigest()

def load_pdf_file(file_path: Path) -> List[Document]:
    """
    Extracts text from a single PDF file with error handling for empty,
    invalid, or scanned documents.
    """
    file_name = file_path.name
    if not file_path.exists() or file_path.stat().st_size == 0:
        print(f"[Loader] Warning: '{file_name}' is empty or does not exist.")
        return []

    docs: List[Document] = []

    # 1. Try PyMuPDFLoader first (fast and robust)
    try:
        loader = PyMuPDFLoader(str(file_path))
        docs = loader.load()
    except Exception as mu_err:
        # 2. Fallback to PyPDFLoader
        try:
            loader = PyPDFLoader(str(file_path))
            docs = loader.load()
        except Exception as py_err:
            print(f"[Loader] Error: Could not extract text from '{file_name}': {mu_err} / {py_err}")
            return []

    if not docs:
        print(f"[Loader] Warning: No pages found in '{file_name}'.")
        return []

    # Check if digital text layer is present
    total_text_len = sum(len(d.page_content.strip()) for d in docs)
    if total_text_len < 50:
        print(f"[Loader] '{file_name}' appears scanned/image-only (<50 characters text). Attempting OCR fallback...")
        try:
            import fitz
            from rapidocr_onnxruntime import RapidOCR

            ocr = RapidOCR()
            doc_fitz = fitz.open(str(file_path))
            ocr_docs = []
            for page_idx, page in enumerate(doc_fitz):
                pix = page.get_pixmap(dpi=150)
                img_bytes = pix.tobytes("png")
                result, _ = ocr(img_bytes)
                page_text = "\n".join([line[1] for line in result]) if result else ""

                doc_item = Document(
                    page_content=page_text,
                    metadata={
                        "source_name": file_name,
                        "file_type": "pdf",
                        "page": page_idx + 1,
                        "total_pages": len(doc_fitz)
                    }
                )
                ocr_docs.append(doc_item)

            print(f"[Loader] OCR completed for '{file_name}' ({len(ocr_docs)} pages).")
            return ocr_docs
        except ImportError:
            print(f"[Loader] OCR libraries (rapidocr-onnxruntime / fitz) not available. Returning raw extracted pages.")
        except Exception as ocr_err:
            print(f"[Loader] OCR fallback failed for '{file_name}': {ocr_err}")

    # Standardize metadata across extracted documents
    for idx, doc in enumerate(docs):
        doc.metadata["source_name"] = file_name
        doc.metadata["file_type"] = "pdf"
        current_page = doc.metadata.get("page", idx)
        if isinstance(current_page, int):
            doc.metadata["page"] = current_page + 1

    return docs

def load_text_file(file_path: Path) -> List[Document]:
    """Extracts text from a plain text file."""
    file_name = file_path.name
    try:
        loader = TextLoader(str(file_path), encoding="utf-8")
        docs = loader.load()
        for doc in docs:
            doc.metadata["source_name"] = file_name
            doc.metadata["file_type"] = "txt"
            doc.metadata["page"] = 1
        return docs
    except Exception as err:
        print(f"[Loader] Failed reading text file '{file_name}': {err}")
        return []

def load_document_file(file_path: Path) -> List[Document]:
    """Loads a single file (PDF or TXT) and returns LangChain Documents."""
    ext = file_path.suffix.lower()
    if ext == ".pdf":
        return load_pdf_file(file_path)
    elif ext == ".txt":
        return load_text_file(file_path)
    else:
        print(f"[Loader] Unsupported file format: {file_path.name}")
        return []

def load_all_documents(folder_path: str) -> List[Document]:
    """
    Loads all supported documents from the target directory.
    Identifies and handles duplicate files automatically.
    """
    all_docs: List[Document] = []
    folder = Path(folder_path)

    if not folder.exists():
        print(f"[Loader] Folder '{folder_path}' does not exist.")
        return all_docs

    seen_hashes = {}
    files = sorted([f for f in folder.glob("**/*") if f.is_file()])
    print(f"[Loader] Found {len(files)} total files in '{folder_path}'.")

    for file_path in files:
        ext = file_path.suffix.lower()
        if ext not in [".pdf", ".txt"]:
            continue

        # Check for duplicates by content hash
        try:
            fhash = compute_file_hash(file_path)
            if fhash in seen_hashes:
                print(f"[Loader] Skipping duplicate file '{file_path.name}' (matches '{seen_hashes[fhash]}').")
                continue
            seen_hashes[fhash] = file_path.name
        except Exception:
            pass

        loaded = load_document_file(file_path)
        if loaded:
            all_docs.extend(loaded)
            print(f"  ✓ Loaded '{file_path.name}' ({len(loaded)} pages/sections)")

    print(f"[Loader] Finished loading: {len(all_docs)} total document pages/sections.")
    return all_docs
