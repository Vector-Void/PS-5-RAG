from typing import List
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

def split_documents(docs: List[Document], chunk_size: int = 1000, chunk_overlap: int = 200) -> List[Document]:
    """
    Splits loaded documents into smaller text chunks for vector embedding and retrieval.
    Assigns deterministic unique chunk identifiers and preserves source metadata.
    """
    if not docs:
        print("[Chunker] No documents provided to split.")
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", " ", ""]
    )
    raw_chunks = splitter.split_documents(docs)

    enhanced_chunks = []
    chunk_counts_per_doc = {}

    for chunk in raw_chunks:
        if not chunk.page_content or not chunk.page_content.strip():
            continue

        src = chunk.metadata.get("source_name", chunk.metadata.get("source", "Document"))
        page = chunk.metadata.get("page", 1)
        
        # Track chunk index per document page for a deterministic chunk_id
        doc_key = f"{src}_p{page}"
        idx = chunk_counts_per_doc.get(doc_key, 0) + 1
        chunk_counts_per_doc[doc_key] = idx

        chunk_id = f"{src}_p{page}_c{idx}"
        chunk.metadata["chunk_id"] = chunk_id
        chunk.metadata["source_name"] = src
        chunk.metadata["page"] = page
        chunk.metadata["file_type"] = chunk.metadata.get("file_type", "pdf")

        header = f"[Document: {src} | Page: {page}]\n"
        if not chunk.page_content.startswith("[Document:"):
            chunk.page_content = header + chunk.page_content

        enhanced_chunks.append(chunk)

    print(f"[Chunker] Split {len(docs)} document pages into {len(enhanced_chunks)} chunks.")
    return enhanced_chunks
