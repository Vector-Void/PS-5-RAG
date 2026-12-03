import os
from typing import List, Dict, Any, Optional
from dotenv import load_dotenv

load_dotenv()

class LangChainRAGPipeline:
    """
    RAG generation pipeline using Groq LLM via LangChain.
    Produces grounded answers strictly based on retrieved context,
    formats citations with document names and page numbers,
    and handles missing API keys and provider outages gracefully.
    """
    def __init__(
        self,
        groq_api_key: Optional[str] = None,
        model_name: Optional[str] = None
    ):
        self.api_key = groq_api_key or os.getenv("GROQ_API_KEY", "").strip()
        self.model_name = model_name or os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
        self.llm = None
        self.rag_chain = None

        if self.api_key:
            self._init_chain()
        else:
            print("[RAGPipeline] Notice: GROQ_API_KEY not configured. LLM generation will be unavailable until key is set.")

    def _init_chain(self):
        """Initializes LangChain ChatGroq and LCEL prompt chain."""
        try:
            from langchain_groq import ChatGroq
            from langchain_core.prompts import PromptTemplate
            from langchain_core.output_parsers import StrOutputParser

            self.llm = ChatGroq(
                groq_api_key=self.api_key,
                model_name=self.model_name,
                temperature=0.2,
                max_tokens=1024
            )

            prompt_template = """You are an academic study assistant helping a student understand their textbook documents.
Answer the user's question accurately and objectively using ONLY the provided document context below.
Rules:
1. Base your answer strictly on the facts present in the Document Context. Do not invent or assume information.
2. If the context does not contain enough information to answer the question, state: "The provided documents do not contain sufficient information to answer this question."
3. Whenever relevant, cite the specific document name and page number.

Document Context:
{context}

User Question:
{question}

Grounded Answer:"""

            prompt = PromptTemplate(
                template=prompt_template,
                input_variables=["context", "question"]
            )

            self.rag_chain = prompt | self.llm | StrOutputParser()
            print(f"[RAGPipeline] Initialized ChatGroq with model: {self.model_name}")
        except Exception as err:
            print(f"[RAGPipeline] Warning: Could not initialize ChatGroq chain: {err}")
            self.llm = None
            self.rag_chain = None

    def build_context(self, chunks: List[Dict[str, Any]]) -> str:
        """Formats retrieved chunks into a clear context block for the LLM."""
        if not chunks:
            return ""

        context_parts = []
        for i, chunk in enumerate(chunks, start=1):
            meta = chunk.get("metadata", {})
            src = meta.get("source_name", meta.get("source", "Document"))
            page = meta.get("page", 1)
            text = chunk.get("text", "")
            context_parts.append(f"[Source {i}: {src} | Page: {page}]\n{text}")

        return "\n\n".join(context_parts)

    def generate_answer(self, query: str, chunks: List[Dict[str, Any]]) -> str:
        """
        Generates an answer using the provided chunks.
        If GROQ_API_KEY is missing or the API call fails, returns a clear, helpful message.
        """
        if not chunks:
            return "No relevant information found in the uploaded documents. Please ensure documents are uploaded and indexed."

        context = self.build_context(chunks)

        if not self.api_key:
            # Fallback when no API key is provided
            return (
                "⚠️ GROQ_API_KEY is not configured in .env.\n\n"
                "The system successfully retrieved the relevant source passages below, but answer synthesis requires a Groq API key.\n\n"
                "To enable answer generation, set your free GROQ_API_KEY in the `.env` file."
            )

        # Lazy retry initialization if chain wasn't ready
        if not self.rag_chain:
            self._init_chain()

        if not self.rag_chain:
            return "Error: Language model chain is currently unavailable. Please check your GROQ_API_KEY and model configuration."

        try:
            answer = self.rag_chain.invoke({
                "context": context,
                "question": query
            })
            return str(answer).strip()
        except Exception as err:
            print(f"[RAGPipeline] Groq API call error: {err}")
            return f"Error communicating with Groq API: {err}. Please verify your API key and model quota."
