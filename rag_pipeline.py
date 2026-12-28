# Core imports
import os
import json
import warnings
from typing import List, Dict, Any, Optional

import rag_security

import pandas as pd
import numpy as np

# LangChain
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_core.documents import Document

# Configuration
IS_OLLAMA_IN_USE=True

# Model Configuration
EMBEDDING_MODEL = "nomic-embed-text"
LLM_MODEL = "llama3.2"  # Cost-effective for RAG

# RAG Configuration
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
TOP_K = 4
COLLECTION_NAME = "rag_demo"

class RAGPipeline:
    """
    Production-grade RAG Pipeline with ChromaDB
    """
    
    def __init__(
        self,
        embedding_model: str = EMBEDDING_MODEL,
        llm_model: str = LLM_MODEL,
        chunk_size: int = CHUNK_SIZE,
        chunk_overlap: int = CHUNK_OVERLAP,
        top_k: int = TOP_K,
        role: str = "employee",  # must come from your authentication layer, never from the question
        persist_directory: str = "./chroma_db",
        collection_name: str = COLLECTION_NAME,
        audit_path: str = "logs/rag_audit.jsonl",
        embeddings=None,
        llm=None
    ):
        self.role = role
        self.persist_directory = persist_directory
        self.audit_path = audit_path
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.top_k = top_k
        self.collection_name = collection_name
        
        # Initialize components
        self.embeddings = embeddings or (OllamaEmbeddings(model=embedding_model) if IS_OLLAMA_IN_USE else OpenAIEmbeddings(model=embedding_model))
        self.llm = llm or (ChatOllama(model=llm_model) if IS_OLLAMA_IN_USE else ChatOpenAI(model=llm_model, temperature=0))

        if any(os.getenv(v, "").lower() == "true" for v in ("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2")):
            print("⚠️  LangSmith tracing is on: prompts and documents are sent to an external service")

        # Vector store (initialized when documents are loaded)
        self.vectorstore = None
        self.retriever = None
        
        print(f"✅ RAG Pipeline initialized")
        print(f"   - Embedding Model: {embedding_model}")
        print(f"   - LLM Model: {llm_model}")
        print(f"   - Chunk Size: {chunk_size}")
        print(f"   - Top-K: {top_k}")
    
    def _open_store(self):
        return Chroma(
            collection_name=self.collection_name,
            embedding_function=self.embeddings,
            persist_directory=self.persist_directory
        )

    def load_documents(self, documents: List[Dict[str, str]]) -> int:
        """
        Screen, redact and label documents, then REPLACE the collection with them.
        Each document may set "access": public, internal (default) or restricted.
        """
        from langchain_text_splitters import RecursiveCharacterTextSplitter
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""]
        )

        clean, quarantined = rag_security.prepare_documents(documents)
        docs = [Document(page_content=d["content"], metadata={"title": d["title"], "access": d["access"]})
                for d in clean]
        splits = {rag_security.chunk_id(c.page_content, c.metadata): c
                  for c in text_splitter.split_documents(docs)}
        print(f"📄 Split {len(docs)} documents into {len(splits)} chunks")
        if quarantined:
            print(f"⚠️  Quarantined {len(quarantined)} suspicious document(s): {quarantined}")

        # Rebuild, so removed or poisoned documents do not linger and re-runs do not duplicate.
        self._open_store().delete_collection()
        self.vectorstore = self._open_store()
        if splits:
            self.vectorstore.add_documents(list(splits.values()), ids=list(splits))

        rag_security.audit(self.audit_path, "ingest", documents=len(docs), chunks=len(splits),
                           quarantined=quarantined)
        print(f"✅ Vector store created with {len(splits)} chunks")
        return len(splits)

    def retrieve(self, query: str) -> List[str]:
        """
        Return only chunks this role may read. Fails closed: any problem returns no context.
        """
        allowed = rag_security.ROLE_ACCESS.get(self.role, [])
        if not allowed:
            return []
        try:
            query = rag_security.check_question(query)
            self.vectorstore = self._open_store()
            # The filter runs inside the vector search, so forbidden chunks are never returned.
            docs = self.vectorstore.similarity_search(
                query, k=self.top_k, filter={"access": {"$in": allowed}}
            )
        except Exception as e:
            print(f"❌ Retrieval failed: {type(e).__name__}")
            return []
        contexts = rag_security.safe_contexts([doc.page_content for doc in docs])
        rag_security.audit(self.audit_path, "retrieve", role=self.role, returned=len(contexts),
                           screened_out=len(docs) - len(contexts))
        return contexts

    def generate(self, query: str, contexts: List[str]) -> str:
        """
        Generate an answer from the context. Input, context and output are all checked here.
        """
        try:
            query = rag_security.check_question(query)
        except rag_security.BlockedInput:
            return rag_security.BLOCKED
        contexts = rag_security.safe_contexts(contexts)
        if not contexts:
            return rag_security.NO_ANSWER
        response = self.llm.invoke(rag_security.build_messages(query, contexts))
        return rag_security.check_answer(response.content)

    def query(self, question: str) -> Dict[str, Any]:
        """
        Full RAG pipeline: retrieve + generate
        Returns dict with question, contexts, and answer for RAGAS evaluation
        """
        try:
            question = rag_security.check_question(question)
        except rag_security.BlockedInput as e:
            rag_security.audit(self.audit_path, "blocked", role=self.role, reason=str(e))
            return {"question": "[blocked]", "contexts": [], "answer": rag_security.BLOCKED}

        contexts = self.retrieve(question)
        answer = self.generate(question, contexts)

        return {
            "question": question,
            "contexts": contexts,
            "answer": answer
        }
