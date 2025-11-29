"""Service layer for RAG application - separates business logic from UI."""
import logging
import os
import tempfile
from typing import Optional

import chromadb
import ollama
from chromadb.utils.embedding_functions.ollama_embedding_function import (
    OllamaEmbeddingFunction,
)
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import CrossEncoder
from streamlit.runtime.uploaded_file_manager import UploadedFile

from config import config
from utils import (
    count_tokens,
    format_source_citation,
    sanitize_input,
    truncate_context,
    validate_file_upload,
)

logger = logging.getLogger(__name__)

# System prompt for LLM
SYSTEM_PROMPT = """You are an AI assistant tasked with providing detailed answers based solely on the given context. Your goal is to analyze the information provided and formulate a comprehensive, well-structured response to the question.

Context will be passed as "Context:"
User question will be passed as "Question:"

To answer the question:
1. Thoroughly analyze the context, identifying key information relevant to the question.
2. Organize your thoughts and plan your response to ensure a logical flow of information.
3. Formulate a detailed answer that directly addresses the question, using only the information provided in the context.
4. Ensure your answer is comprehensive, covering all relevant aspects found in the context.
5. If the context doesn't contain sufficient information to fully answer the question, state this clearly in your response.

Format your response as follows:
1. Use clear, concise language.
2. Organize your answer into paragraphs for readability.
3. Use bullet points or numbered lists where appropriate to break down complex information.
4. If relevant, include any headings or subheadings to structure your response.
5. Ensure proper grammar, punctuation, and spelling throughout your answer.
6. Cite your sources using [Source: X, Chunk: Y] format when referencing specific information.

Important: Base your entire response solely on the information provided in the context. Do not include any external knowledge or assumptions not present in the given text."""


class DocumentProcessor:
    """Handles document processing and chunking."""
    
    def __init__(self):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
            separators=["\n\n", "\n", ".", "?", "!", " ", ""],
        )
    
    def process_document(self, uploaded_file: UploadedFile) -> list[Document]:
        """Process uploaded PDF document into chunks.
        
        Args:
            uploaded_file: Uploaded file from Streamlit
            
        Returns:
            List of Document chunks
            
        Raises:
            ValueError: If file processing fails
        """
        validate_file_upload(uploaded_file)
        
        temp_file = tempfile.NamedTemporaryFile("wb", suffix=".pdf", delete=False)
        try:
            temp_file.write(uploaded_file.read())
            temp_file.close()
            
            logger.info(f"Processing document: {uploaded_file.name}")
            loader = PyMuPDFLoader(temp_file.name)
            docs = loader.load()
            
            if not docs:
                raise ValueError("No content extracted from PDF")
            
            chunks = self.text_splitter.split_documents(docs)
            logger.info(f"Created {len(chunks)} chunks from document")
            return chunks
            
        except Exception as e:
            logger.error(f"Error processing document: {e}", exc_info=True)
            raise ValueError(f"Failed to process document: {str(e)}")
        finally:
            if os.path.exists(temp_file.name):
                try:
                    os.unlink(temp_file.name)
                except PermissionError as e:
                    logger.warning(f"Could not delete temp file: {e}")


class VectorStore:
    """Manages vector store operations."""
    
    def __init__(self):
        self._client: Optional[chromadb.PersistentClient] = None
        self._collection: Optional[chromadb.Collection] = None
    
    def _get_client(self) -> chromadb.PersistentClient:
        """Get or create ChromaDB client."""
        if self._client is None:
            self._client = chromadb.PersistentClient(path=config.chromadb_path)
        return self._client
    
    def get_collection(self) -> chromadb.Collection:
        """Get or create vector collection."""
        if self._collection is None:
            client = self._get_client()
            ollama_ef = OllamaEmbeddingFunction(
                url=config.ollama_url,
                model_name=config.ollama_embedding_model,
            )
            self._collection = client.get_or_create_collection(
                name=config.collection_name,
                embedding_function=ollama_ef,
                metadata={"hnsw:space": "cosine"},
            )
        return self._collection
    
    def add_documents(
        self, 
        documents: list[Document], 
        file_name: str,
        batch_size: int = 100
    ) -> int:
        """Add documents to vector store in batches.
        
        Args:
            documents: List of Document objects
            file_name: Source file identifier
            batch_size: Number of documents to process per batch
            
        Returns:
            Number of documents added
        """
        collection = self.get_collection()
        total_added = 0
        
        # Normalize file name for IDs
        normalized_name = file_name.translate(
            str.maketrans({"-": "_", ".": "_", " ": "_"})
        )
        
        # Process in batches for better performance
        for batch_start in range(0, len(documents), batch_size):
            batch = documents[batch_start:batch_start + batch_size]
            batch_docs, batch_metas, batch_ids = [], [], []
            
            for idx, doc in enumerate(batch):
                global_idx = batch_start + idx
                batch_docs.append(doc.page_content)
                batch_metas.append({
                    **doc.metadata,
                    "source": normalized_name,
                    "chunk_index": global_idx
                })
                batch_ids.append(f"{normalized_name}_{global_idx}")
            
            try:
                collection.upsert(
                    documents=batch_docs,
                    metadatas=batch_metas,
                    ids=batch_ids,
                )
                total_added += len(batch)
                logger.info(f"Added batch {batch_start//batch_size + 1}, {len(batch)} documents")
            except Exception as e:
                logger.error(f"Error adding batch: {e}", exc_info=True)
                raise
        
        logger.info(f"Successfully added {total_added} documents to vector store")
        return total_added
    
    def query(
        self, 
        query_text: str, 
        n_results: int = None,
        filter_metadata: Optional[dict] = None
    ) -> dict:
        """Query vector store.
        
        Args:
            query_text: Query string
            n_results: Number of results to return
            filter_metadata: Optional metadata filters
            
        Returns:
            Query results dictionary
        """
        collection = self.get_collection()
        n_results = n_results or config.default_n_results
        
        try:
            where = filter_metadata if filter_metadata else None
            results = collection.query(
                query_texts=[query_text],
                n_results=n_results,
                where=where,
            )
            return results
        except Exception as e:
            logger.error(f"Error querying vector store: {e}", exc_info=True)
            raise ValueError(f"Query failed: {str(e)}")


class Reranker:
    """Handles document re-ranking using cross-encoder."""
    
    def __init__(self):
        self._model: Optional[CrossEncoder] = None
    
    @property
    def model(self) -> CrossEncoder:
        """Lazy load cross-encoder model."""
        if self._model is None:
            logger.info(f"Loading cross-encoder model: {config.cross_encoder_model}")
            self._model = CrossEncoder(config.cross_encoder_model)
        return self._model
    
    def rerank(
        self, 
        query: str, 
        documents: list[str], 
        top_k: int = None
    ) -> tuple[list[str], list[int], list[float]]:
        """Re-rank documents by relevance to query.
        
        Args:
            query: Query text
            documents: List of document texts
            top_k: Number of top documents to return
            
        Returns:
            Tuple of (ranked_documents, indices, scores)
        """
        if not documents:
            return [], [], []
        
        top_k = top_k or config.rerank_top_k
        top_k = min(top_k, len(documents))
        
        try:
            ranks = self.model.rank(query, documents, top_k=top_k)
            
            ranked_docs = []
            ranked_indices = []
            ranked_scores = []
            
            for rank in ranks:
                idx = rank["corpus_id"]
                score = rank["score"]
                ranked_docs.append(documents[idx])
                ranked_indices.append(idx)
                ranked_scores.append(score)
            
            return ranked_docs, ranked_indices, ranked_scores
            
        except Exception as e:
            logger.error(f"Error during re-ranking: {e}", exc_info=True)
            # Fallback: return original order
            return documents[:top_k], list(range(top_k)), [0.0] * top_k


class LLMService:
    """Handles LLM interactions."""
    
    def generate_response(
        self, 
        context: str, 
        question: str,
        include_sources: bool = True
    ):
        """Generate response from LLM with context.
        
        Args:
            context: Retrieved context documents
            question: User question
            include_sources: Whether to include source citations
            
        Yields:
            Response chunks as strings
        """
        # Sanitize inputs
        question = sanitize_input(question)
        
        # Truncate context if needed
        max_context_tokens = config.max_context_length - count_tokens(question) - 200
        context = truncate_context(context, max_context_tokens)
        
        # Format prompt
        user_content = f"Context: {context}\n\nQuestion: {question}"
        
        try:
            response = ollama.chat(
                model=config.ollama_llm_model,
                stream=True,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_content},
                ],
            )
            
            for chunk in response:
                if not chunk.get("done", False):
                    content = chunk.get("message", {}).get("content", "")
                    if content:
                        yield content
                else:
                    break
                    
        except Exception as e:
            logger.error(f"Error calling LLM: {e}", exc_info=True)
            yield f"Error generating response: {str(e)}. Please try again."


class RAGService:
    """Main RAG service orchestrating all components."""
    
    def __init__(self):
        self.document_processor = DocumentProcessor()
        self.vector_store = VectorStore()
        self.reranker = Reranker()
        self.llm_service = LLMService()
    
    def process_and_store_document(self, uploaded_file: UploadedFile) -> int:
        """Process document and store in vector database.
        
        Args:
            uploaded_file: Uploaded PDF file
            
        Returns:
            Number of chunks created
        """
        chunks = self.document_processor.process_document(uploaded_file)
        file_name = uploaded_file.name
        return self.vector_store.add_documents(chunks, file_name)
    
    def answer_question(self, question: str) -> dict:
        """Answer question using RAG pipeline.
        
        Args:
            question: User question
            
        Returns:
            Dictionary with answer, sources, and metadata
        """
        # Step 1: Retrieve relevant documents
        results = self.vector_store.query(question)
        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        ids = results.get("ids", [[]])[0]
        distances = results.get("distances", [[]])[0]
        
        if not documents:
            return {
                "answer": "No relevant documents found in the knowledge base.",
                "sources": [],
                "metadata": {}
            }
        
        # Step 2: Re-rank documents
        ranked_docs, ranked_indices, scores = self.reranker.rerank(
            question, documents
        )
        
        # Step 3: Build context with source information
        context_parts = []
        source_info = []
        
        for idx, doc in enumerate(ranked_docs):
            original_idx = ranked_indices[idx]
            metadata = metadatas[original_idx] if original_idx < len(metadatas) else {}
            source_id = metadata.get("source", "unknown")
            chunk_idx = metadata.get("chunk_index", original_idx)
            
            context_parts.append(doc)
            source_info.append({
                "source": source_id,
                "chunk_index": chunk_idx,
                "score": float(scores[idx]) if idx < len(scores) else 0.0,
                "distance": float(distances[original_idx]) if original_idx < len(distances) else 0.0
            })
        
        context = "\n\n".join(context_parts)
        
        # Step 4: Generate answer
        answer_chunks = []
        for chunk in self.llm_service.generate_response(context, question):
            answer_chunks.append(chunk)
        
        answer = "".join(answer_chunks)
        
        return {
            "answer": answer,
            "sources": source_info,
            "metadata": {
                "num_retrieved": len(documents),
                "num_reranked": len(ranked_docs),
                "query": question
            }
        }

