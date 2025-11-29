"""Advanced RAG services with production-grade features."""
import logging
import os
import tempfile
from typing import Optional

import ollama
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_core.documents import Document
from streamlit.runtime.uploaded_file_manager import UploadedFile

from advanced_rag import (
    AdvancedPromptEngine,
    AdvancedReranker,
    AdvancedVectorStore,
    ContextCompressor,
    ParentChildChunker,
    QueryExpander,
)
from config import config
from utils import (
    count_tokens,
    sanitize_input,
    truncate_context,
    validate_file_upload,
)

logger = logging.getLogger(__name__)


class AdvancedDocumentProcessor:
    """Advanced document processing with semantic chunking."""
    
    def __init__(self):
        self.semantic_chunker = ParentChildChunker(
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap
        )
    
    def process_document(self, uploaded_file: UploadedFile) -> list[Document]:
        """Process document with advanced chunking."""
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
            
            # Use semantic chunking if enabled
            if config.enable_semantic_chunking:
                chunks = self.semantic_chunker.chunk_with_parent_child(docs)
                logger.info(f"Created {len(chunks)} chunks (with parent-child) from document")
            else:
                # Fallback to regular chunking
                from services import DocumentProcessor
                processor = DocumentProcessor()
                chunks = processor.process_document(uploaded_file)
            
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


class AdvancedLLMService:
    """Advanced LLM service with prompt engineering."""
    
    def __init__(self):
        self.prompt_engine = AdvancedPromptEngine()
        self.context_compressor = ContextCompressor()
    
    def generate_response(
        self,
        context: str,
        question: str,
        include_sources: bool = True,
        prompt_template: str = None
    ):
        """Generate response with advanced prompt engineering."""
        question = sanitize_input(question)
        
        # Compress context if enabled
        if config.enable_context_compression:
            max_context_tokens = config.max_context_length - count_tokens(question) - 200
            context = self.context_compressor.compress_context(
                context,
                question,
                max_context_tokens,
                compression_ratio=config.context_compression_ratio
            )
        else:
            # Regular truncation
            max_context_tokens = config.max_context_length - count_tokens(question) - 200
            context = truncate_context(context, max_context_tokens)
        
        # Get prompt template
        template = prompt_template or config.prompt_template
        user_content = self.prompt_engine.get_prompt(context, question, template=template)
        
        # System prompt
        system_prompt = "You are a helpful AI assistant that provides accurate, detailed answers based on the given context."
        
        try:
            response = ollama.chat(
                model=config.ollama_llm_model,
                stream=True,
                messages=[
                    {"role": "system", "content": system_prompt},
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


class AdvancedRAGService:
    """Advanced RAG service with all production features."""
    
    def __init__(self):
        self.document_processor = AdvancedDocumentProcessor()
        self.vector_store = AdvancedVectorStore()
        self.reranker = AdvancedReranker()
        self.llm_service = AdvancedLLMService()
        self.query_expander = QueryExpander()
    
    def process_and_store_document(self, uploaded_file: UploadedFile) -> int:
        """Process and store document with advanced chunking."""
        chunks = self.document_processor.process_document(uploaded_file)
        file_name = uploaded_file.name
        
        # Use advanced vector store
        collection = self.vector_store._get_collection()
        total_added = 0
        
        normalized_name = file_name.translate(
            str.maketrans({"-": "_", ".": "_", " ": "_"})
        )
        
        batch_size = 100
        for batch_start in range(0, len(chunks), batch_size):
            batch = chunks[batch_start:batch_start + batch_size]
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
            except Exception as e:
                logger.error(f"Error adding batch: {e}", exc_info=True)
                raise
        
        # Reset BM25 fitting flag to refit on next query
        self.vector_store.bm25_fitted = False
        
        logger.info(f"Successfully added {total_added} documents to vector store")
        return total_added
    
    def answer_question(
        self,
        question: str,
        use_hybrid: bool = None,
        use_multi_query: bool = None,
        use_query_expansion: bool = None,
        filter_metadata: Optional[dict] = None
    ) -> dict:
        """Answer question using advanced RAG pipeline.
        
        Args:
            question: User question
            use_hybrid: Override config for hybrid search
            use_multi_query: Override config for multi-query
            use_query_expansion: Override config for query expansion
            filter_metadata: Optional metadata filters
            
        Returns:
            Dictionary with answer, sources, and metadata
        """
        use_hybrid = use_hybrid if use_hybrid is not None else config.enable_hybrid_search
        use_multi_query = use_multi_query if use_multi_query is not None else config.enable_multi_query
        use_query_expansion = use_query_expansion if use_query_expansion is not None else config.enable_query_expansion
        
        # Step 1: Query rewriting/expansion
        if use_query_expansion:
            rewritten_query = self.query_expander.rewrite_query(question)
            logger.info(f"Query rewritten: {question} -> {rewritten_query}")
            search_query = rewritten_query
        else:
            search_query = question
        
        # Step 2: Retrieve documents
        if use_multi_query:
            logger.info("Using multi-query retrieval")
            results = self.vector_store.multi_query_search(
                search_query,
                self.query_expander,
                n_results=config.default_n_results,
                use_hybrid=use_hybrid
            )
        elif use_hybrid:
            logger.info("Using hybrid search")
            results = self.vector_store.hybrid_search(
                search_query,
                n_results=config.default_n_results,
                alpha=config.hybrid_search_alpha,
                filter_metadata=filter_metadata
            )
        else:
            logger.info("Using semantic search only")
            collection = self.vector_store._get_collection()
            results = collection.query(
                query_texts=[search_query],
                n_results=config.default_n_results,
                where=filter_metadata,
            )
        
        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        ids = results.get("ids", [[]])[0]
        distances = results.get("distances", [[]])[0]
        
        if not documents:
            return {
                "answer": "No relevant documents found in the knowledge base.",
                "sources": [],
                "metadata": {
                    "query": question,
                    "search_method": "none",
                    "num_retrieved": 0
                }
            }
        
        # Step 3: Re-rank documents
        ranked_docs, ranked_indices, scores = self.reranker.rerank_cross_encoder(
            question, documents, top_k=config.rerank_top_k
        )
        
        # Step 4: Build context with source information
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
                "distance": float(distances[original_idx]) if original_idx < len(distances) else 0.0,
                "chunk_type": metadata.get("chunk_type", "standard")
            })
        
        context = "\n\n".join(context_parts)
        
        # Step 5: Generate answer
        answer_chunks = []
        for chunk in self.llm_service.generate_response(
            context, question, prompt_template=config.prompt_template
        ):
            answer_chunks.append(chunk)
        
        answer = "".join(answer_chunks)
        
        # Determine search method used
        search_method = "multi-query+hybrid" if (use_multi_query and use_hybrid) else \
                       "multi-query" if use_multi_query else \
                       "hybrid" if use_hybrid else \
                       "semantic"
        
        return {
            "answer": answer,
            "sources": source_info,
            "metadata": {
                "num_retrieved": len(documents),
                "num_reranked": len(ranked_docs),
                "query": question,
                "search_query": search_query if use_query_expansion else question,
                "search_method": search_method,
                "query_expanded": use_query_expansion,
                "hybrid_search": use_hybrid,
                "multi_query": use_multi_query
            }
        }

