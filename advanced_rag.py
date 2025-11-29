"""Advanced RAG techniques for production-grade retrieval."""
import asyncio
import hashlib
import logging
import re
from collections import defaultdict
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple

import chromadb
import ollama
from chromadb.utils.embedding_functions.ollama_embedding_function import (
    OllamaEmbeddingFunction,
)
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import CrossEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from config import config

logger = logging.getLogger(__name__)


class EmbeddingCache:
    """Cache for embeddings to avoid recomputation."""
    
    def __init__(self, max_size: int = 1000):
        self.cache: Dict[str, List[float]] = {}
        self.max_size = max_size
    
    def _hash_text(self, text: str) -> str:
        """Generate hash for text."""
        return hashlib.md5(text.encode()).hexdigest()
    
    def get(self, text: str) -> Optional[List[float]]:
        """Get cached embedding."""
        key = self._hash_text(text)
        return self.cache.get(key)
    
    def set(self, text: str, embedding: List[float]):
        """Cache embedding."""
        if len(self.cache) >= self.max_size:
            # Remove oldest (simple FIFO)
            self.cache.pop(next(iter(self.cache)))
        key = self._hash_text(text)
        self.cache[key] = embedding


class BM25Retriever:
    """BM25 keyword-based retrieval for hybrid search."""
    
    def __init__(self):
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.doc_vectors = None
        self.documents: List[str] = []
    
    def fit(self, documents: List[str]):
        """Fit BM25 on documents."""
        self.documents = documents
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=5000,
            stop_words='english'
        )
        self.doc_vectors = self.vectorizer.fit_transform(documents)
        logger.info(f"BM25 fitted on {len(documents)} documents")
    
    def retrieve(self, query: str, top_k: int = 10) -> List[Tuple[int, float]]:
        """Retrieve top-k documents using BM25."""
        if self.vectorizer is None or self.doc_vectors is None:
            return []
        
        query_vec = self.vectorizer.transform([query])
        similarities = cosine_similarity(query_vec, self.doc_vectors)[0]
        
        # Get top-k indices
        top_indices = similarities.argsort()[-top_k:][::-1]
        results = [(idx, float(similarities[idx])) for idx in top_indices]
        return results


class QueryExpander:
    """Expands queries using LLM for better retrieval."""
    
    def __init__(self, model: str = None):
        self.model = model or config.ollama_llm_model
    
    def expand_query(self, query: str, num_variations: int = 3) -> List[str]:
        """Generate query variations using LLM."""
        prompt = f"""Generate {num_variations} different ways to ask this question, each focusing on different aspects:
        
Original question: {query}

Generate {num_variations} variations that:
1. Use different wording
2. Focus on different aspects
3. Are semantically similar but phrased differently

Return only the variations, one per line, without numbering."""
        
        try:
            response = ollama.chat(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
            )
            variations_text = response["message"]["content"]
            variations = [v.strip() for v in variations_text.split("\n") if v.strip()]
            # Always include original query
            variations.insert(0, query)
            return variations[:num_variations + 1]
        except Exception as e:
            logger.warning(f"Query expansion failed: {e}, using original query")
            return [query]
    
    def rewrite_query(self, query: str) -> str:
        """Rewrite query for better retrieval."""
        prompt = f"""Rewrite this search query to be more effective for information retrieval. 
Make it more specific and include key terms that would appear in relevant documents.

Original query: {query}

Rewritten query:"""
        
        try:
            response = ollama.chat(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
            )
            rewritten = response["message"]["content"].strip()
            # Remove quotes if present
            rewritten = rewritten.strip('"').strip("'")
            return rewritten if rewritten else query
        except Exception as e:
            logger.warning(f"Query rewriting failed: {e}, using original query")
            return query


class ParentChildChunker:
    """Advanced chunking with parent-child relationships."""
    
    def __init__(self, chunk_size: int = None, chunk_overlap: int = None):
        self.chunk_size = chunk_size or config.chunk_size
        self.chunk_overlap = chunk_overlap or config.chunk_overlap
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", ".", "?", "!", " ", ""],
        )
    
    def chunk_with_parent_child(
        self, documents: List[Document]
    ) -> List[Document]:
        """Create chunks with parent-child relationships."""
        all_chunks = []
        
        for doc in documents:
            # Create parent chunk (larger)
            parent_chunks = self.text_splitter.split_documents([doc])
            
            for parent_idx, parent_chunk in enumerate(parent_chunks):
                # Add parent metadata
                parent_chunk.metadata.update({
                    "chunk_type": "parent",
                    "parent_id": f"{doc.metadata.get('source', 'doc')}_p{parent_idx}",
                })
                all_chunks.append(parent_chunk)
                
                # Create child chunks (smaller, more granular)
                child_splitter = RecursiveCharacterTextSplitter(
                    chunk_size=self.chunk_size // 2,
                    chunk_overlap=self.chunk_overlap // 2,
                )
                child_chunks = child_splitter.split_documents([parent_chunk])
                
                for child_idx, child_chunk in enumerate(child_chunks):
                    child_chunk.metadata.update({
                        "chunk_type": "child",
                        "parent_id": parent_chunk.metadata["parent_id"],
                        "child_id": f"{parent_chunk.metadata['parent_id']}_c{child_idx}",
                    })
                    all_chunks.append(child_chunk)
        
        return all_chunks


class AdvancedReranker:
    """Advanced reranking with multiple strategies."""
    
    def __init__(self):
        self.cross_encoder: Optional[CrossEncoder] = None
        self._load_model()
    
    def _load_model(self):
        """Lazy load cross-encoder."""
        if self.cross_encoder is None:
            logger.info(f"Loading cross-encoder: {config.cross_encoder_model}")
            self.cross_encoder = CrossEncoder(config.cross_encoder_model)
    
    def rerank_reciprocal_rank_fusion(
        self,
        query: str,
        semantic_results: List[Tuple[int, float]],
        keyword_results: List[Tuple[int, float]],
        k: int = 60
    ) -> List[Tuple[int, float]]:
        """Combine results using Reciprocal Rank Fusion (RRF)."""
        scores = defaultdict(float)
        
        # Add semantic scores
        for rank, (idx, score) in enumerate(semantic_results, 1):
            scores[idx] += 1 / (k + rank)
        
        # Add keyword scores
        for rank, (idx, score) in enumerate(keyword_results, 1):
            scores[idx] += 1 / (k + rank)
        
        # Sort by combined score
        sorted_results = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return [(idx, score) for idx, score in sorted_results]
    
    def rerank_cross_encoder(
        self,
        query: str,
        documents: List[str],
        top_k: int = None
    ) -> Tuple[List[str], List[int], List[float]]:
        """Re-rank using cross-encoder."""
        if not documents:
            return [], [], []
        
        top_k = top_k or config.rerank_top_k
        top_k = min(top_k, len(documents))
        
        try:
            ranks = self.cross_encoder.rank(query, documents, top_k=top_k)
            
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
            logger.error(f"Cross-encoder reranking failed: {e}")
            return documents[:top_k], list(range(top_k)), [0.0] * top_k


class ContextCompressor:
    """Compress context to fit within token limits while preserving key information."""
    
    def compress_context(
        self,
        context: str,
        query: str,
        max_tokens: int,
        compression_ratio: float = 0.5
    ) -> str:
        """Compress context by extracting most relevant sentences."""
        # Simple sentence-based compression
        sentences = re.split(r'[.!?]+', context)
        sentences = [s.strip() for s in sentences if s.strip()]
        
        # Score sentences by query term overlap
        query_terms = set(query.lower().split())
        sentence_scores = []
        
        for sentence in sentences:
            sentence_terms = set(sentence.lower().split())
            overlap = len(query_terms & sentence_terms)
            sentence_scores.append((sentence, overlap))
        
        # Sort by relevance
        sentence_scores.sort(key=lambda x: x[1], reverse=True)
        
        # Take top sentences
        num_sentences = int(len(sentences) * compression_ratio)
        top_sentences = [s[0] for s in sentence_scores[:num_sentences]]
        
        compressed = ". ".join(top_sentences)
        
        # If still too long, truncate
        from utils import count_tokens, truncate_context
        if count_tokens(compressed) > max_tokens:
            compressed = truncate_context(compressed, max_tokens)
        
        return compressed


class AdvancedVectorStore:
    """Advanced vector store with hybrid search and caching."""
    
    def __init__(self):
        self._client: Optional[chromadb.PersistentClient] = None
        self._collection: Optional[chromadb.Collection] = None
        self.embedding_cache = EmbeddingCache()
        self.bm25_retriever = BM25Retriever()
        self.bm25_fitted = False
        self.all_documents: List[str] = []
        self.all_metadatas: List[dict] = []
    
    def _get_collection(self) -> chromadb.Collection:
        """Get or create collection."""
        if self._collection is None:
            client = chromadb.PersistentClient(path=config.chromadb_path)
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
    
    def _fit_bm25(self):
        """Fit BM25 on all documents in collection."""
        if self.bm25_fitted:
            return
        
        collection = self._get_collection()
        results = collection.get()
        
        if results["documents"]:
            self.all_documents = results["documents"]
            self.all_metadatas = results["metadatas"] or [{}] * len(self.all_documents)
            self.bm25_retriever.fit(self.all_documents)
            self.bm25_fitted = True
            logger.info("BM25 retriever fitted")
    
    def hybrid_search(
        self,
        query: str,
        n_results: int = None,
        alpha: float = 0.5,  # Weight for semantic (1-alpha for keyword)
        filter_metadata: Optional[dict] = None
    ) -> dict:
        """Perform hybrid search combining semantic and keyword search."""
        n_results = n_results or config.default_n_results
        
        # Semantic search
        collection = self._get_collection()
        semantic_results = collection.query(
            query_texts=[query],
            n_results=n_results * 2,  # Get more for fusion
            where=filter_metadata,
        )
        
        semantic_docs = semantic_results.get("documents", [[]])[0]
        semantic_ids = semantic_results.get("ids", [[]])[0]
        semantic_distances = semantic_results.get("distances", [[]])[0]
        
        # Fit BM25 if needed
        self._fit_bm25()
        
        # Keyword search (BM25)
        keyword_results = []
        if self.bm25_fitted and self.all_documents:
            bm25_scores = self.bm25_retriever.retrieve(query, top_k=n_results * 2)
            keyword_results = [
                (self.all_documents[idx], idx, score)
                for idx, score in bm25_scores
            ]
        
        # Combine results using RRF
        if keyword_results and semantic_docs:
            # Create mapping from document text to semantic result index and metadata
            doc_to_semantic_info = {}
            for idx, doc in enumerate(semantic_docs):
                if doc not in doc_to_semantic_info:
                    doc_to_semantic_info[doc] = {
                        'idx': idx,
                        'id': semantic_ids[idx] if idx < len(semantic_ids) else f"sem_{idx}",
                        'distance': semantic_distances[idx] if idx < len(semantic_distances) else 1.0,
                        'metadata': semantic_results.get("metadatas", [[]])[0][idx] if semantic_results.get("metadatas") and idx < len(semantic_results.get("metadatas", [[]])[0]) else {}
                    }
            
            # Create mapping from document text to BM25 rank and score
            # Sort keyword results by score to get ranks
            sorted_keyword = sorted(keyword_results, key=lambda x: x[2], reverse=True)
            doc_to_bm25_info = {}
            for rank, (doc, _, score) in enumerate(sorted_keyword, 1):
                if doc not in doc_to_bm25_info:
                    doc_to_bm25_info[doc] = {'rank': rank, 'score': score}
            
            # Build unified document set
            all_docs_set = set(semantic_docs) | {doc for doc, _, _ in keyword_results}
            
            # Calculate RRF scores for each document
            doc_rrf_scores = {}
            k = 60  # RRF constant
            
            for doc in all_docs_set:
                rrf_score = 0.0
                
                # Add semantic rank contribution
                if doc in doc_to_semantic_info:
                    # Find rank in semantic results (by distance, lower is better)
                    semantic_rank = doc_to_semantic_info[doc]['idx'] + 1  # 1-based
                    rrf_score += 1 / (k + semantic_rank)
                
                # Add BM25 rank contribution
                if doc in doc_to_bm25_info:
                    bm25_rank = doc_to_bm25_info[doc]['rank']
                    rrf_score += 1 / (k + bm25_rank)
                
                doc_rrf_scores[doc] = rrf_score
            
            # Sort by RRF score
            sorted_by_rrf = sorted(doc_rrf_scores.items(), key=lambda x: x[1], reverse=True)
            
            # Get top results, prioritizing semantic results for metadata
            final_docs = []
            final_ids = []
            final_metadatas = []
            final_distances = []
            
            for doc, rrf_score in sorted_by_rrf[:n_results]:
                if doc in doc_to_semantic_info:
                    # Prefer semantic result (has full metadata)
                    info = doc_to_semantic_info[doc]
                    final_docs.append(doc)
                    final_ids.append(info['id'])
                    final_metadatas.append(info['metadata'])
                    final_distances.append(info['distance'])
                elif doc in doc_to_bm25_info:
                    # Use BM25 result, try to find in all_documents for metadata
                    try:
                        doc_idx = self.all_documents.index(doc)
                        final_docs.append(doc)
                        final_ids.append(f"bm25_{doc_idx}")
                        final_metadatas.append(
                            self.all_metadatas[doc_idx] if doc_idx < len(self.all_metadatas) else {}
                        )
                        final_distances.append(1.0 - doc_to_bm25_info[doc]['score'])
                    except ValueError:
                        # Document not found, skip
                        continue
            
            return {
                "documents": [final_docs],
                "ids": [final_ids],
                "metadatas": [final_metadatas],
                "distances": [final_distances],
            }
        else:
            # Fallback to semantic only
            return semantic_results
    
    def multi_query_search(
        self,
        query: str,
        query_expander: QueryExpander,
        n_results: int = None,
        use_hybrid: bool = True
    ) -> dict:
        """Multi-query retrieval with query expansion."""
        # Expand query
        expanded_queries = query_expander.expand_query(query, num_variations=2)
        logger.info(f"Expanded query into {len(expanded_queries)} variations")
        
        # Search with each query
        all_results = []
        for eq in expanded_queries:
            if use_hybrid:
                results = self.hybrid_search(eq, n_results=n_results * 2)
            else:
                collection = self._get_collection()
                results = collection.query(
                    query_texts=[eq],
                    n_results=n_results * 2,
                )
            all_results.append(results)
        
        # Combine and deduplicate
        seen_ids = set()
        combined_docs = []
        combined_ids = []
        combined_metadatas = []
        combined_distances = []
        
        for results in all_results:
            docs = results.get("documents", [[]])[0]
            ids = results.get("ids", [[]])[0]
            metadatas = results.get("metadatas", [[]])[0]
            distances = results.get("distances", [[]])[0]
            
            for doc, doc_id, meta, dist in zip(docs, ids, metadatas, distances):
                if doc_id not in seen_ids:
                    seen_ids.add(doc_id)
                    combined_docs.append(doc)
                    combined_ids.append(doc_id)
                    combined_metadatas.append(meta)
                    combined_distances.append(dist)
        
        # Take top n_results
        n_results = n_results or config.default_n_results
        return {
            "documents": [combined_docs[:n_results]],
            "ids": [combined_ids[:n_results]],
            "metadatas": [combined_metadatas[:n_results]],
            "distances": [combined_distances[:n_results]],
        }


class AdvancedPromptEngine:
    """Advanced prompt engineering with templates and few-shot examples."""
    
    PROMPT_TEMPLATES = {
        "default": """You are an AI assistant providing detailed answers based on the given context.

Context:
{context}

Question: {question}

Instructions:
1. Answer based solely on the provided context
2. If the context doesn't contain enough information, state this clearly
3. Cite sources using [Source: X, Chunk: Y] format
4. Structure your answer with clear paragraphs

Answer:""",
        
        "detailed": """You are an expert AI assistant. Analyze the provided context thoroughly and provide a comprehensive answer.

Context:
{context}

Question: {question}

Provide a detailed answer that:
1. Directly addresses the question
2. Includes relevant details from the context
3. Organizes information logically
4. Cites specific sources
5. Acknowledges limitations if information is incomplete

Answer:""",
        
        "concise": """Answer the question using only the provided context. Be concise and direct.

Context: {context}
Question: {question}

Answer:""",
    }
    
    def get_prompt(
        self,
        context: str,
        question: str,
        template: str = "default",
        few_shot_examples: Optional[List[dict]] = None
    ) -> str:
        """Generate prompt with template and optional few-shot examples."""
        base_prompt = self.PROMPT_TEMPLATES.get(template, self.PROMPT_TEMPLATES["default"])
        
        if few_shot_examples:
            examples_text = "\n\n".join([
                f"Example {i+1}:\nQ: {ex['question']}\nA: {ex['answer']}"
                for i, ex in enumerate(few_shot_examples)
            ])
            prompt = f"{base_prompt}\n\nFew-shot examples:\n{examples_text}"
        else:
            prompt = base_prompt
        
        return prompt.format(context=context, question=question)

