"""Advanced RAG application with production-grade features."""
import logging

import streamlit as st

from advanced_services import AdvancedRAGService
from config import config
from utils import logger

# Configure page
st.set_page_config(
    page_title=f"{config.app_title} - Advanced",
    page_icon="🚀",
    layout="wide"
)

# Initialize session state
if "rag_service" not in st.session_state:
    st.session_state.rag_service = AdvancedRAGService()
if "conversation_history" not in st.session_state:
    st.session_state.conversation_history = []


def display_error(error: Exception, context: str = ""):
    """Display user-friendly error message."""
    error_msg = f"❌ **Error {context}:** {str(error)}"
    st.error(error_msg)
    logger.error(f"Error {context}: {error}", exc_info=True)


def main():
    """Main application function."""
    st.title(f"{config.app_title} 🚀 Advanced")
    st.markdown("**Production-grade RAG with hybrid search, query expansion, and advanced features**")
    st.markdown("---")
    
    # Sidebar for document upload and settings
    with st.sidebar:
        st.header("📄 Document Management")
        
        uploaded_file = st.file_uploader(
            "Upload PDF Document",
            type=["pdf"],
            accept_multiple_files=False,
            help="Upload a PDF file to add to the knowledge base"
        )
        
        process_button = st.button(
            "Process Document",
            type="primary",
            use_container_width=True
        )
        
        if uploaded_file and process_button:
            with st.spinner("Processing document... This may take a moment."):
                try:
                    progress_bar = st.progress(0)
                    status_text = st.empty()
                    
                    status_text.text("Reading PDF...")
                    progress_bar.progress(20)
                    
                    num_chunks = st.session_state.rag_service.process_and_store_document(
                        uploaded_file
                    )
                    
                    progress_bar.progress(100)
                    status_text.text("Complete!")
                    
                    st.success(f"✅ Successfully processed {num_chunks} chunks from {uploaded_file.name}")
                    logger.info(f"Document processed: {uploaded_file.name}, {num_chunks} chunks")
                    
                except Exception as e:
                    display_error(e, "processing document")
        
        st.markdown("---")
        st.header("⚙️ Advanced Settings")
        
        # RAG Configuration
        with st.expander("🔧 RAG Configuration", expanded=False):
            st.session_state["use_hybrid"] = st.checkbox(
                "Hybrid Search (BM25 + Semantic)",
                value=config.enable_hybrid_search,
                help="Combine keyword and semantic search for better results",
                key="hybrid_config"
            )
            st.session_state["use_multi_query"] = st.checkbox(
                "Multi-Query Retrieval",
                value=config.enable_multi_query,
                help="Generate multiple query variations for better coverage",
                key="multi_config"
            )
            st.session_state["use_query_expansion"] = st.checkbox(
                "Query Expansion",
                value=config.enable_query_expansion,
                help="Rewrite and expand queries for better retrieval",
                key="expand_config"
            )
            st.session_state["use_context_compression"] = st.checkbox(
                "Context Compression",
                value=config.enable_context_compression,
                help="Compress context to preserve most relevant information",
                key="compress_config"
            )
            
            st.session_state["prompt_template"] = st.selectbox(
                "Prompt Template",
                options=["default", "detailed", "concise"],
                index=["default", "detailed", "concise"].index(config.prompt_template),
                help="Choose prompt style for answer generation",
                key="prompt_config"
            )
        
        st.markdown("---")
        st.header("💬 Conversation History")
        
        if st.button("Clear History", use_container_width=True):
            st.session_state.conversation_history = []
            st.rerun()
        
        # Display conversation history
        if st.session_state.conversation_history:
            for i, (question, answer, metadata) in enumerate(reversed(st.session_state.conversation_history[-5:])):
                with st.expander(f"Q: {question[:50]}..." if len(question) > 50 else f"Q: {question}"):
                    st.write("**Question:**", question)
                    st.write("**Answer:**", answer[:200] + "..." if len(answer) > 200 else answer)
                    if metadata:
                        st.caption(f"Method: {metadata.get('search_method', 'unknown')}")
    
    # Main area for Q&A
    st.header("💭 Ask a Question")
    
    # Question input
    question = st.text_area(
        "Enter your question:",
        height=100,
        placeholder="What would you like to know from the documents?",
        help="Ask questions about the content in your uploaded documents"
    )
    
    col1, col2 = st.columns([1, 4])
    with col1:
        submit_button = st.button("Submit", type="primary", use_container_width=True)
    
    # Process question
    if submit_button and question:
        if not question.strip():
            st.warning("Please enter a question.")
            return
        
        with st.spinner("Thinking... This may take a few moments."):
            try:
                # Show progress
                progress_placeholder = st.empty()
                progress_placeholder.text("🔍 Searching documents...")
                
                # Get settings from session state (set by sidebar)
                use_hybrid = st.session_state.get("use_hybrid", config.enable_hybrid_search)
                use_multi_query = st.session_state.get("use_multi_query", config.enable_multi_query)
                use_query_expansion = st.session_state.get("use_query_expansion", config.enable_query_expansion)
                
                # Get answer from RAG service
                result = st.session_state.rag_service.answer_question(
                    question,
                    use_hybrid=use_hybrid,
                    use_multi_query=use_multi_query,
                    use_query_expansion=use_query_expansion
                )
                
                progress_placeholder.text("✍️ Generating answer...")
                
                # Display answer
                st.markdown("### Answer")
                st.write(result["answer"])
                
                # Display search method badge
                search_method = result["metadata"].get("search_method", "unknown")
                method_colors = {
                    "multi-query+hybrid": "🟢",
                    "multi-query": "🔵",
                    "hybrid": "🟡",
                    "semantic": "⚪"
                }
                st.caption(f"{method_colors.get(search_method, '⚪')} Search Method: {search_method.upper()}")
                
                # Display sources
                if result["sources"]:
                    with st.expander("📚 Sources Used", expanded=False):
                        for i, source in enumerate(result["sources"], 1):
                            col1, col2 = st.columns([3, 1])
                            with col1:
                                st.markdown(
                                    f"**Source {i}:** {source['source']} "
                                    f"(Chunk {source['chunk_index']})"
                                )
                                if source.get('chunk_type'):
                                    st.caption(f"Type: {source['chunk_type']}")
                            with col2:
                                st.caption(f"Score: {source['score']:.4f}")
                
                # Display metadata
                with st.expander("🔍 Query Details", expanded=False):
                    metadata = result["metadata"]
                    st.json({
                        "Original Query": metadata.get("query"),
                        "Search Query": metadata.get("search_query", metadata.get("query")),
                        "Search Method": metadata.get("search_method"),
                        "Query Expanded": metadata.get("query_expanded", False),
                        "Hybrid Search": metadata.get("hybrid_search", False),
                        "Multi-Query": metadata.get("multi_query", False),
                        "Documents Retrieved": metadata.get("num_retrieved", 0),
                        "Documents Re-ranked": metadata.get("num_reranked", 0)
                    })
                
                # Save to conversation history
                st.session_state.conversation_history.append(
                    (question, result["answer"], result["metadata"])
                )
                
                progress_placeholder.empty()
                
            except Exception as e:
                display_error(e, "answering question")
                progress_placeholder.empty()
    
    elif submit_button:
        st.warning("Please enter a question before submitting.")
    
    # Footer with feature badges
    st.markdown("---")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.caption("🔍 Hybrid Search")
    with col2:
        st.caption("🔄 Query Expansion")
    with col3:
        st.caption("📊 Multi-Query")
    with col4:
        st.caption(f"🤖 {config.ollama_llm_model}")


if __name__ == "__main__":
    main()

