"""Improved RAG application with better architecture and error handling."""
import logging
import traceback

import streamlit as st

from config import config
from services import RAGService
from utils import logger

# Configure page
st.set_page_config(
    page_title=config.app_title,
    page_icon="🤖",
    layout="wide"
)

# Initialize session state
if "rag_service" not in st.session_state:
    st.session_state.rag_service = RAGService()
if "conversation_history" not in st.session_state:
    st.session_state.conversation_history = []


def display_error(error: Exception, context: str = ""):
    """Display user-friendly error message."""
    error_msg = f"❌ **Error {context}:** {str(error)}"
    st.error(error_msg)
    logger.error(f"Error {context}: {error}", exc_info=True)


def main():
    """Main application function."""
    st.title(config.app_title)
    st.markdown("---")
    
    # Sidebar for document upload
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
        st.header("💬 Conversation History")
        
        if st.button("Clear History", use_container_width=True):
            st.session_state.conversation_history = []
            st.rerun()
        
        # Display conversation history
        if st.session_state.conversation_history:
            for i, (question, answer) in enumerate(reversed(st.session_state.conversation_history[-5:])):
                with st.expander(f"Q: {question[:50]}..." if len(question) > 50 else f"Q: {question}"):
                    st.write("**Question:**", question)
                    st.write("**Answer:**", answer[:200] + "..." if len(answer) > 200 else answer)
    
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
                
                # Get answer from RAG service
                result = st.session_state.rag_service.answer_question(question)
                
                progress_placeholder.text("✍️ Generating answer...")
                
                # Display answer
                st.markdown("### Answer")
                st.write(result["answer"])
                
                # Display sources
                if result["sources"]:
                    with st.expander("📚 Sources Used", expanded=False):
                        for i, source in enumerate(result["sources"], 1):
                            st.markdown(
                                f"**Source {i}:** {source['source']} "
                                f"(Chunk {source['chunk_index']})"
                            )
                            st.caption(f"Relevance Score: {source['score']:.4f}")
                
                # Display metadata
                with st.expander("🔍 Query Details", expanded=False):
                    st.json(result["metadata"])
                
                # Save to conversation history
                st.session_state.conversation_history.append(
                    (question, result["answer"])
                )
                
                progress_placeholder.empty()
                
            except Exception as e:
                display_error(e, "answering question")
                progress_placeholder.empty()
    
    elif submit_button:
        st.warning("Please enter a question before submitting.")
    
    # Footer
    st.markdown("---")
    st.caption(f"Using {config.ollama_llm_model} for generation | "
               f"{config.ollama_embedding_model} for embeddings")


if __name__ == "__main__":
    main()

