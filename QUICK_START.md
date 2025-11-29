# Quick Start Guide

## Installation

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Ensure Ollama is running**:
   ```bash
   # Make sure Ollama is installed and running
   # Check if models are available:
   ollama list
   
   # If models are missing, pull them:
   ollama pull nomic-embed-text
   ollama pull llama3.2:3b
   ```

## Running the Application

### Option 1: Use the Improved App (Recommended)
```bash
streamlit run app.py
```

### Option 2: Use the Original App
```bash
streamlit run new.py
```

## Configuration

### Environment Variables (Optional)

Create a `.env` file in the project root:

```env
# Model Configuration
OLLAMA_LLM_MODEL=llama3.2:3b
OLLAMA_EMBEDDING_MODEL=nomic-embed-text:latest

# Chunking Configuration
CHUNK_SIZE=1000
CHUNK_OVERLAP=200

# Retrieval Configuration
DEFAULT_N_RESULTS=10
RERANK_TOP_K=3
```

Or set them directly:
```bash
export OLLAMA_LLM_MODEL=llama3.2:3b
export CHUNK_SIZE=1000
```

## Usage Workflow

1. **Upload a PDF**:
   - Click "Upload PDF Document" in the sidebar
   - Select your PDF file
   - Click "Process Document"
   - Wait for processing to complete

2. **Ask Questions**:
   - Enter your question in the text area
   - Click "Submit"
   - View the answer and sources

3. **Review Sources**:
   - Expand "Sources Used" to see which documents were used
   - Check relevance scores
   - Review query details

## Troubleshooting

### "Connection refused" error
- Ensure Ollama is running: `ollama serve`
- Check if the URL in config matches your Ollama instance

### "Model not found" error
- Pull the required models: `ollama pull <model-name>`
- Check model names in config match available models

### Slow performance
- Reduce `DEFAULT_N_RESULTS` in config
- Reduce `CHUNK_SIZE` for faster processing
- Use smaller LLM model

### Memory issues
- Reduce `CHUNK_SIZE` and `CHUNK_OVERLAP`
- Process documents in smaller batches
- Use lighter embedding model

## Performance Tips

1. **First Query**: May be slower due to model loading
2. **Subsequent Queries**: Faster due to caching
3. **Large Documents**: Consider splitting into multiple PDFs
4. **Batch Processing**: Process multiple documents at once (future feature)

## Next Steps

- Read `IMPROVEMENTS.md` for detailed improvement plan
- Check `MIGRATION_GUIDE.md` if migrating from old version
- Review `README_IMPROVEMENTS.md` for implementation details

