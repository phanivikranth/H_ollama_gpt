# Migration Guide: new.py → app.py

## Overview
The new architecture separates concerns and improves maintainability, error handling, and performance.

## Key Changes

### 1. **Architecture Refactoring**
- **Before**: All logic in one file (`new.py`)
- **After**: Separated into modules:
  - `config.py`: Configuration management
  - `utils.py`: Utility functions
  - `services.py`: Business logic
  - `app.py`: UI layer

### 2. **Configuration Management**
- **Before**: Hardcoded values
- **After**: Environment variables + config class
- **Migration**: Copy `.env.example` to `.env` and customize

### 3. **Error Handling**
- **Before**: Minimal error handling
- **After**: Comprehensive try-catch with user-friendly messages

### 4. **Model Caching**
- **Before**: Cross-encoder loaded every query
- **After**: Cached in service instance (via session state)

### 5. **Input Validation**
- **Before**: No validation
- **After**: Sanitization and validation for all inputs

### 6. **Token Management**
- **Before**: No token counting
- **After**: Automatic context truncation based on token limits

### 7. **Batch Processing**
- **Before**: All documents added at once
- **After**: Batched processing for better performance

### 8. **Source Citations**
- **Before**: No source tracking
- **After**: Full source metadata and citations

## Migration Steps

1. **Install new dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Set up environment variables** (optional):
   - Copy `.env.example` to `.env`
   - Adjust values as needed

3. **Run the new app**:
   ```bash
   streamlit run app.py
   ```

4. **Migrate existing data** (if needed):
   - The new app uses the same ChromaDB path by default
   - Existing documents should work without re-uploading

## Backward Compatibility

- Same ChromaDB collection name and path
- Same embedding model
- Same chunking strategy (configurable)
- Documents processed with old version are compatible

## Breaking Changes

- Function signatures changed (internal only)
- Some Streamlit UI elements moved/reorganized
- Error messages are now more descriptive

## Performance Improvements

- **Model Loading**: ~2-5 seconds saved per query (cached cross-encoder)
- **Document Processing**: Batch processing for large documents
- **Memory**: Better resource management

## Next Steps

After migration, consider:
1. Testing with your documents
2. Adjusting chunk size/overlap in config
3. Experimenting with different models
4. Adding monitoring/logging

