# 💾 Embedding Cache System Guide

## Overview

The notebook now includes an **intelligent caching system** that saves and reuses document embeddings, dramatically reducing computation time on subsequent runs.

## What Gets Cached?

When you run the notebook for the first time, it creates and saves:

1. **Document Embeddings** (`fiqa_embeddings.npy`) - ~70 MB
   - Dense vector representations of all 49,607 documents
   - Shape: (49607, 384) for MiniLM model
   
2. **Document IDs** (`fiqa_doc_ids.pkl`) - ~1 MB
   - List of document identifiers for lookup
   
3. **Document Texts** (`fiqa_doc_texts.pkl`) - ~30 MB
   - Original text for each document
   
4. **FAISS Index** (`fiqa_faiss.index`) - ~70 MB
   - Optimized search structure for fast retrieval

**Total Cache Size**: ~170 MB

## Time Savings

| Operation | First Run (No Cache) | Subsequent Runs (With Cache) |
|-----------|---------------------|------------------------------|
| Encode Documents | ~3-5 minutes | **< 1 second** ✨ |
| Build FAISS Index | ~10 seconds | **< 1 second** ✨ |
| **Total Savings** | - | **~3-5 minutes per run** |

## Cache Location

```
c:\new\NewDrive\Coding\AI DA\mt-rag-benchmark-work\
└── embeddings_cache/
    ├── fiqa_embeddings.npy
    ├── fiqa_doc_ids.pkl
    ├── fiqa_doc_texts.pkl
    └── fiqa_faiss.index
```

## How It Works

### First Run (Cache Miss)
```python
# 1. Encode all documents
for i in range(0, len(doc_texts), batch_size):
    embeddings = retriever.encode(batch)  # Slow: ~3-5 min
    
# 2. Build FAISS index
index = faiss.IndexFlatIP(dimension)
index.add(embeddings)

# 3. Save everything to cache
np.save("embeddings.npy", embeddings)
faiss.write_index(index, "faiss.index")
```

### Subsequent Runs (Cache Hit)
```python
# 1. Load from disk - FAST! < 1 second
embeddings = np.load("embeddings.npy")
index = faiss.read_index("faiss.index")

# 2. Ready to go immediately!
results = index.search(query_embedding, k=5)
```

## When to Clear Cache

You should clear and rebuild the cache when:

1. **Switching corpus** (e.g., from FiQA to ClapNQ)
2. **Changing retriever model** (e.g., from MiniLM to BGE)
3. **Updating corpus data** (new documents added)
4. **Debugging** (cache corruption suspected)

### How to Clear Cache

**Option 1**: Use the notebook cell
```python
# Uncomment in the cache management cell
import shutil
if CACHE_DIR.exists():
    shutil.rmtree(CACHE_DIR)
```

**Option 2**: Manual deletion
```powershell
# In PowerShell
Remove-Item -Recurse "c:\new\NewDrive\Coding\AI DA\mt-rag-benchmark-work\embeddings_cache"
```

## Extending to Other Corpora

To add caching for other corpora (ClapNQ, Govt, Cloud):

```python
# Modify cache file names based on corpus
CORPUS_NAME = "clapnq"  # or "govt", "cloud"
EMBEDDINGS_FILE = CACHE_DIR / f"{CORPUS_NAME}_embeddings.npy"
DOC_IDS_FILE = CACHE_DIR / f"{CORPUS_NAME}_doc_ids.pkl"
DOC_TEXTS_FILE = CACHE_DIR / f"{CORPUS_NAME}_doc_texts.pkl"
FAISS_INDEX_FILE = CACHE_DIR / f"{CORPUS_NAME}_faiss.index"
```

Each corpus gets its own cached files, allowing you to switch between them without rebuilding.

## Best Practices

### ✅ DO:
- Let the cache build on first run
- Keep cache directory on fast storage (SSD)
- Verify cache info using the management cell
- Use cache when running experiments multiple times

### ❌ DON'T:
- Delete cache directory manually while notebook is running
- Share cache files between different retriever models
- Assume cache is valid after corpus updates
- Mix cache files from different corpora

## Cache Validation

The notebook automatically validates cache by checking:
1. All 4 files exist
2. Files are readable
3. Dimensions match expected values

If validation fails, it automatically rebuilds from scratch.

## Memory Considerations

### Loading Cache into Memory:
- **Embeddings**: ~200 MB in RAM (float32)
- **FAISS Index**: ~200 MB in RAM
- **Document texts**: ~100 MB in RAM
- **Total**: ~500 MB RAM usage

This is reasonable for modern systems (8GB+ RAM).

### For Large Corpora (100k+ documents):
Consider using:
- **FAISS compressed indices**: `IndexIVFFlat` or `IndexHNSW`
- **Memory-mapped arrays**: Load embeddings on-demand
- **Distributed indexing**: Split corpus across multiple indices

## Troubleshooting

### "FileNotFoundError" when loading cache
**Cause**: Cache was partially created or corrupted  
**Solution**: Clear cache and rebuild

### "Shape mismatch" error
**Cause**: Changed retriever model without clearing cache  
**Solution**: Clear cache and rebuild with new model

### "Out of memory" error
**Cause**: System doesn't have enough RAM  
**Solution**: 
- Close other applications
- Use a smaller batch size for encoding
- Consider using a smaller corpus subset

### Cache loads but retrieval gives weird results
**Cause**: Cache from different corpus/model  
**Solution**: Clear cache and rebuild

## Performance Tips

1. **Pre-warm cache** on first setup, then iterate on generation/evaluation
2. **Version your cache** if experimenting with multiple retriever models
3. **Backup cache** before major experiments (cache rebuild takes time)
4. **Monitor disk space** - multiple corpus caches can use GBs

## Example: Multi-Corpus Workflow

```python
# Setup cache for all corpora once
corpora = ['fiqa', 'clapnq', 'govt', 'cloud']

for corpus_name in corpora:
    print(f"\nBuilding cache for {corpus_name}...")
    # Load corpus
    # Build embeddings
    # Save to cache with corpus-specific filenames
    
# Now you can quickly switch between corpora!
```

---

**💡 Pro Tip**: The first run might feel slow, but every subsequent run will be lightning fast. The time investment pays off quickly when running multiple experiments!
