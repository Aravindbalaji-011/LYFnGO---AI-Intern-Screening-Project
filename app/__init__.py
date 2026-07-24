"""RAG pipeline application package."""

import os

# milvus-lite links faiss and sentence-transformers links torch; on macOS both
# ship their own copy of libomp, and whichever loads second aborts the process
# with "OMP: Error #15: Initializing libomp.dylib, but found libomp.dylib
# already initialized". This is the documented escape hatch, and it has to be
# set before either library is imported — hence the package __init__ rather
# than the module that happens to import them.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

# Stop the two runtimes from each spawning a thread per core and thrashing
# against one another on what are small CPU-bound workloads.
os.environ.setdefault("OMP_NUM_THREADS", "4")

__version__ = "1.0.0"
