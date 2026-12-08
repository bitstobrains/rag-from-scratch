# RAG From Scratch: 20 techniques, one free notebook each

Companion code for the **Bits to Brains** RAG series on YouTube.
Start with the overview: **[RAG Explained: 20 Techniques, From Basic to Agentic RAG](https://youtu.be/F90V4bCNmhA)**.

Every notebook runs top to bottom on **free Google Colab** with **free open models**: no API key, no sign-up.
Every notebook ends with the same **scoreboard** (recall@5, answer match, answer F1, time) on the same questions,
so you can see exactly what each technique buys you.

| # | Technique | Level | Notebook | Status |
|---|---|---|---|---|
| 1 | Plain RAG + the scoreboard | 1 · Foundations | [ep01](notebooks/ep01_rag_from_scratch.ipynb) · [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/bitstobrains/rag-from-scratch/blob/main/notebooks/ep01_rag_from_scratch.ipynb) | ✅ live (video: Sat 13 Dec 2026) |
| 2 | Chunking: fixed vs recursive vs semantic | 1 | | next |
| 3 | Embeddings | 1 | | planned |
| 4 | Vector search (HNSW) | 1 | | planned |
| 5 | Keyword search (BM25) | 1 | | planned |
| 6 | Hybrid search (reciprocal rank fusion) | 2 · Better retrieval | | planned |
| 7 | Reranking | 2 | | planned |
| 8 | Metadata filtering & self-query | 2 | | planned |
| 9 | Parent document retrieval | 2 | | planned |
| 10 | Contextual retrieval | 2 | | planned |
| 11 | Late chunking | 2 | | planned |
| 12 | Multi-query & RAG fusion | 3 · Better questions | | planned |
| 13 | HyDE | 3 | | planned |
| 14 | Query decomposition | 3 | | planned |
| 15 | Routing | 3 | | planned |
| 16 | Self-correcting RAG (CRAG, Self-RAG) | 4 · Systems that decide | | planned |
| 17 | Agentic RAG | 4 | | planned |
| 18 | GraphRAG | 4 | | planned |
| 19 | Multimodal RAG (ColPali) | 4 | | planned |
| 20 | Long context & CAG | 4 | | planned |

New notebooks land with each deep-dive video. Watch or star this repo to get them.

## Run one
Click the Colab badge, then **Runtime → Change runtime type → T4 GPU → Run all** (about 10 minutes).
No GPU? Each notebook falls back to a smaller model on CPU.

## What's inside
- `btb_rag.py`: the ~150-line helper every notebook uses (data loading, embedder, FAISS index, generator, scoreboard).
  Each notebook writes its own copy, so it stands alone.
- `notebooks/`: one notebook per technique.

## Credits and licences
- Code: MIT (see LICENSE).
- Data: [rag-datasets/rag-mini-wikipedia](https://huggingface.co/datasets/rag-datasets/rag-mini-wikipedia), CC BY 3.0, text from Wikipedia.
- Models: [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) (MIT), [Qwen3](https://huggingface.co/Qwen) (Apache-2.0). Search: [FAISS](https://github.com/facebookresearch/faiss) (MIT).

Found a bug or want a technique sooner? Open an issue, or comment on the video.
