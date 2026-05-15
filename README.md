# RAG (Retrieval-Augmented Generation) ChatBot

[![CI](https://github.com/umbertogriffo/rag-chatbot/workflows/CI/badge.svg)](https://github.com/umbertogriffo/rag-chatbot/actions/workflows/ci.yaml)
[![pre-commit](https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit)](https://github.com/pre-commit/pre-commit)
[![Code style: Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

Check out the todo list for upcoming improvements [here](notes/todo.md).

> [!IMPORTANT]
> Disclaimer:
> The code has been tested on:
>   * `Ubuntu 22.04.2 LTS` running on a Lenovo Legion 5 Pro with twenty `12th Gen Intel® Core™ i7-12700H` and
      an `NVIDIA GeForce RTX 3060`.
>   * `MacOS Sonoma 14.3.1` running on a MacBook Pro M1 (2020).
>
> If you're on a different OS or hardware and can't load the models, check the official Llama Cpp Python
> GitHub [issue tracker](https://github.com/abetlen/llama-cpp-python/issues).

> [!WARNING]
> - `llama_cpp_python` won't use the `GPU` on `M1` if you're running an `x86` build of `Python`. More
    info [here](https://github.com/abetlen/llama-cpp-python/issues/756#issuecomment-1870324323).
> - Keep in mind that large language models can sometimes produce hallucinations or incorrect information.

> [!NOTE]
> Before buying hardware to run local LLMs, these benchmarks are worth reading:
> - [Performance of llama.cpp on Nvidia CUDA](https://github.com/ggml-org/llama.cpp/discussions/15013)
> - [Performance of llama.cpp on Apple Silicon M-series](https://github.com/ggml-org/llama.cpp/discussions/4167)
>
> **Decision model:**
> - `Memory capacity` is the primary constraint. Check if your model fits in memory (with quantization) at https://www.canirun.ai/.
> - `Memory bandwidth` is what drives speed (tokens/sec). Make sure the bandwidth gives you acceptable throughput.
> - If neither works, upgrade hardware or optimize the model.
>
> For example, a second-hand Mac Studio M2 Max with at least 64GB RAM is often a better buy than the M4 Pro —
> 400Gbps of memory bandwidth vs just 273Gbps.

## Table of Contents

- [Introduction](#introduction)
- [Prerequisites](#prerequisites)
    - [Install Poetry](#install-poetry)
- [Bootstrap Environment](#bootstrap-environment)
    - [How to use the make file](#how-to-use-the-make-file)
    - [Environment](#environment)
- [Using the Open-Source LLMs/Embedding Models Locally](#using-the-open-source-llmsembedding-models-locally)
    - [Supported LLMs Models](#supported-llms-models)
    - [Supported Embedding Models](#supported-embedding-models)
- [Supported Response Synthesis strategies](#supported-response-synthesis-strategies)
- [Build the memory index](#build-the-memory-index)
- [Run the Chatbot](#run-the-chatbot)
- [References](#references)

## Introduction

This project combines [llama.cpp](https://github.com/abetlen/llama-cpp-python) and [Chroma](https://github.com/chroma-core/chroma) to build two things:

* A **Conversation-aware Chatbot** — a ChatGPT-like experience running entirely on your machine.
* A **RAG ChatBot** — feed it a collection of Markdown files and it answers questions grounded in that content.

![rag-chatbot-architecture-1.png](images/rag-chatbot-architecture-1.png)

> [!NOTE]
> We pulled and refactored the `RecursiveCharacterTextSplitter` class from `LangChain` to chunk Markdown files
> cleanly, without adding LangChain as a dependency.

The **Memory Builder** loads Markdown pages from the `docs` folder, splits them into smaller sections, computes embeddings using [Semantic Search](https://sbert.net/examples/sentence_transformer/applications/semantic-search/README.html) models from [Sentence Transformers](https://sbert.net/index.html), and stores them in [Chroma](https://github.com/chroma-core/chroma) for retrieval later.

When a question comes in, the chatbot doesn't just search directly — it first rewrites the query using an LLM to improve retrieval quality, then fetches the most relevant sections and uses them as context to generate the final answer. Chat history is also preserved so the bot can reference previous exchanges for more accurate follow-up responses.

To handle context overflows gracefully, two strategies are available:

* `Create And Refine the Context`: processes retrieved content sequentially, refining the answer at each step.
    * ![create-and-refine-the-context.png](images/create-and-refine-the-context.png)
* `Hierarchical Summarization of Context`: generates an answer for each relevant section independently, then combines them top-down.
    * ![hierarchical-summarization.png](images/hierarchical-summarization.png)

The Memory Builder updates the vector database incrementally — when a document changes, only its affected chunks are updated rather than rebuilding the entire index. This is handled through three mechanisms:

- **Document-level metadata tracking**: every chunk is tagged with a source doc ID and version hash. When a doc changes, only that doc's chunks are regenerated, old ones removed by metadata filter, and new ones inserted — far cheaper than a full rebuild.
- **Incremental ingestion pipeline**: the pipeline diffs source docs against what's already indexed using version hashes. Only changed or new docs get processed, keeping compute costs manageable as the corpus grows.
- **Handling deletions**: a separate mapping table (`doc_id → chunk_ids`) in a `SQLite` db lets the system precisely target what to remove without scanning the whole store.

> [!IMPORTANT]
> One caveat: if you ever switch embedding models, you'll need to rebuild the index from scratch — vector spaces are not compatible across models. Plan for this early.

## Prerequisites

* Python 3.12+
* GPU supporting CUDA 12.4+
* Poetry 2.3.0

For the UI:
* Node 22.12+
* Yarn 1.22+

### Install Poetry

Install Poetry with `pipx` by following this [link](https://python-poetry.org/docs/#installing-with-pipx).

Use the version of Poetry defined [here](https://github.com/umbertogriffo/rag-chatbot/blob/main/version/poetry).

To upgrade or downgrade an existing Poetry installation:

```
poetry self update <version>
```

or with `pipx`:

```
pipx install poetry==<version> --force
```

## Bootstrap Environment

A makefile handles dependency installation and service startup.

### How to use the make file

> [!IMPORTANT]
> Always run `Setup` first (or after `Clean`).

* Check: ```make check```
    * Verifies that `which pip3` and `which python3` point to the right paths.
* Setup:
    * Setup with NVIDIA CUDA acceleration: ```make setup_cuda```
        * Creates an environment and installs all dependencies with NVIDIA CUDA acceleration.
    * Setup with Metal GPU acceleration: ```make setup_metal```
        * Creates an environment and installs all dependencies with Metal GPU acceleration (macOS only).
* Start: ```make start```
    * Starts both backend and frontend, ensuring the backend is ready before the frontend launches.
* Update: ```make update```
    * Updates the environment and installs any updated dependencies.
* Tidy up the code: ```make tidy```
    * Runs Ruff check and format.
* Clean: ```make clean```
    * Removes the environment and all cached files.
* Test: ```make test```
    * Runs all tests using [pytest](https://pypi.org/project/pytest/).

### Environment

Copy `.env.example` → `.env` and fill it in.

Copy `/frontend/.env.example` → `.env` and fill it in.

## Using the Open-Source LLMs/Embedding Models Locally

This project uses [llama-cpp-python](https://github.com/abetlen/llama-cpp-python), a Python binding for [llama-cpp](https://github.com/ggerganov/llama.cpp) — a C++ backend built for efficient transformer inference. Models run on either `CPU` or `GPU`, with `4-bit quantization` to reduce memory footprint. Quantized models are stored in [GGML/GGUF](https://medium.com/@phillipgimmi/what-is-gguf-and-ggml-e364834d241c) format.

### Supported LLMs Models

| 🤖 Model                                                       | Supported | Model Size | Max Context Window | Notes and link to the model card                                                                                                                                     |
|----------------------------------------------------------------|-----------|------------|--------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `qwen-3.5:0.8b` Qwen 3.5 0.8B                                  | ✅         | 0.8B       | 256k               | Tiny and fast multimodal, great for edge device - [Card](https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF)                                                           |
| `qwen-3.5:2b` Qwen 3.5 2B                                      | ✅         | 2B         | 256k               | Multimodal for lightweight agents (small tool calls) - [Card](https://huggingface.co/unsloth/Qwen3.5-2B-GGUF)                                                        |
| `qwen-3.5:4b` Qwen 3.5 4B                                      | ✅         | 4B         | 256k               | Doesn't drift from tasks as bad as 2B [Card](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF)                                                                         |
| `qwen-3.5:9b` Qwen 3.5 9B                                      | ✅         | 9B         | 256k               | **Recommended model** Can handle more complex tasks and competes with larger models like gpt-oss 120B [Card](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF)         |
| `qwen-2.5:3b` - Qwen2.5 Instruct                               | ✅         | 3B         | 128k               | [Card](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF)                                                                                                         |
| `qwen-2.5:3b-math-reasoning` - Qwen2.5 Instruct Math Reasoning | ✅         | 3B         | 128k               | [Card](https://huggingface.co/ugriffo/Qwen2.5-3B-Instruct-Math-Reasoning-GGUF)                                                                                       |
| `llama-3.2:1b` Meta Llama 3.2 Instruct                         | ✅         | 1B         | 128k               | Optimized to run locally on a mobile or edge device - [Card](https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF)                                            |
| `llama-3.2` Meta Llama 3.2 Instruct                            | ✅         | 3B         | 128k               | Optimized to run locally on a mobile or edge device - [Card](https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF)                                            |
| `llama-3.1` Meta Llama 3.1 Instruct                            | ✅         | 8B         | 128k               | **Recommended model** [Card](https://huggingface.co/bartowski/Meta-Llama-3.1-8B-Instruct-GGUF)                                                                       |
| `deep-seek-r1:7b` - DeepSeek R1 Distill Qwen 7B                | ✅         | 7B         | 128k               | **Experimental** [Card](https://huggingface.co/bartowski/DeepSeek-R1-Distill-Qwen-7B-GGUF)                                                                           |
| `openchat-3.6` - OpenChat 3.6                                  | ✅         | 8B         | 8192               | [Card](https://huggingface.co/bartowski/openchat-3.6-8b-20240522-GGUF)                                                                                               |
| `openchat-3.5` - OpenChat 3.5                                  | ✅         | 7B         | 8192               | [Card](https://huggingface.co/TheBloke/openchat-3.5-0106-GGUF)                                                                                                       |
| `starling` Starling Beta                                       | ✅         | 7B         | 8192               | Trained from `Openchat-3.5-0106`. Pick this over OpenChat if you prefer more verbose responses - [Card](https://huggingface.co/bartowski/Starling-LM-7B-beta-GGUF) |
| `phi-3.5` Phi-3.5 Mini Instruct                                | ✅         | 3.8B       | 128k               | [Card](https://huggingface.co/MaziyarPanahi/Phi-3.5-mini-instruct-GGUF)                                                                                              |
| `stablelm-zephyr` StableLM Zephyr OpenOrca                     | ✅         | 3B         | 4096               | [Card](https://huggingface.co/TheBloke/stablelm-zephyr-3b-GGUF)                                                                                                      |

### Supported Embedding Models

All embedding models from `Sentence Transformers` are supported, but the ones below have been tested directly. To find the best embedding models for your language or use case, check the [Massive Text Embedding Benchmark (MTEB) Leaderboard](https://huggingface.co/spaces/mteb/leaderboard). The [jina-embeddings-v5-text](https://huggingface.co/collections/jinaai/jina-embeddings-v5-text) models are particularly worth considering — compact (239M and 677M parameters), multilingual, and strong performers on MTEB retrieval tasks.

| 🧠 Embedding Model                                                               | Supported | Model Size | Max Tokens | Retrieval score (MTEB) | Notes and link to the model card                                                                    |
|----------------------------------------------------------------------------------|-----------|------------|------------|------------------------|-----------------------------------------------------------------------------------------------------|
| `all-MiniLM-L6-v2` - Sentence Transformers All MiniLM L6 v2                      | ✅         | 0.023B     | 512        | 33.30                  | [Card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)                               |
| `all-MiniLM-L12-v2` - Sentence Transformers All MiniLM L12 v2                    | ✅         | 0.033B     | 256        | 33.37                  | [Card](https://huggingface.co/sentence-transformers/all-MiniLM-L12-v2)                              |
| `all-mpnet-base-v2` - Sentence Transformers All Mpnet base v2                    | ✅         | 0.109B     | 384        | 33.80                  | [Card](https://huggingface.co/sentence-transformers/all-mpnet-base-v2)                              |
| `jinaai/jina-embeddings-v5-text-small-retrieval` - jina-embeddings-v5-text-small | ✅         | 0.596B     | 32k        | 64.88                  | **Recommended model** [Card](https://huggingface.co/jinaai/jina-embeddings-v5-text-small-retrieval) |
| `jinaai/jina-embeddings-v5-text-nano-retrieval` - jina-embeddings-v5-text-nano   | ✅         | 0.212B     | 8k         | 63.26                  | [Card](https://huggingface.co/jinaai/jina-embeddings-v5-text-nano-retrieval)                        |

## Supported Response Synthesis Strategies

| ✨ Response Synthesis strategy                                           | Supported | Notes |
|-------------------------------------------------------------------------|-----------|-------|
| `create-and-refine` Create and Refine                                   | ✅         |       |
| `tree-summarization` **Recommended** - Tree Summarization               | ✅         |       |

## Build the Memory Index

Download some Markdown pages from the [Blendle Employee Handbook](https://blendle.notion.site/Blendle-s-Employee-Handbook-7692ffe24f07450785f093b94bbe1a09) and place them under `docs`.

Then build the memory index:

```shell
make migrate_db
python chatbot/memory_builder.py --model-name jinaai/jina-embeddings-v5-text-small-retrieval --chunk-size 1000 --chunk-overlap 50
```

## Run the Chatbot

The chatbot has a UI built with `Vite`, `React`, and `TypeScript`, backed by a `FastAPI` server that serves the LLMs via `llama-cpp-python`.

Install the UI dependencies:

```shell
cd frontend
nvm use
yarn

# Create .env file
echo "VITE_API_URL=http://localhost:8000" > .env
```

Start the backend:

```shell
cd backend && PYTHONPATH=.:../chatbot uvicorn main:app --reload
```

Start the frontend (in a new terminal):

```shell
cd frontend && yarn dev
```

Or start both at once, with the backend guaranteed to be ready before the frontend launches:

```shell
make start
```

The app will be available at http://localhost:5173, with the backend API at http://localhost:8000.

![conversation-aware-chatbot.gif](images/conversation-aware-chatbot.gif)

Enable **RAG Mode** in the UI to ask questions grounded in the Markdown files you indexed earlier:

![rag_chatbot_example.gif](images%2Frag_chatbot_example.gif)

You can also upload Markdown files directly through the file uploader. The document management section shows all uploaded and indexed files. Once uploaded, each file goes through the full pipeline: upload → chunk → embed → upsert to Chroma.

![rag_chatbot_load_doc_example.gif](images/rag_chatbot_load_doc_example.gif)

## References

* Large Language Models (LLMs):
    * [LLMs as a repository of vector programs](https://fchollet.substack.com/p/how-i-think-about-llm-prompt-engineering)
    * [GPT in 60 Lines of NumPy](https://jaykmody.com/blog/gpt-from-scratch/)
    * [Calculating GPU memory for serving LLMs](https://www.substratus.ai/blog/calculating-gpu-memory-for-llm/)
    * [Introduction to Weight Quantization](https://towardsdatascience.com/introduction-to-weight-quantization-2494701b9c0c)
    * [Uncensor any LLM with abliteration](https://huggingface.co/blog/mlabonne/abliteration)
    * [Understanding Multimodal LLMs](https://www.linkedin.com/comm/pulse/understanding-multimodal-llms-sebastian-raschka-phd-t7h5c)
    * [Direct preference optimization (DPO): Complete overview](https://www.superannotate.com/blog/direct-preference-optimization-dpo)
* LLM Frameworks:
    * llama.cpp:
        * [llama.cpp](https://github.com/ggerganov/llama.cpp)
        * [llama-cpp-python](https://github.com/abetlen/llama-cpp-python)
    * Deepval - A framework for evaluating LLMs:
      * https://github.com/confident-ai/deepeval
    * [Structured Outputs](https://github.com/dottxt-ai/outlines)
* LLM Datasets:
    * [High-quality datasets](https://github.com/mlabonne/llm-datasets)
* Agents:
    * [Agents](https://huyenchip.com//2025/01/07/agents.html)
    * [Building effective agents](https://www.anthropic.com/research/building-effective-agents)
* Agent Frameworks:
    * [PydanticAI](https://ai.pydantic.dev/)
    * [Atomic Agents](https://github.com/BrainBlend-AI/atomic-agents)
      * [Want to Build AI Agents? Tired of LangChain, CrewAI, AutoGen & Other AI Agent Frameworks?](https://ai.gopubby.com/want-to-build-ai-agents-c83ab4535411)
    * [agno](https://github.com/agno-agi/agno) - a lightweight, high-performance library for building Agents.
* Vector Databases:
    * Indexing algorithms:
        * Most vector databases implement `Hierarchical Navigable Small World (HNSW)` and/or `Inverted File Index (IVF)`. These articles explain the trade-offs between `speed`, `memory`, and `quality`:
            * [Nearest Neighbor Indexes for Similarity Search](https://www.pinecone.io/learn/series/faiss/vector-indexes/)
            * [Hierarchical Navigable Small World (HNSW)](https://towardsdatascience.com/similarity-search-part-4-hierarchical-navigable-small-world-hnsw-2aad4fe87d37)
            * [From NVIDIA - Accelerating Vector Search: Using GPU-Powered Indexes with RAPIDS RAFT](https://developer.nvidia.com/blog/accelerating-vector-search-using-gpu-powered-indexes-with-rapids-raft/)
            * [From NVIDIA - Accelerating Vector Search: Fine-Tuning GPU Index Algorithms](https://developer.nvidia.com/blog/accelerating-vector-search-fine-tuning-gpu-index-algorithms/)
            * > PS: Flat indexes (no optimization) give 100% recall and precision at the cost of speed.
    * [Chroma](https://www.trychroma.com/)
        * [chroma](https://github.com/chroma-core/chroma)
    * [Qdrant](https://qdrant.tech/):
        * [Qdrant Internals: Immutable Data Structures](https://qdrant.tech/articles/immutable-data-structures/)
        * [Food Discovery with Qdrant](https://qdrant.tech/articles/new-recommendation-api/#)
* Retrieval Augmented Generation (RAG):
    * [Building A Generative AI Platform](https://huyenchip.com/2024/07/25/genai-platform.html)
    * [Rewrite-Retrieve-Read](https://github.com/langchain-ai/langchain/blob/master/cookbook/rewrite.ipynb)
        * > Because the original query isn't always optimal for retrieval, we first prompt an LLM to rewrite it, then conduct retrieval-augmented reading.
    * [Rerank](https://txt.cohere.com/rag-chatbot/#implement-reranking)
    * [Building Response Synthesis from Scratch](https://gpt-index.readthedocs.io/en/latest/examples/low_level/response_synthesis.html#)
    * [Conversational awareness](https://langstream.ai/2023/10/13/rag-chatbot-with-conversation/)
    * [RAG is Dead, Again?](https://jina.ai/news/rag-is-dead-again/)
* Chatbot UI:
    * [Open WebUI](https://github.com/open-webui/open-webui)
        * [Running AI Locally Using Ollama on Ubuntu Linux](https://itsfoss.com/ollama-setup-linux/)
* Text Processing and Cleaning:
    * [clean-text](https://github.com/jfilter/clean-text/tree/main)
    * [Fast Semantic Text Deduplication](https://github.com/MinishLab/semhash)
* Inspirational Open Source Repositories:
    * [lit-gpt](https://github.com/Lightning-AI/lit-gpt)
    * [api-for-open-llm](https://github.com/xusenlinzy/api-for-open-llm)
    * [AnythingLLM](https://useanything.com/)
    * [FastServe - Serve Llama-cpp with FastAPI](https://github.com/aniketmaurya/fastserve)
    * [Alpaca](https://github.com/Jeffser/Alpaca?tab=readme-ov-file)
    * [LiteLLM](https://github.com/BerriAI/litellm)