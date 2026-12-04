# MyAgent — Multi-LLM Orchestration & Persistent Memory Assistant

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![Zero Dependencies](https://img.shields.io/badge/Dependencies-Standard%20Library%20Only-emerald.svg)](#quick-start)
[![Multi-LLM](https://img.shields.io/badge/LLM-Groq%20%7C%20Gemini%20%7C%20Ollama-purple.svg)](#architecture)

**MyAgent** is a lightweight, zero-dependency personal AI agent written in Python. It combines **multi-provider LLM routing with automatic fallback** (Groq, Google Gemini, and local Ollama), a **two-step tool-calling orchestrator**, **persistent SQLite conversation & embedding memory**, and a modern **Web Control Studio**.

## Architecture

```mermaid
flowchart LR
    UI["Web Studio / API Client"] -->|POST /api/chat| Server["web_server.py (HTTP)"]
    Server --> Orch["AgentOrchestrator"]
    Orch <-->|Cosine Similarity| Mem["MemoryStore (SQLite)"]
    Orch -->|Step 1 & Synthesis| Router["LLMRouter (Fallback Chain)"]
    Router --> Groq["Groq Cloud"]
    Router --> Gemini["Google Gemini"]
    Router --> Ollama["Local Ollama"]
    Orch -->|Execute Tools| Tools["ToolRegistry"]
    Tools --> T1["get_weather / web_search"]
    Tools --> T2["scan_folder / read_file"]
    Tools --> T3["math_eval / memory_search"]
```

## Key Features

- **Multi-LLM Fallback Router (`llm_router.py`):** Unified interface across Groq (`openai/gpt-oss-120b`), Google Gemini (`gemini-2.5-flash`), and local Ollama (`llama3.1`) with automatic failover when a provider fails or hits rate limits.
- **Persistent SQLite Vector Memory (`memory_store.py`):** Stores conversations, tasks, and notes in SQLite with cosine-similarity semantic retrieval (`>= 0.25` threshold) and automatic session restoration on reload.
- **Two-Step ReAct Tool Loop (`task_planner.py`):** Plans multi-step actions, invokes registered tools, and synthesizes natural-language responses from live tool outputs.
- **Zero-Dependency Web Studio (`web_server.py` + `index.html`):** Built purely on Python's standard library (`http.server`, `sqlite3`, `urllib`)—no `pip install` required.

## Built-in Tools

| Tool | Purpose | External Key Required |
| :--- | :--- | :--- |
| `get_weather` | Live weather & forecast via Open-Meteo | No |
| `web_search` | Live search via Wikipedia & DuckDuckGo | No |
| `scan_folder` | Local document & code keyword RAG search | No |
| `read_file` / `list_files` | Safe project file inspection | No |
| `math_eval` | Safe AST-based arithmetic evaluation | No |
| `memory_search` | Semantic lookup in SQLite long-term memory | No |
| `get_time` | Current local date & time | No |

## Quick Start

1. **Clone or extract** the project folder:
   ```powershell
   cd C:\Projects\my-agent
   ```

2. **Run the automated test suite:**
   ```powershell
   python test_server.py
   ```

3. **Set your API key (or use local Ollama) and start the server:**
   ```powershell
   $env:GROQ_API_KEY="gsk_your_api_key_here"
   python web_server.py
   ```

4. Open **`http://127.0.0.1:8000`** in your browser.

## Project Structure

```text
my-agent/
├── web_server.py      # Threading HTTP server & tool registry
├── llm_router.py      # Groq / Gemini / Ollama router with fallback
├── memory_store.py    # SQLite persistence & cosine similarity search
├── task_planner.py    # AgentOrchestrator & ToolRegistry
├── index.html         # MyAgent Studio web interface
├── test_server.py     # HTTP & SQLite integration tests
├── .env.example       # Sample environment variables
└── .gitignore         # Ignores local DB, cache, and secrets
```
