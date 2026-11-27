# GenAI-research-Assistant
# GenAI Research Assistant

**Python · LangChain · LCEL · Ollama · Streamlit**

A multi-agent AI research system built with LangChain and LCEL.

Instead of one LLM doing everything, specialized agents collaborate through a shared pipeline to search the web, extract information, generate structured research reports, and evaluate the final output.

| Default | Optional |
|---|---|
| Local Ollama + Llama 3.2 (no API key required) | Google Gemini or OpenAI |

**Live repo:** https://github.com/rahull-l/GenAI-research-Assistant

## Quick start

```powershell
git clone https://github.com/rahull-l/GenAI-research-Assistant.git
cd GenAi-Research-Assistant

python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Create a `.env` file inside `GenAi-Research-Assistant`:

```env
LLM_PROVIDER=ollama
OLLAMA_MODEL=llama3.2
OLLAMA_BASE_URL=http://127.0.0.1:11434
```

Install and start [Ollama](https://ollama.com/), then pull the model:

```powershell
ollama pull llama3.2
```

Run the application:

```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

Open http://localhost:8501 → enter a research topic → click **Research**.

## Table of contents

- Architecture
- Features
- Project structure
- Prerequisites
- Setup
- Run
- Configuration
- How it works
- Troubleshooting
- Resume blurb
- Tech stack

## Architecture

```text
              User Query
                  |
                  v
             Search Agent
       (Query Refinement + Web Search)
                  |
                  v
             Reader Agent
       (Web Page Extraction + Notes)
                  |
                  v
             Writer Agent
       (Structured Report Generation)
                  |
                  v
             Critic Agent
       (Quality Review + Score + Feedback)
                  |
                  v
             Final Research Report
                  |
             Streamlit UI / CLI
```

Agents share a typed `ResearchState` object that flows through an LCEL pipeline:

**Search → Reader → Writer → Critic**

| Agent | Responsibility | Human equivalent |
|---|---|---|
| Search | Refines the topic and finds web sources | Researcher |
| Reader | Reads pages and extracts useful notes | Analyst |
| Writer | Creates a structured Markdown report | Content writer |
| Critic | Evaluates quality and suggests improvements | Reviewer |

## Features

- Multi-agent workflow with separate responsibilities.
- LangChain prompts and chat models composed using LCEL (`|`).
- DuckDuckGo web search with query refinement.
- Webpage extraction using Requests and BeautifulSoup.
- Shared typed research state between agents.
- Automated report generation using extracted research notes.
- Critic review with a score from 1–10.
- Structured critique with strengths, weaknesses, missing points, and suggestions.
- Search snippet fallback when webpage extraction fails.
- Gemini model fallback across configured model names.
- Streamlit web interface and CLI entry points.
- Supports Ollama, Google Gemini, and OpenAI.

## Project structure

The GitHub repository contains the application inside the `GenAi-Research-Assistant` directory.

```text
GenAI-research-Assistant/
│
├── README.md
│
└── GenAi-Research-Assistant/
    ├── app.py
    ├── main.py
    ├── requirements.txt
    ├── .gitignore
    │
    └── src/
        ├── __init__.py
        ├── config.py
        ├── state.py
        ├── tools.py
        ├── agents.py
        └── pipeline.py
```

| File | Description |
|---|---|
| `app.py` | Streamlit user interface |
| `main.py` | Command-line application |
| `config.py` | LLM provider configuration |
| `state.py` | Shared `ResearchState` |
| `tools.py` | Web search and webpage extraction |
| `agents.py` | Search, Reader, Writer, and Critic agents |
| `pipeline.py` | LCEL multi-agent pipeline |

## Prerequisites

- Python 3.10 or later
- Git
- Ollama installed (for local Llama models)
- Internet connection for web search and webpage extraction

## Setup

### 1. Clone the repository

```powershell
git clone https://github.com/rahull-l/GenAI-research-Assistant.git
cd GenAi-Research-Assistant
```

### 2. Create a virtual environment

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell activation is restricted, use the Python executable directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure Ollama

Install Ollama from https://ollama.com/

Pull the default model:

```bash
ollama pull llama3.2
```

Keep the Ollama application running while using the project.

If `ollama` is not recognized in Windows PowerShell, try:

```powershell
& "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe" pull llama3.2
```

### 5. Configure environment

Create a `.env` file in the application directory.

Default configuration:

```env
LLM_PROVIDER=ollama
OLLAMA_MODEL=llama3.2
OLLAMA_BASE_URL=http://127.0.0.1:11434
```

## Run

### Streamlit UI

From the `GenAi-Research-Assistant` directory:

```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

Open http://localhost:8501, enter a research topic, and click **Research**.

### CLI

Run research directly from the terminal:

```powershell
.\.venv\Scripts\python.exe main.py "Impact of Generative AI on Software Development"
```

Or run without a query to enter one interactively:

```powershell
.\.venv\Scripts\python.exe main.py
```

## Configuration

The application supports three LLM providers.

| Variable | Description | Example |
|---|---|---|
| `LLM_PROVIDER` | LLM backend | `ollama` |
| `OLLAMA_MODEL` | Local Ollama model | `llama3.2` |
| `OLLAMA_BASE_URL` | Ollama server URL | `http://127.0.0.1:11434` |
| `GOOGLE_API_KEY` | Google Gemini API key | Your API key |
| `GEMINI_MODELS` | Comma-separated Gemini model names | `gemini-3.6-flash` |
| `OPENAI_API_KEY` | OpenAI API key | Your API key |
| `OPENAI_MODEL` | OpenAI model name | `gpt-4o-mini` |

### Optional: Google Gemini

Generate an API key from https://aistudio.google.com/apikey

```env
LLM_PROVIDER=gemini
GOOGLE_API_KEY=your-google-api-key
GEMINI_MODELS=gemini-3.6-flash
```

Multiple Gemini models can be configured:

```env
GEMINI_MODELS=model-name-1,model-name-2,model-name-3
```

The application tries configured Gemini models in sequence until one works.

### Optional: OpenAI

Generate an API key from https://platform.openai.com/api-keys

```env
LLM_PROVIDER=openai
OPENAI_API_KEY=your-openai-api-key
OPENAI_MODEL=gpt-4o-mini
```

**Important:** The application selects the provider using `LLM_PROVIDER`. Gemini fallback works between configured Gemini models; it does not automatically switch between different providers.

Never commit real API keys. Keep `.env` in `.gitignore`.

## How it works

**Why multiple agents?**

Each agent has a specialized responsibility. Separating searching, reading, writing, and reviewing makes the workflow easier to maintain and debug.

**How do agents communicate?**

Through a shared `ResearchState` object:

```text
query
  ↓
search_results
  ↓
extracted_content
  ↓
report
  ↓
critique
```

**What tools are used?**

- DuckDuckGo Search for retrieving web results.
- Requests for fetching webpages.
- BeautifulSoup for extracting useful webpage content.

**How is LangChain used?**

LangChain chat models and prompt templates are used by the agents. LCEL connects the stages into a sequential pipeline.

**What happens if a stage fails?**

- Search errors are recorded in the research state.
- Reader can use search snippets if webpage extraction fails.
- Critic has structured-output and JSON fallback handling.
- Writer errors can stop the pipeline if report generation fails.

## Troubleshooting

| Problem | Possible solution |
|---|---|
| `ollama` is not recognized | Start Ollama or use its full executable path in PowerShell. |
| Connection refused on port `11434` | Ensure Ollama is running. |
| Model not found | Run `ollama pull llama3.2` and check `OLLAMA_MODEL`. |
| Slow responses | Local LLM speed depends on your CPU, RAM, and hardware. |
| No search results | Check internet connectivity and retry if DuckDuckGo is temporarily unavailable. |
| Import or package errors | Reinstall dependencies using `pip install -r requirements.txt`. |
| Gemini authentication error | Verify `GOOGLE_API_KEY` and your API access. |
| OpenAI authentication error | Verify `OPENAI_API_KEY` and account access. |

## Resume blurb

**Multi-Agent GenAI Research Assistant** — Developed a LangChain-based multi-agent research system using Search, Reader, Writer, and Critic agents to automate web research, content extraction, report generation, and quality evaluation. Implemented custom web tools, shared state management, LCEL pipeline orchestration, multiple LLM provider integrations, and a Streamlit interface.

## Tech stack

- Python 3.10+
- LangChain and LangChain Expression Language (LCEL)
- Ollama / Llama 3.2
- Google Gemini and OpenAI
- DuckDuckGo Search
- BeautifulSoup and Requests
- Streamlit
- Pydantic
- python-dotenv

---

**Author:** Rahul Gupta

**GitHub:** https://github.com/rahull-l

**Repository:** https://github.com/rahull-l/GenAI-research-Assistant