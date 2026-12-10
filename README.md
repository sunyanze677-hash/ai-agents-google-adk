# AI Agents with Google ADK

Three AI agents built with [Google Agent Development Kit (ADK)](https://google.github.io/adk-docs/) and Gemini on Vertex AI, for Columbia IEOR 4010 — Artificial Intelligence for OR & FE.

## Agents

### 1. Calculator Tool Agent (`agents/my_agent`)
A tool-using agent that evaluates arithmetic through a `calc(expression)` function instead of mental math. The tool parses expressions with Python's `ast` module and only allows safe operations (`+ - * / **`, unary minus), rejecting anything else.

Example: `123*456+789` → tool call → **56,877**; `(2**10)-24` → **1,000**.

![Calculator agent](screenshots/calculator-agent.png)

### 2. Memory Agent (`agents/my_memory_agent`)
An agent with cross-session memory using ADK's `PreloadMemoryTool` and an `after_agent_callback` that saves each session to memory. Tell it a fact in one session, start a new session, and it recalls it.

Example: *"My favorite programming language is Python."* → new session → *"What is my favorite programming language?"* → **Python**.

![Memory agent](screenshots/memory-agent.png)

### 3. RAG Document Q&A Agent (`agents/my_vertex_rag_agent`)
A retrieval-augmented generation agent backed by Vertex AI Search (RAG Engine) over 6 documents, including Alphabet and Amazon 10-K filings. Answers cite their source files.

Example: *"Summarize Alphabet's 10-K risk factors in 5 bullets"* and *"What was Amazon's 2025 revenue?"* → **$716.924 billion**, citing `Amazon-10K.pdf`.

![RAG agent](screenshots/rag-agent.png)

## Setup

Requires Python 3.10+, a Google Cloud project with Vertex AI enabled, and Application Default Credentials.

```bash
pip install google-adk google-cloud-aiplatform
gcloud auth application-default login
export GOOGLE_CLOUD_PROJECT=YOUR_GCP_PROJECT_ID
# For the RAG agent, after creating a Vertex AI RAG corpus:
export RAG_CORPUS="projects/YOUR_GCP_PROJECT_ID/locations/us-west1/ragCorpora/YOUR_CORPUS_ID"
adk web agents
```

Then open the local ADK UI and pick an agent.

## Tests

```bash
python -m pytest tests/
```

## Author

Yanze Sun — M.S. Operations Research, Columbia University (Dec 2027).
