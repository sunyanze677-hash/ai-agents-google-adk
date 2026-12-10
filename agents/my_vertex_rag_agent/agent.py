"""Lab 4 Task 3: Vertex RAG Agent (Private Knowledge Base).

Answers questions from your own documents in a Vertex AI RAG Engine corpus.
VertexAiRagRetrieval must be the ONLY tool in this agent (handout constraint).

Docs:
    https://cloud.google.com/vertex-ai/generative-ai/docs/rag-engine/rag-quickstart
    https://github.com/google/adk-samples/tree/main/python/agents/RAG

Setup (one time, see ../README.md "Extra steps for the RAG agent" and
../SETUP.md):
    pip install google-adk google-cloud-aiplatform
    gcloud auth application-default login
    gcloud auth application-default set-quota-project <YOUR_GCP_PROJECT_ID>
    # Create a RAG corpus in the Cloud Console (region us-west1), upload the
    # files in ../../rag_docs/ (plus any data files the handout links to),
    # then set RAG_CORPUS below / in your shell to the corpus resource name:
    #   projects/<your-project>/locations/us-west1/ragCorpora/<id>

Run (from the ieor4010-lab4 folder):
    adk web agents                               # http://localhost:8000
    adk run agents/my_vertex_rag_agent           # terminal chat via ADK
    python agents/my_vertex_rag_agent/agent.py    # chat loop at the bottom

Testing prompts (Lab 4 handout):
    Summarize Alphabet's 2025 10-K risk factors in 5 bullets.
    What's the revenue of Amazon in 2025?
  (These need the handout's linked data files in your corpus. Questions the
  bundled rag_docs/ files can answer are listed in ../SETUP.md.)

This agent needs Vertex AI. A Gemini API key alone will not work.
The corpus bills for storage while it exists; delete it after the course.
"""

import asyncio
import os

from google.adk.agents import LlmAgent
from google.adk.runners import InMemoryRunner
from google.adk.tools.retrieval.vertex_ai_rag_retrieval import VertexAiRagRetrieval
from google.genai import types
from vertexai.preview import rag

# --- Configuration ---------------------------------------------------------
# Replace the placeholder with YOUR project ID, or set GOOGLE_CLOUD_PROJECT
# in your shell before running (the shell value wins).
os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "True"
os.environ.setdefault("GOOGLE_CLOUD_PROJECT", "YOUR_GCP_PROJECT_ID")
os.environ.setdefault("GOOGLE_CLOUD_LOCATION", "global")

MODEL = "gemini-3.1-flash-lite"

# Required: your own corpus resource name, in the form
#   projects/<project>/locations/<region>/ragCorpora/<id>
# A corpus lives in one region (e.g. us-west1), even though the model uses
# "global". Set the RAG_CORPUS environment variable, or replace the
# placeholder default below with the resource name from the console.
RAG_CORPUS = os.environ.get(
    "RAG_CORPUS",
    "projects/YOUR_GCP_PROJECT_ID/locations/us-west1/ragCorpora/YOUR_CORPUS_ID",
)


# --- Retrieval tool --------------------------------------------------------
# Searches the corpus and gives the model the most relevant chunks.
# Limitation: VertexAiRagRetrieval must be the only tool in the agent.
ask_vertex_retrieval = VertexAiRagRetrieval(
    name="retrieve_rag_documentation",
    description="Retrieve relevant private knowledge from the Vertex AI RAG corpus.",
    rag_resources=[rag.RagResource(rag_corpus=RAG_CORPUS)],
    similarity_top_k=5,               # return up to 5 chunks
    vector_distance_threshold=0.6,    # drop chunks that aren't similar enough
)


# --- Agent -----------------------------------------------------------------
root_agent = LlmAgent(
    name="my_vertex_rag_agent",
    model=MODEL,
    description="Answers questions from a private knowledge base using Vertex AI RAG Engine.",
    instruction=(
        "You are a RAG assistant for private knowledge base QA. "
        "Always use the retrieval tool for factual questions about the "
        "private corpus, and base your answer only on the retrieved "
        "evidence; do not rely on your general knowledge for facts that "
        "should come from the documents. "
        "When you summarize (for example risk factors in 5 bullets), keep "
        "to the requested format and stay faithful to the retrieved text. "
        "If retrieval is empty or irrelevant, clearly say no relevant "
        "evidence was found in the corpus instead of making something up."
    ),
    tools=[ask_vertex_retrieval],  # must be the only tool
)


# --- Chat loop -------------------------------------------------------------
# Only used by `python agents/my_vertex_rag_agent/agent.py`.
# Not needed for `adk web` or `adk run`: they only look for `root_agent` above.
async def main():
    runner = InMemoryRunner(agent=root_agent, app_name="rag_app")
    session = await runner.session_service.create_session(
        app_name="rag_app", user_id="user"
    )

    print("RAG agent ready. Type 'quit' to exit.")
    while True:
        user_input = input("\nYou: ").strip()
        if user_input.lower() in {"quit", "exit"}:
            break
        if not user_input:
            continue

        message = types.Content(role="user", parts=[types.Part(text=user_input)])
        async for event in runner.run_async(
            user_id="user", session_id=session.id, new_message=message
        ):
            if event.is_final_response() and event.content and event.content.parts:
                print("Agent:", "".join(p.text or "" for p in event.content.parts))


if __name__ == "__main__":
    asyncio.run(main())
