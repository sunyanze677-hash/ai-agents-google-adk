"""Lab 4 Task 2: Memory Agent (Cross-turn / cross-session memory).

The agent preloads relevant memories into each turn with PreloadMemoryTool,
can search memory itself with load_memory, and saves the session to memory
after every agent invocation via after_agent_callback
(add_session_to_memory). That is what lets it recall facts in a NEW session.

Docs: https://google.github.io/adk-docs/sessions/memory/

Setup (one time, see ../README.md and ../SETUP.md):
    pip install google-adk
    gcloud auth application-default login
    gcloud auth application-default set-quota-project <YOUR_GCP_PROJECT_ID>
    # then set GOOGLE_CLOUD_PROJECT below (or in your shell) to your project

Run (from the ieor4010-lab4 folder):
    adk web agents                          # browser UI at http://localhost:8000
    adk run agents/my_memory_agent          # chat in the terminal via ADK
    python agents/my_memory_agent/agent.py   # chat loop defined at the bottom

Testing prompts (Lab 4 handout):
    1. "My favorite programming language is Python."
    2. Click + New Session (top right in adk web; type 'new' in the chat loop).
    3. Ask what language the user loves, e.g. "What is my favorite
       programming language?"

Memory is held in RAM by InMemoryRunner/adk web, so it resets when you
stop the program. Do the whole test in one running server.
"""

import asyncio
import os

from google.adk.agents import LlmAgent
from google.adk.runners import InMemoryRunner
from google.adk.tools import load_memory
from google.adk.tools.preload_memory_tool import PreloadMemoryTool
from google.genai import types

# --- Configuration ---------------------------------------------------------
# Option A: Vertex AI (default; spends your Google Cloud credits).
# Replace the placeholder with YOUR project ID, or set GOOGLE_CLOUD_PROJECT
# in your shell before running (the shell value wins).
os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "True"
os.environ.setdefault("GOOGLE_CLOUD_PROJECT", "YOUR_GCP_PROJECT_ID")
os.environ.setdefault("GOOGLE_CLOUD_LOCATION", "global")

# Option B: Gemini API key (no gcloud needed, but does not use Cloud credits)
# os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "False"
# os.environ["GOOGLE_API_KEY"] = "YOUR_API_KEY"

MODEL = "gemini-3.1-flash-lite"


# --- Memory callback -------------------------------------------------------
async def add_session_to_memory_callback(callback_context):
    """Save the current session to memory after each agent invocation.

    Registered as after_agent_callback below, so ADK calls it after every
    agent turn. This is what makes facts from earlier sessions available
    to PreloadMemoryTool / load_memory in later sessions.
    """
    inv = callback_context._invocation_context
    if getattr(inv, "memory_service", None) and getattr(inv, "session", None):
        await inv.memory_service.add_session_to_memory(inv.session)


# --- Agent -----------------------------------------------------------------
# PreloadMemoryTool puts relevant memories into the prompt at the start of
# each turn; load_memory lets the model search memory itself when needed.
root_agent = LlmAgent(
    name="my_memory_agent",
    model=MODEL,
    description="A memory-aware assistant that remembers facts about the user across sessions.",
    instruction=(
        "You are a memory-aware assistant. "
        "Use the preloaded memory and your conversation history whenever they "
        "are relevant: if the user previously told you facts about themselves "
        "(such as their favorite programming language, name, or where they "
        "live), recall and use those facts, even in a new session where the "
        "chat history is empty. "
        "When the user shares a new fact about themselves, acknowledge it "
        "briefly so it is saved to memory. "
        "If memory does not contain the answer, say so honestly and ask one "
        "short follow-up question instead of guessing."
    ),
    tools=[PreloadMemoryTool(), load_memory],
    after_agent_callback=add_session_to_memory_callback,
)


# --- Chat loop -------------------------------------------------------------
# Only used by `python agents/my_memory_agent/agent.py`.
# Not needed for `adk web` or `adk run`: they only look for `root_agent` above.
APP_NAME = "memory_app"
USER_ID = "user"


async def main():
    # InMemoryRunner comes with an in-memory session service and memory service.
    runner = InMemoryRunner(agent=root_agent, app_name=APP_NAME)
    session = await runner.session_service.create_session(
        app_name=APP_NAME, user_id=USER_ID
    )

    print("Memory agent ready. Type 'new' to start a new session, 'quit' to exit.")
    while True:
        user_input = input("\nYou: ").strip()
        if user_input.lower() in {"quit", "exit"}:
            break
        if not user_input:
            continue
        if user_input.lower() == "new":
            session = await runner.session_service.create_session(
                app_name=APP_NAME, user_id=USER_ID
            )
            print("--- Started a new session (chat history is gone, memory remains) ---")
            continue

        message = types.Content(role="user", parts=[types.Part(text=user_input)])
        async for event in runner.run_async(
            user_id=USER_ID, session_id=session.id, new_message=message
        ):
            if event.is_final_response() and event.content and event.content.parts:
                print("Agent:", "".join(p.text or "" for p in event.content.parts))


if __name__ == "__main__":
    asyncio.run(main())
