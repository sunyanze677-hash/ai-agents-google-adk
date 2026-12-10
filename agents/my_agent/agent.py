"""Lab 4 Task 1: Tool Agent (Calculator).

An ADK agent with one custom tool, calc(expression), that safely evaluates
arithmetic expressions. The instruction tells the model it MUST call the
calc tool for any arithmetic instead of computing in its head.

Setup (one time, see ../README.md and ../SETUP.md):
    pip install google-adk
    gcloud auth application-default login
    gcloud auth application-default set-quota-project <YOUR_GCP_PROJECT_ID>
    # then set GOOGLE_CLOUD_PROJECT below (or in your shell) to your project

Run (from the ieor4010-lab4 folder):
    adk web agents                    # browser UI at http://localhost:8000
    adk run agents/my_agent           # chat in the terminal via ADK
    python agents/my_agent/agent.py   # chat loop defined at the bottom

Testing prompts (Lab 4 handout):
    What is 12*(3+4)?
    Compute (25-7)/3 + 2**5
"""

import ast
import asyncio
import operator as op
import os

from google.adk.agents import LlmAgent
from google.adk.runners import InMemoryRunner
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


# --- Tool: safe calculator (code given in the Lab 4 handout) ---------------
_ALLOWED_OPS = {
    ast.Add: op.add,
    ast.Sub: op.sub,
    ast.Mult: op.mul,
    ast.Div: op.truediv,
    ast.Pow: op.pow,
    ast.USub: op.neg,
}


def _eval_node(node):
    if isinstance(node, ast.Num):
        return node.n
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError("Only numeric constants are allowed.")
    if isinstance(node, ast.BinOp):
        return _ALLOWED_OPS[type(node.op)](_eval_node(node.left), _eval_node(node.right))
    if isinstance(node, ast.UnaryOp):
        return _ALLOWED_OPS[type(node.op)](_eval_node(node.operand))
    raise ValueError(f"Unsupported expression: {type(node).__name__}")


def calc(expression: str) -> dict:
    """Safe calculator tool for arithmetic expressions.

    Args:
        expression: Arithmetic expression with numbers, + - * / ** and parentheses.

    Returns:
        dict: {'status': 'success', 'result': '<number_as_string>'} on success,
              {'status': 'error', 'error_message': '<message>'} on failure.
    """
    print(f"--- Tool: calc called with expression: {expression} ---")
    try:
        tree = ast.parse(expression, mode="eval")
        for n in ast.walk(tree):
            if isinstance(n, (ast.Call, ast.Attribute, ast.Name)):
                raise ValueError("Names/calls are not allowed in calc.")
            if isinstance(n, ast.BinOp) and type(n.op) not in _ALLOWED_OPS:
                raise ValueError("Operator not allowed.")
            if isinstance(n, ast.UnaryOp) and type(n.op) not in _ALLOWED_OPS:
                raise ValueError("Unary operator not allowed.")
        return {"status": "success", "result": str(_eval_node(tree.body))}
    except Exception as e:
        return {"status": "error", "error_message": str(e)}


# --- Agent -----------------------------------------------------------------
root_agent = LlmAgent(
    name="my_agent",
    model=MODEL,
    description="A calculator assistant that evaluates arithmetic expressions with the calc tool.",
    instruction=(
        "You are a helpful calculator assistant. "
        "Whenever the user asks you to compute, calculate, or evaluate any "
        "arithmetic expression or numeric quantity, you MUST call the 'calc' "
        "tool with the expression instead of doing the arithmetic yourself. "
        "Never compute the result in your head, even if it looks easy. "
        "Translate word problems into a plain arithmetic expression using only "
        "numbers, + - * / ** and parentheses before calling calc. "
        "If calc returns status 'success', present the result clearly and show "
        "the expression you evaluated. "
        "If calc returns status 'error', explain the error politely and ask the "
        "user to rephrase the expression."
    ),
    tools=[calc],
)


# --- Chat loop -------------------------------------------------------------
# Only used by `python agents/my_agent/agent.py`.
# Not needed for `adk web` or `adk run`: they only look for `root_agent` above.
async def main():
    runner = InMemoryRunner(agent=root_agent, app_name="calculator_app")
    session = await runner.session_service.create_session(
        app_name="calculator_app", user_id="user"
    )

    print("Calculator agent ready. Type 'quit' to exit.")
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
