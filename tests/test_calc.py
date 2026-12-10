"""Unit tests for the Lab 4 Task 1 calc() tool.

Imports calc directly from agents/my_agent/agent.py. That module imports
google.adk, so run this inside the venv where google-adk is installed:

    .venv/bin/python tests/test_calc.py     # plain asserts, no pytest needed
    # or: .venv/bin/python -m pytest tests/test_calc.py -v
"""

import os
import sys

sys.path.insert(
    0, os.path.join(os.path.dirname(__file__), "..", "agents", "my_agent")
)

from agent import calc  # noqa: E402


def test_multiply_add():
    assert calc("123*456+789") == {"status": "success", "result": "56877"}


def test_power_subtract():
    assert calc("2**10-24") == {"status": "success", "result": "1000"}


def test_handout_prompts():
    assert calc("12*(3+4)") == {"status": "success", "result": "84"}
    assert calc("(25-7)/3 + 2**5") == {"status": "success", "result": "38.0"}


def test_illegal_expressions_error():
    for expr in ["__import__('os')", "x + 1", "5 % 2", "1/0", ""]:
        out = calc(expr)
        assert out["status"] == "error", (expr, out)
        assert out["error_message"]


if __name__ == "__main__":
    test_multiply_add()
    test_power_subtract()
    test_handout_prompts()
    test_illegal_expressions_error()
    print("All calc() tests passed.")
