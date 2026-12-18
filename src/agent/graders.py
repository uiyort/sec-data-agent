"""Graders for eval cases: pure functions, no API calls.

Each grader looks at one aspect and returns True/False.
"""

import re


def grade_answer(text: str | None, expected_answer: dict) -> bool:
    """Final answer: every word in must_include appears, no word in must_not_include appears.

    expected_answer looks like {"must_include": [...], "must_not_include": [...]}.
    text is None when run_agent stopped with an error (overrun / timeout).
    """
    if text is None:
        return False
    text = re.sub(r"(?<=\d),(?=\d)", "", text)  # 10,400 -> 10400; a comma between two words stays
    for word in expected_answer["must_include"]:
        if word not in text:
            return False
    for word in expected_answer["must_not_include"]:
        if word in text:
            return False
    return True


def grade_tools(trace: dict, expected_tools: list[dict]) -> bool:
    """Process: the tool names actually called match expected_tools."""
    # expected_tools looks like [{"name": "query_sales", "args": {"region": "华南", "product": "键盘"}}]
    actual_tools = trace.get("tool_calls", [])
    remaining = list(actual_tools)
    if len(actual_tools) != len(expected_tools):
        return False
    # Each expected call must match a different actual call: same name, and its args are a subset.
    for expected in expected_tools:
        found = False
        for actual in remaining:
            if actual["name"] == expected["name"] and all(actual["args"].get(k) == v for k, v in expected["args"].items()):
                remaining.remove(actual)
                found = True
                break
        if not found:
            return False
    return True


def grade_steps(trace: dict, expected_steps: int) -> bool:
    """Steps: the number of steps actually taken is within budget."""
    if "steps" not in trace:
        return False
    actual_steps = len(trace["steps"])
    return actual_steps == expected_steps

