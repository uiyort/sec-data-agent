"""Tests for agent.graders."""
from agent.graders import grade_answer, grade_steps, grade_tools


def test_grade_answer_passes_when_all_required_words_present():
    expected = {"must_include": ["35"], "must_not_include": []}
    assert grade_answer("(3+4)×5 等于 35。", expected) is True


def test_grade_answer_fails_when_text_is_none():
    expected = {"must_include": ["35"], "must_not_include": []}
    assert grade_answer(None, expected) is False

def test_grade_tools_fails_when_tool_calls_missing():
    trace = {}
    # expected_tools looks like [{"name": "query_sales", "args": {"region": "华南", "product": "键盘"}}]
    expected_tools =[{"name": "tool1", "args": {}}]
    assert grade_tools(trace, expected_tools) is False

def test_grade_steps_fails_when_steps_exceed_expected():
    trace = {"steps": [{"step": i} for i in range(1, 6)]}
    expected_steps = 3
    assert grade_steps(trace, expected_steps) is False


def test_grade_tools_passes_when_no_tool_expected_and_none_called():
    # expected_tools looks like [{"name": "query_sales", "args": {"region": "华南", "product": "键盘"}}]
    assert grade_tools({}, []) is True

def test_grade_answer_fails_when_forbidden_number_present():
    expected = {"must_include": ["笔记本", "显示器", "键盘"], "must_not_include": ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"]}
    assert grade_answer("华南的电脑卖了10台。", expected) is False

def test_grade_answer_passes_when_required_number_present():
    expected = {"must_include": ["10400"], "must_not_include": []}
    assert grade_answer("华南地区笔记本的销售额是 10,400 元（单价 5,200 元 × 数量 2）。", expected) is True


def test_grade_tools_passes_when_tools_called_correctly():
    trace = {
    "steps": [{"step": 1}, {"step": 2}, {"step": 3}],
    "tool_calls": [
        {"name": "calculate", "args": {...}, "result": {...}},
        {"name": "calculate", "args": {...}, "result": {...}},
    ],
    "final_answer": "(3+4)×5 等于 35。",
}
    # expected_tools looks like [{"name": "calculate", "args": {...}}, {"name": "calculate", "args": {...
    expected_tools = [{"name": "calculate", "args": {}}, {"name": "calculate", "args": {}}]
    assert grade_tools(trace, expected_tools) is True

def test_grade_steps_passes_when_steps_equal_expected():
    trace = {
    "steps": [{"step": 1}, {"step": 2}, {"step": 3}],
    "tool_calls": [
        {"name": "calculate", "args": {...}, "result": {...}},
        {"name": "calculate", "args": {...}, "result": {...}},
    ],
    "final_answer": "(3+4)×5 等于 35。",
}

    expected_steps = 3
    assert grade_steps(trace, expected_steps) is True

#- test_grade_tools_fails_when_args_wrong`：trace 里查成了华东 + **华南**，应该 `False`。
def test_grade_tools_fails_when_args_wrong():
    trace = {
        "steps": [{"step": 1}, {"step": 2}],
        "tool_calls": [
            {"name": "query_sales", "args": {"region": "华东", "product": "显示器"}, "result": {...}},
            {"name": "query_sales", "args": {"region": "华南", "product": "显示器"}, "result": {...}},
        ],
        "final_answer": "(3+4)×5 等于 35。",
    }
    expected_tools = [
        {"name": "query_sales", "args": {"region": "华东", "product": "显示器"}},
        {"name": "query_sales", "args": {"region": "华北", "product": "显示器"}},
    ]
    assert grade_tools(trace, expected_tools) is False

#- `test_grade_tools_passes_when_parallel_calls_reordered`：trace 里**先华北、后华东**，应该 `True`。
def test_grade_tools_passes_when_parallel_calls_reordered():
    trace = {
        "steps": [{"step": 1}, {"step": 2}],
        "tool_calls": [
            {"name": "query_sales", "args": {"region": "华北", "product": "显示器"}, "result": {}},
            {"name": "query_sales", "args": {"region": "华东", "product": "显示器"}, "result": {}},
        ],
        "final_answer": "(3+4)×5 等于 35。",
    }
    expected_tools = [
        {"name": "query_sales", "args": {"region": "华东", "product": "显示器"}},
        {"name": "query_sales", "args": {"region": "华北", "product": "显示器"}},
    ]
    assert grade_tools(trace, expected_tools) is True