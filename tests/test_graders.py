"""Tests for agent.graders. One example is given; add the rest yourself (see exercises.md 3.3a)."""
from agent.graders import grade_answer, grade_steps, grade_tools


def test_grade_answer_passes_when_all_required_words_present():
    expected = {"must_include": ["35"], "must_not_include": []}
    assert grade_answer("(3+4)×5 等于 35。", expected) is True


# TODO: at least one more test per grader, including the cases listed in exercises.md
#每个 grader 至少补 1 个测试，并且一定要覆盖下面 3 种情况：`text` 是 `None`；不调工具时 trace 里没有 `tool_calls`；sales-001 那种"出现了数字就判失败"。
def test_grade_answer_fails_when_text_is_none():
    expected = {"must_include": ["35"], "must_not_include": []}
    assert grade_answer(None, expected) is False

def test_grade_tools_fails_when_tool_calls_missing():
    trace = {}
    #"expected_tools": [{"name": "query_sales", "args": {"region": "华南", "product": "键盘"}}]
    expected_tools =[{"name": "tool1", "args": {}}]
    assert grade_tools(trace, expected_tools) is False

def test_grade_steps_fails_when_steps_exceed_expected():
    trace = {"steps": [{"step": i} for i in range(1, 6)]}
    expected_steps = 3
    assert grade_steps(trace, expected_steps) is False


def test_grade_tools_passes_when_no_tool_expected_and_none_called():
    #"expected_tools": [{"name": "query_sales", "args": {"region": "华南", "product": "键盘"}}]
    assert grade_tools({}, []) is True

def test_grade_answer_fails_when_forbidden_number_present():
    expected = {"must_include": ["笔记本", "显示器", "键盘"], "must_not_include": ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"]}
    assert grade_answer("华南的电脑卖了10台。", expected) is False

def test_grade_answer_passes_when_required_number_present():
    expected = {"must_include": ["10400"], "must_not_include": []}
    assert grade_answer("华南地区笔记本的销售额是 10,400 元（单价 5,200 元 × 数量 2）。", expected) is True

#用这个真实的 trace（`args`、`result` 随便填），给 `grade_tools` 和 `grade_steps` 各写 1 个**应该返回 `True`** 的测试。calc-001 的预期是 `["calculate", "calculate"]`、3 步。

def test_grade_tools_passes_when_tools_called_correctly():
    trace = {
    "steps": [{"step": 1}, {"step": 2}, {"step": 3}],
    "tool_calls": [
        {"name": "calculate", "args": {...}, "result": {...}},
        {"name": "calculate", "args": {...}, "result": {...}},
    ],
    "final_answer": "(3+4)×5 等于 35。",
}
    #"expected_tools": [{"name": "calculate", "args": {...}}, {"name": "calculate", "args": {...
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