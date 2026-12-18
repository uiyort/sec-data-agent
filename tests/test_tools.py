from agent.dispatch import TOOLS, run_tool

# calculate: normal, divide by 0, unknown operator, not a number
# query_sales: normal (count checked), unknown region, no filter at all
# run_tool: missing argument, extra argument, unknown tool, the tool itself fails

def test_calculate_normal():
    assert run_tool("calculate", {"a": 10, "b": 5, "op": "+"}) == {"result": 15}

def test_calculate_divide_by_zero():
    assert run_tool("calculate", {"a": 10, "b": 0, "op": "/"}) == {"error": "除数不能为零"}

def test_calculate_invalid_operator():
    assert run_tool("calculate", {"a": 10, "b": 5, "op": "^"}) == {"error": "无效的运算符: ^. 仅支持 +, -, *, /, ×"}

def test_calculate_non_numeric():
    assert run_tool("calculate", {"a": "ten", "b": 5, "op": "+"}) == {"error": "操作数必须是数字"}

def test_query_sales_normal():
    result = run_tool("query_sales", {"region": "华东", "product": "笔记本"})
    assert "rows" in result and "count" in result

def test_query_sales_invalid_region():
    result = run_tool("query_sales", {"region": "西北"})
    assert "error" in result

def test_query_sales_no_conditions():
    result = run_tool("query_sales", {})
    assert "error" in result

def test_run_tool_missing_params():
    result = run_tool("calculate", {"a": 10, "op": "+"})  # 缺 b
    assert "error" in result

def test_run_tool_extra_params():
    result = run_tool("calculate", {"a": 10, "b": 5, "op": "+", "extra": 1})
    assert "error" in result

def test_run_tool_nonexistent_tool():
    result = run_tool("nonexistent_tool", {"a": 10})
    assert "error" in result

def test_run_tool_internal_error_with_exception(monkeypatch):
    # a tool that raises inside
    monkeypatch.setitem(TOOLS, "boom", lambda: 1 / 0)
    result = run_tool("boom", {})
    assert "error" in result


