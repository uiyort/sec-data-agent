"""Tools the model can call: Python functions plus their declarations.

Moved from experiments/week02/ (calculate.py, from_csv.py). Logic unchanged.
"""
import csv
from pathlib import Path

from google.genai import types

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# ---- calculate ----
OPERATORS = ["+", "-", "*", "/", "×"]


def calculate(a: float, op: str, b: float) -> dict:
    if op not in OPERATORS:
        return {"error": f"无效的运算符: {op}. 仅支持 {', '.join(OPERATORS)}"}
    elif a is None or b is None:
        return {"error": "操作数不能为 None"}
    elif not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
        return {"error": "操作数必须是数字"}
    elif op == "+":
        return {"result": a + b}
    elif op == "-":
        return {"result": a - b}
    elif op == "*" or op == "×":
        return {"result": a * b}
    elif op == "/":
        if b == 0:
            return {"error": "除数不能为零"}
        return {"result": a / b}


calculate_decl = types.FunctionDeclaration(
    name="calculate",
    description="计算两个数的加减乘除",
    parameters_json_schema={
        "type": "object",
        "properties": {
            "a": {"type": "number", "description": "第一个操作数"},
            "op": {"type": "string", "enum": OPERATORS, "description": f"运算符，支持 {', '.join(OPERATORS)}"},
            "b": {"type": "number", "description": "第二个操作数"},
        },
        "required": ["a", "op", "b"],
    },
)

# ---- query_sales ----
SALES_FILE = PROJECT_ROOT / "data" / "sales.csv"  # 路径写死，模型看不到
REGIONS = ["华东", "华南", "华北"]
PRODUCTS = ["笔记本", "显示器", "键盘"]


def query_sales(region: str | None = None, product: str | None = None) -> dict:
    """读取 CSV 文件并返回按条件筛选后的结果。"""
    if region is None and product is None:
        return {"error": "至少要传一个条件：region 或 product"}
    if region is not None and region not in REGIONS:
        return {"error": f"无效的地区: {region}. 仅支持 {', '.join(REGIONS)}"}
    if product is not None and product not in PRODUCTS:
        return {"error": f"无效的产品: {product}. 仅支持 {', '.join(PRODUCTS)}"}

    try:
        with open(SALES_FILE, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = [
                row
                for row in reader
                if (region is None or row["region"] == region)
                and (product is None or row["product"] == product)
            ]
            return {"rows": rows, "count": len(rows)}
    except FileNotFoundError:
        return {"error": f"文件不存在: {SALES_FILE.name}"}


query_sales_decl = types.FunctionDeclaration(
    name="query_sales",
    description="查询销售数据 CSV 文件，按地区和产品筛选",
    parameters_json_schema={
        "type": "object",
        "properties": {
            "region": {"type": "string", "enum": REGIONS, "description": f"地区，支持 {', '.join(REGIONS)}"},
            "product": {"type": "string", "enum": PRODUCTS, "description": f"产品，支持 {', '.join(PRODUCTS)}"},
        },
        "anyOf": [{"required": ["region"]}, {"required": ["product"]}],
    },
)

# ---- registry ----
TOOLS = {"calculate": calculate, "query_sales": query_sales}
TOOL_DECLS = [calculate_decl, query_sales_decl]
