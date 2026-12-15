"""Run a tool call from the model. Never raises: every problem becomes {"error": ...}.

Moved from experiments/week02/run_tool.py. Logic unchanged.
"""
import inspect

from agent.tools import TOOLS


def run_tool(name: str, args: dict) -> dict:
    if name in TOOLS:
        try:
            inspect.signature(TOOLS[name]).bind(**args)  # 只核对参数，不执行函数
        except TypeError as e:
            return {"error": f"参数错误：{e}"}
        try:
            return TOOLS[name](**args)
        except Exception as e:# noqa: BLE001 run_tool 无论如何都不抛异常
            return {"error": f"执行工具 {name} 时出错：{e}"} 
    else:
        return {"error": f"未知工具 {name},可用的工具有: {list(TOOLS.keys())}"}
