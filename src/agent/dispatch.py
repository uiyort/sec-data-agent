"""Run a tool call from the model. Never raises: every problem becomes {"error": ...}.
"""
import inspect

from agent.tools import TOOLS


def run_tool(name: str, args: dict) -> dict:
    if name in TOOLS:
        try:
            inspect.signature(TOOLS[name]).bind(**args)  # checks the arguments without running the function
        except TypeError as e:
            return {"error": f"参数错误：{e}"}
        try:
            return TOOLS[name](**args)
        except Exception as e:# noqa: BLE001 run_tool never raises
            return {"error": f"执行工具 {name} 时出错：{e}"} 
    else:
        return {"error": f"未知工具 {name},可用的工具有: {list(TOOLS.keys())}"}
