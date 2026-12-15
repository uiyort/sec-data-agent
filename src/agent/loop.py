"""Agent loop: keep asking the model and running tools until it gives a final answer."""
import random
import time

from google.genai import errors, types

from agent.dispatch import run_tool
from agent.llm import MODEL, get_client
from agent.tools import TOOL_DECLS

CONFIG = types.GenerateContentConfig(tools=[types.Tool(function_declarations=TOOL_DECLS)])
MAX_STEPS = 5



def call_model(contents: list) -> types.GenerateContentResponse:
    """调一次模型（样板）。"""
    return get_client().models.generate_content(model=MODEL, contents=contents, config=CONFIG)

def with_retry(func, *args, **kwargs):
    """调用 func，出错时按 should_retry 判断是否重试。"""
    MAX_ATTEMPTS = 5
    attempt = 0
    while attempt < MAX_ATTEMPTS:
        try:
            return func(*args, **kwargs)
        except errors.APIError as e:
            if should_retry(e) and attempt < MAX_ATTEMPTS - 1:
                attempt += 1
                wait_time = 2 ** attempt + random.uniform(0, 1)  # 指数退避加抖动
                print(f"调用失败，等待 {wait_time:.2f} 秒后重试（第 {attempt} 次）...")
                time.sleep(wait_time)
            else:
                raise 


TIMEOUT_SECONDS = 30  # 默认总超时 30 秒


def run_agent(question: str) -> dict:
    contents = [types.Content(role="user", parts=[types.Part.from_text(text=question)])]
    trace = {}  # 用来收集每一轮的 trace，最终放进返回的 dict
    start_time = time.monotonic()
    for step in range(1, MAX_STEPS + 1):
        # 检查总超时
        elapsed_time = time.monotonic() - start_time
        if elapsed_time > TIMEOUT_SECONDS:
            print(f"超过总超时 {TIMEOUT_SECONDS} 秒，停止循环")
            return {"text": None, "error": f"超过总超时 {TIMEOUT_SECONDS} 秒，停止循环", "trace": trace}
        # 问模型
        try:
            resp = with_retry(call_model, contents)
        except errors.APIError as e: 
            print(f"调用模型时出错：{e}")
            return {"text": None, "error": str(e), "trace": trace}
        trace.setdefault("steps", []).append({"step": step, 
                                              "input_tokens": resp.usage_metadata.prompt_token_count or 0, 
                                              "output_tokens": (resp.usage_metadata.candidates_token_count or 0 )+ (resp.usage_metadata.thoughts_token_count or 0)})
        # 模型这一轮的回复放进历史
        contents.append(resp.candidates[0].content)
        # 停止条件：没有工具调用就是最终回答
        if not resp.function_calls:
            print(f"第 {step} 轮：模型给出最终回答")
            trace["output"] = resp.text
            return {"text": resp.text, "trace": trace}
        # 执行这一轮所有的工具调用（run_tool 做 3 道检查）
        result_parts = []
        for call in resp.function_calls:
            result = run_tool(call.name, call.args)
            trace.setdefault("tool_calls", []).append({"name": call.name, "args": call.args, "result": result})
            result_parts.append(types.Part.from_function_response(name=call.name, response=result))
        # 工具结果放进历史
        contents.append(types.Content(role="user", parts=result_parts))
        print(f"第 {step} 轮")  # 想打印更多信息就自己加
    return {"text": None, "error": f"超过最大步数 {MAX_STEPS}，没有得到最终回答", "trace": trace}  # 超过 MAX_STEPS 也要返回 trace


# 构造出来以后，e.code 是 429，e.message 是 message 那一段
def should_retry(e: errors.APIError) -> bool:
    """判断是否应该重试。"""
    #  503 模型太忙Y不忙就可
    # 429 每分钟请求太多Y不多九颗
    # 429 每天额度用完N有额度再试
    # 400 请求格式错N修改格式
    # 404 模型名不存在N换模型
    # 200，但`finish_reason` 是 `MAX_TOKENS`N有token再试
    if e.code == 503:
        return True
    # 429 每分钟请求太多Y不多九颗
    elif e.code == 429 and e.message and " day limit exceeded" in e.message:
        return False
    elif e.code == 429 and e.message and " day limit exceeded" not in e.message:
        return True
    elif e.code == 400 and e.message and "INVALID_ARGUMENT" in e.status or e.code == 404 and e.message and "NOT_FOUND" in e.status:
        return False
    else:
        return False
