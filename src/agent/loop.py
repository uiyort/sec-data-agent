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
    """One model call."""
    return get_client().models.generate_content(model=MODEL, contents=contents, config=CONFIG)

def with_retry(func, *args, **kwargs):
    """Call func; on an API error, try again while should_retry says so."""
    MAX_ATTEMPTS = 5
    attempt = 0
    while attempt < MAX_ATTEMPTS:
        try:
            return func(*args, **kwargs)
        except errors.APIError as e:
            if should_retry(e) and attempt < MAX_ATTEMPTS - 1:
                attempt += 1
                wait_time = 2 ** attempt + random.uniform(0, 1)  # exponential backoff with jitter
                print(f"Call failed, trying again in {wait_time:.2f} s (attempt {attempt})...")
                time.sleep(wait_time)
            else:
                raise 


TIMEOUT_SECONDS = 30  # total time for one run


def run_agent(question: str) -> dict:
    contents = [types.Content(role="user", parts=[types.Part.from_text(text=question)])]
    trace = {}  # collects every step; returned in the result
    start_time = time.monotonic()
    for step in range(1, MAX_STEPS + 1):
        # total timeout
        elapsed_time = time.monotonic() - start_time
        if elapsed_time > TIMEOUT_SECONDS:
            print(f"Total timeout of {TIMEOUT_SECONDS} s reached, stopping")
            return {"text": None, "error": f"超过总超时 {TIMEOUT_SECONDS} 秒，停止循环", "trace": trace}
        # ask the model
        try:
            resp = with_retry(call_model, contents)
        except errors.APIError as e: 
            print(f"Model call failed: {e}")
            return {"text": None, "error": str(e), "trace": trace}
        trace.setdefault("steps", []).append({"step": step, 
                                              "input_tokens": resp.usage_metadata.prompt_token_count or 0, 
                                              "output_tokens": (resp.usage_metadata.candidates_token_count or 0 )+ (resp.usage_metadata.thoughts_token_count or 0)})
        # the model's reply goes into the history
        contents.append(resp.candidates[0].content)
        # no tool calls means this is the final answer
        if not resp.function_calls:
            print(f"Step {step}: final answer")
            trace["output"] = resp.text
            return {"text": resp.text, "trace": trace}
        # run every tool call of this step (run_tool checks each one)
        result_parts = []
        for call in resp.function_calls:
            result = run_tool(call.name, call.args)
            trace.setdefault("tool_calls", []).append({"name": call.name, "args": call.args, "result": result})
            result_parts.append(types.Part.from_function_response(name=call.name, response=result))
        # the tool results go into the history
        contents.append(types.Content(role="user", parts=result_parts))
        print(f"Step {step}")
    return {"text": None, "error": f"超过最大步数 {MAX_STEPS}，没有得到最终回答", "trace": trace}  # the trace is returned on every exit


def should_retry(e: errors.APIError) -> bool:
    """Retry only what can succeed later without a change on our side."""
    # Retry: 503 (model busy), 429 per-minute limit. Do not: 429 daily quota used up, 400 bad request,
    # 404 unknown model; those need a change first.
    if e.code == 503:
        return True
    elif e.code == 429 and e.message and " day limit exceeded" in e.message:
        return False
    elif e.code == 429 and e.message and " day limit exceeded" not in e.message:
        return True
    elif e.code == 400 and e.message and "INVALID_ARGUMENT" in e.status or e.code == 404 and e.message and "NOT_FOUND" in e.status:
        return False
    else:
        return False
