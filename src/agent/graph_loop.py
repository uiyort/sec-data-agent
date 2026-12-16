"""Week-3 agent loop rebuilt with LangGraph. Same interface as agent.loop.run_agent.

Has a step limit (RECURSION_LIMIT), a total timeout (TIMEOUT_SECONDS) and the week-3 trace.
Run from the project root: uv run python -m agent.graph_loop
"""
import json
import time
from uuid import uuid4

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import StructuredTool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.prebuilt.tool_node import TOOL_CALL_ERROR_TEMPLATE
from langgraph.types import Command, interrupt

from agent import tracing
from agent.llm import MODEL, make_chat_model
from agent.memory import preference_prompt
from agent.sql_tool import ToolDown
from agent.tools import TOOL_DECLS, TOOLS

load_dotenv()

# ---- boilerplate: wrap week-2 functions as LangChain tools ----
# Argument schema comes from the type hints; the enums in TOOL_DECLS are NOT carried over (note this for 2.3).
LC_TOOLS = [
    StructuredTool.from_function(func=TOOLS[decl.name], name=decl.name, description=decl.description)
    for decl in TOOL_DECLS
]

# = MAX_STEPS 5 in week 3: 5 model runs + 4 tools runs = 9 node runs, plus 1 for START, which is a step of its own
# (checkpoint history of a 3-node graph: step 0 runs __start__, steps 1-3 run the nodes). So N node runs need a
# limit of N + 1. With 9, a question that needs exactly 5 model calls lost its answer (found in week 6).
RECURSION_LIMIT = 10
TIMEOUT_SECONDS = 30  # total time for one run_agent call, same as week 3


# Week 9, 4.3 (4.2): tools whose effect outlives the answer (it changes later conversations, reaches other people, or
# cannot be undone). They run only after the user says yes. The value is the question the user sees: written here and
# not by the model, because a fooled model could ask a misleading one.
NEEDS_CONFIRMATION = {"save_unit_preference": "Save this setting for ALL your future conversations?"}


class AgentState(MessagesState):
    deadline: float  # time.monotonic() 的截止时间
    # Week 8 (multi-turn, design B): names of the tools offered to the model in this turn; None = all of them.
    # Saved by the checkpointer like the rest of the state, so run_graph must pass it on every turn,
    # or the previous turn's choice would carry over.
    tool_names: list[str] | None
    approved: list[str]  # week 9, 4.3: ids of the tool calls the user said yes to, in the current step


class AgentTimeout(Exception):
    """超过总超时。"""


def drop_old_tool_steps(messages: list) -> list:
    """Week 8, 3.3 (design B): what the model is sent. Earlier turns keep only the question and the final answer;
    their tool calls and tool results are left out. The current turn (from the last question on) is sent whole.

    Only what is sent changes: the saved state keeps everything, so the trace and the checkpointer are as before.
    A call and its result are always dropped together, so no call is left without its result.
    """
    last_question = max((i for i, m in enumerate(messages) if isinstance(m, HumanMessage)), default=0)
    earlier = [
        m for m in messages[:last_question]
        if not isinstance(m, ToolMessage) and not (isinstance(m, AIMessage) and m.tool_calls)
    ]
    return earlier + messages[last_question:]


def guard(request, execute):
    """Runs before every tool call. Two reasons not to run it; the model then gets an error as the tool's result,
    so it can go on with the turn.

    1. Week 9, 2.5 (2.4: B + B): the tool was not offered this turn. bind_tools only tells the model which tools it
       has; ToolNode knows every tool of the graph and would run any of them.
    2. Week 9, 4.3: the tool needs a yes from the user and this call did not get one. It only looks at state["approved"],
       so if the confirm node is ever skipped by mistake, the tool does not run.

    Week 15: every call gets a span here, the ones that were not run too.
    """
    name = request.tool_call["name"]
    with tracing.step(f"execute_tool {name}", gen_ai__operation__name="execute_tool", gen_ai__tool__name=name) as span:
        message = checked(request, execute)
        if isinstance(message, ToolMessage) and (error := tracing.tool_error_type(message.text, message.status)):
            tracing.fail(span, error)
        return message


def checked(request, execute):
    name, names = request.tool_call["name"], request.state["tool_names"]
    if not is_offered(name, names):
        error = (f"The tool {name} is not available in this turn, so it was NOT run and nothing was changed. "
                 f"Available tools: {', '.join(names)}. Do not tell the user it was done.")
    elif name in NEEDS_CONFIRMATION and request.tool_call["id"] not in request.state.get("approved", []):
        error = (f"The user was asked to confirm {name} and said no, so it was NOT run and nothing was changed. "
                 "Do not call it again and do not tell the user it was done. Go on with the rest of the request.")
    else:
        return execute(request)
    content = json.dumps({"error": error, "blocked": True})
    return ToolMessage(content, name=name, tool_call_id=request.tool_call["id"], status="error")


def tool_error(error: Exception) -> str:
    """What the model is told when a tool raised; the same words as ToolNode's own (handle_tool_errors=True).
    Week 15: except for ToolDown. The model cannot repair that, so it goes on up and the turn fails."""
    if isinstance(error, ToolDown):
        raise error
    return TOOL_CALL_ERROR_TEMPLATE.format(error=repr(error))


def is_offered(name: str, names: list[str] | None) -> bool:
    return names is None or name in names


def calls_to_confirm(state: AgentState) -> list[dict]:
    return [call for call in state["messages"][-1].tool_calls
            if call["name"] in NEEDS_CONFIRMATION and is_offered(call["name"], state["tool_names"])]


def confirm(state: AgentState) -> dict:
    """Week 9, 4.3: stop and ask the user about the calls that need it. One question, one yes or no for all of them.

    A node of its own, and not inside the tools node: on resume the stopped node runs again from its start, and the
    tools node may hold other calls, which would run twice. This one has no side effects, so it can.
    """
    calls = calls_to_confirm(state)
    questions = []
    for call in calls:
        args = ", ".join(f"{key} = {value!r}" for key, value in call["args"].items())
        questions.append(f"{NEEDS_CONFIRMATION[call['name']]} ({args})")
    answer = interrupt("\n".join(questions))
    # Set on a no as well: the previous step's yes must not carry over.
    return {"approved": [call["id"] for call in calls] if answer == "yes" else []}


def route(state: AgentState) -> str:
    if not state["messages"][-1].tool_calls:
        return END
    return "confirm" if calls_to_confirm(state) else "tools"


def build_graph(tools: list, system_prompt: str | None = None, store=None):
    """Same loop for any tool list. Week 5: the data agent (agent.sql_agent) passes only run_sql.

    system_prompt (week 6) is put in front of every model call but never stored in the state,
    so the history and the trace look the same as before.
    Week 8: tools is every tool the graph may offer; state["tool_names"] picks this turn's subset. One graph
    (one checkpointer) per agent, so a thread keeps its history when the tool choice changes between turns.
    Earlier turns are sent without their tool steps (drop_old_tool_steps).
    store (4.2): long-term memory across threads. With a store and a user_id in the config, the user's saved
    preference is added to the system prompt (agent.memory); it is read again on every call, so a preference saved
    in this turn is used from the next model call on.
    """
    llm = make_chat_model(MODEL)

    def call_model(state: AgentState, config: RunnableConfig) -> dict:
        if time.monotonic() > state["deadline"]:  # no None guard: a missing deadline must fail loudly (KeyError)
            raise AgentTimeout
        names = state["tool_names"]  # KeyError if a caller forgot it, same as deadline
        offered = tools if names is None else [t for t in tools if t.name in names]
        user_id = config["configurable"].get("user_id")
        system = (system_prompt or "") + (preference_prompt(store, user_id) if store and user_id else "")
        prefix = [SystemMessage(system)] if system else []
        with tracing.step(f"chat {MODEL}", gen_ai__operation__name="chat", gen_ai__request__model=MODEL) as span:
            reply = llm.bind_tools(offered).invoke(prefix + drop_old_tool_steps(state["messages"]))
            usage = reply.usage_metadata or {}
            span.set_attributes({f"gen_ai.usage.{key}": usage[key] for key in ("input_tokens", "output_tokens")
                                 if key in usage})
        return {"messages": [reply]}

    builder = StateGraph(AgentState)
    builder.add_node("model", call_model)
    builder.add_node("tools", ToolNode(tools, handle_tool_errors=tool_error, wrap_tool_call=guard))
    builder.add_node("confirm", confirm)
    builder.add_edge(START, "model")
    builder.add_conditional_edges("model", route, ["confirm", "tools", END])
    builder.add_edge("confirm", "tools")
    builder.add_edge("tools", "model")
    # Week 6: the checkpointer saves the state after every step, so a failed run can still show what it did.
    # In memory only, and it keeps every run until the process ends (fine for an eval of ~30 trials).
    return builder.compile(checkpointer=InMemorySaver(), store=store)


graph = build_graph(LC_TOOLS)  # the week-2/4 agent; evals/run_eval.py (v0.1) runs this one


def tool_result(content: str) -> dict:
    """Our tools return JSON; ToolNode's own errors (unknown tool, wrong arguments) are plain text."""
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        return {"error": content}


def build_trace(messages: list, partial: bool = False) -> dict:
    """Rebuild the week-3 trace from the history.

    steps:      one entry per model call (each AIMessage): {"step", "input_tokens", "output_tokens"}
    tool_calls: one entry per tool call: {"name", "args", "result"}; result is matched to its call by id
    partial:    True for a run that stopped early (week 6). The last model call may have asked for tools
                that never ran; their result is None. In a finished run an unmatched call is still a bug.
    """
    steps = []
    step = 1
    for m in messages:
        if isinstance(m, AIMessage):
            steps.append({
                "step": step,
                "input_tokens": m.usage_metadata["input_tokens"],
                "output_tokens": m.usage_metadata["output_tokens"],
            })
            step += 1

    results = {m.tool_call_id: tool_result(m.content) for m in messages if isinstance(m, ToolMessage)}

    tool_calls = []
    for m in messages:
        if isinstance(m, AIMessage):
            for call in m.tool_calls:
                tool_calls.append({
                    "name": call["name"],
                    "args": call["args"],
                    "result": results.get(call["id"]) if partial else results[call["id"]],
                })
    return {"steps": steps, "tool_calls": tool_calls}


def run_agent(question: str) -> dict:
    return run_graph(graph, question)


def run_graph(compiled, question: str, thread_id: str | None = None, tool_names: list[str] | None = None,
              user_id: str | None = None) -> dict:
    """Run one turn through a compiled graph; returns {"text", "trace"} or {"text": None, "error", "trace"}.
    Week 9, 4.3: or {"text": None, "ask", "thread_id", "trace"} when it stopped to ask the user something; show them
    "ask" and pass their answer to resume_graph. Without an answer, nothing is done.

    Week 8: pass the same thread_id to continue a conversation. None = a new thread, so a single question
    sees no other history (the evals rely on this). tool_names: this turn's tools (None = all of the graph's).
    user_id (4.2): whose long-term memory to use; None = none.
    """
    config = run_config(thread_id or str(uuid4()), user_id)
    # The saved state holds every earlier turn; the trace must only show this one (week 8, 1.2 ③).
    start = len(compiled.get_state(config).values.get("messages", []))
    turn = {"messages": [HumanMessage(question)], "deadline": time.monotonic() + TIMEOUT_SECONDS,
            "tool_names": tool_names, "approved": []}
    return invoke(compiled, turn, config, start)


def resume_graph(compiled, approved: bool, thread_id: str, user_id: str | None = None) -> dict:
    """Week 9, 4.3: go on with a turn that stopped to ask; returns the same as run_graph, for the whole turn.

    approved: only True is a yes. "no" is a non-empty string, so a truthiness test would read it as a yes.
    The time limit starts again: the time the user took to answer is not the agent's.
    """
    config = run_config(thread_id, user_id)
    state = compiled.get_state(config)
    if not state.interrupts:
        raise ValueError(f"nothing to answer in thread {thread_id}")
    messages = state.values["messages"]
    start = max(i for i, m in enumerate(messages) if isinstance(m, HumanMessage))
    command = Command(resume="yes" if approved is True else "no",
                      update={"deadline": time.monotonic() + TIMEOUT_SECONDS})
    return invoke(compiled, command, config, start)


def run_config(thread_id: str, user_id: str | None) -> dict:
    return {"recursion_limit": RECURSION_LIMIT, "configurable": {"thread_id": thread_id, "user_id": user_id}}


def invoke(compiled, graph_input, config: dict, start: int) -> dict:
    """Run the graph until it ends or stops to ask. start: where this turn's messages begin in the saved state."""
    try:
        final = compiled.invoke(graph_input, config=config)
    except GraphRecursionError:
        # Week 13: error_type is for code (the API maps it to a status code); error is the wording for people
        return {"text": None, "error_type": "step_limit",
                "error": f"超过最大步数（recursion_limit={RECURSION_LIMIT}），没有得到最终回答",
                "trace": saved_trace(compiled, config, start)}
    except AgentTimeout:
        return {"text": None, "error_type": "timeout", "error": f"超过总超时 {TIMEOUT_SECONDS} 秒，没有得到最终回答",
                "trace": saved_trace(compiled, config, start)}
    except Exception as e:  # an API error (429, 503) or a bug: still raised, with what the turn did for the audit record
        e.trace = saved_trace(compiled, config, start)
        raise
    if "__interrupt__" in final:
        return {"text": None, "ask": final["__interrupt__"][0].value, "thread_id": config["configurable"]["thread_id"],
                "trace": saved_trace(compiled, config, start)}
    return {"text": final["messages"][-1].text, "trace": build_trace(final["messages"][start:])}


def saved_trace(compiled, config: dict, start: int) -> dict:
    """Week 6: the trace of a run that stopped early, from the last state the checkpointer saved."""
    messages = compiled.get_state(config).values.get("messages", [])
    return build_trace(messages[start:], partial=True)


if __name__ == "__main__":
    print(run_agent("(3+4)*5 等于多少？"))
