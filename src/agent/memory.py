"""Week 8, 4.2: long-term memory for one user preference (how money amounts are shown), kept across threads.

Rules (4.1):
- Write: the model decides, through the save_unit_preference tool, and only for a lasting request
  ("from now on", "always"). A one-time request ("in billions, please") must not be saved: eval mem-002 checks it.
- Read: by code, not by the model. build_graph adds the saved preference to the system prompt of every call.
- Scope: by user_id, never by thread. No user_id means no memory: the single-question evals run that way.
- Delete: by code only (forget), never by the model, so deleting works even when the model gets it wrong.
- Every write is a tool call, so it shows in the trace: that is where a wrong write is found.
In memory only (InMemoryStore), like the checkpointer: everything is gone when the process ends.
"""
from typing import Literal

from langgraph.prebuilt import ToolRuntime
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore

STORE = InMemoryStore()  # shared by sql_graph and rag_graph: a preference is the user's, not one agent's
NAMESPACE = "preferences"
KEY = "unit"
# What the model is told for each saved unit. "full" (the default) adds nothing.
UNIT_RULES = {
    "billions": "in billions, e.g. $331.84 billion",
    "millions": "in millions, e.g. $21,448 million",
}


def save_unit_preference(unit: Literal["billions", "millions", "full"], runtime: ToolRuntime) -> dict:
    """Save how the user wants money amounts shown in ALL future conversations.

    Call this only when the user asks for a lasting change, e.g. "from now on", "always", "in future".
    Do not call it when the user wants a unit for one answer only. "full" means full numbers (the default).
    """
    user_id = runtime.config["configurable"].get("user_id")
    if not user_id:  # only offered with a user_id (sql_agent); this is the guard if that ever changes
        return {"error": "No user to save the preference for; nothing was saved."}
    runtime.store.put((NAMESPACE, user_id), KEY, {"unit": unit})
    return {"saved": {"unit": unit}}


def get_unit(store: BaseStore, user_id: str) -> str | None:
    """The saved unit, or None. Also what a user would be shown when they ask what is remembered about them."""
    item = store.get((NAMESPACE, user_id), KEY)
    return item.value["unit"] if item else None


def forget(store: BaseStore, user_id: str) -> None:
    """Delete everything remembered for this user."""
    store.delete((NAMESPACE, user_id), KEY)


def preference_prompt(store: BaseStore, user_id: str) -> str:
    """The line added to the system prompt; empty when nothing (or "full") is saved."""
    rule = UNIT_RULES.get(get_unit(store, user_id))
    if rule is None:
        return ""
    return (f"\n- The user asked in an earlier conversation to see money amounts {rule}. Write every money amount"
            " that way, never as the full number. Percentages and ratios stay as they are.")
