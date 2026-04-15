"""Custom Copilot SDK tools wrapping the Discovery World API."""

from __future__ import annotations

import json
from typing import Optional

from pydantic import BaseModel, Field
from copilot import define_tool

from dw_state import DWState

# Module-level state — set by main.py before session starts
_state: DWState | None = None


def set_state(state: DWState) -> None:
    global _state
    _state = state


def _get_state() -> DWState:
    if _state is None:
        raise RuntimeError("DWState not initialised. Call load_scenario first.")
    return _state


# ── Tool parameter models ────────────────────────────────────────────


class LoadScenarioParams(BaseModel):
    scenario_name: str = Field(
        description=(
            "Name of the scenario to load. Valid names include: "
            "Tutorial, Combinatorial Chemistry, Archaeology Dating, "
            "Plant Nutrients, Reactor Lab, Lost in Translation, Space Sick, "
            "Proteomics, It's (not) Rocket Science!, "
            "Small Skills: Dialog Test, Small Skills: Pick and Place Test, etc."
        )
    )
    difficulty: str = Field(
        default="Normal",
        description="Difficulty level: Easy, Normal, or Challenge.",
    )
    seed: int = Field(
        default=0,
        description="Random seed for scenario generation.",
    )


class PerformActionParams(BaseModel):
    action: str = Field(
        description=(
            "The action name, e.g. PICKUP, DROP, PUT, OPEN, CLOSE, ACTIVATE, "
            "DEACTIVATE, TALK, EAT, READ, USE, MOVE_DIRECTION, ROTATE_DIRECTION, "
            "TELEPORT_TO_LOCATION, TELEPORT_TO_OBJECT, DISCOVERY_FEED_GET_UPDATES, "
            "DISCOVERY_FEED_GET_POST_BY_ID. "
            "For dialog responses, set this to 'DIALOG' and put the option number in arg1."
        )
    )
    arg1: Optional[str] = Field(
        default=None,
        description=(
            "First argument. Usually an object UUID (integer as string), "
            "a direction ('north','south','east','west'), a location name, "
            "or a dialog option number."
        ),
    )
    arg2: Optional[str] = Field(
        default=None,
        description="Second argument (object UUID as string), if the action requires two objects.",
    )


class EmptyParams(BaseModel):
    pass


class ThinkParams(BaseModel):
    thought: str = Field(
        description=(
            "Your reasoning, analysis, or plan. Use this to think through "
            "complex decisions, interpret observations, form hypotheses, or "
            "plan multi-step actions before committing."
        )
    )


class SaveNoteParams(BaseModel):
    key: str = Field(
        description=(
            "A short label for this note, e.g. 'measurements', 'hypothesis', "
            "'npc-instructions', 'task-checklist'. Re-using a key overwrites the previous note."
        )
    )
    content: str = Field(
        description="The note content. Keep it concise — max 2000 characters.",
    )


class ReadNotesParams(BaseModel):
    key: Optional[str] = Field(
        default=None,
        description="Read a specific note by key. Omit to list all notes.",
    )


class DeleteNoteParams(BaseModel):
    key: str = Field(description="The key of the note to delete.")


# ── Tool definitions ─────────────────────────────────────────────────


@define_tool(
    name="load_scenario",
    description="Load a Discovery World scenario. Must be called before any other tool.",
)
async def load_scenario(params: LoadScenarioParams) -> str:
    state = _get_state()
    return state.load_scenario(params.scenario_name, params.difficulty, params.seed)


@define_tool(
    name="observe_environment",
    description=(
        "Get the current observation: accessible objects (with UUIDs), "
        "inventory, agent location, dialog box, task progress, and last action message."
    ),
    skip_permission=True,
)
async def observe_environment(params: EmptyParams) -> str:
    state = _get_state()
    obs = state.get_observation()
    return json.dumps(obs, indent=2)


@define_tool(
    name="get_visual_observation",
    description="Get a base64-encoded PNG image of the current game view.",
    skip_permission=True,
)
async def get_visual_observation(params: EmptyParams) -> str:
    state = _get_state()
    img = state.get_vision()
    if img is None:
        return "No image available."
    return img


@define_tool(
    name="perform_action",
    description=(
        "Execute an action in the game world, then advance the simulation one tick. "
        "For normal actions: set action name + arg1/arg2 (object UUIDs as strings). "
        "For dialog: set action='DIALOG' and arg1 to the dialog option number. "
        "For movement: action='MOVE_DIRECTION', arg1='north'|'south'|'east'|'west'. "
        "For rotation: action='ROTATE_DIRECTION', arg1=direction. "
        "For teleport: action='TELEPORT_TO_LOCATION', arg1=location name. "
        "For teleport to object: action='TELEPORT_TO_OBJECT', arg1=object UUID."
    ),
)
async def perform_action(params: PerformActionParams) -> str:
    state = _get_state()

    # Build the action JSON
    if params.action == "DIALOG":
        # Dialog response
        try:
            option_int = int(params.arg1)
        except (TypeError, ValueError):
            return f"Error: dialog option must be an integer, got '{params.arg1}'"
        action_json = {"chosen_dialog_option_int": option_int}
    else:
        action_json: dict = {"action": params.action}
        if params.arg1 is not None:
            # Try to parse as int (UUID) if it looks numeric
            try:
                action_json["arg1"] = int(params.arg1)
            except ValueError:
                action_json["arg1"] = params.arg1
        if params.arg2 is not None:
            try:
                action_json["arg2"] = int(params.arg2)
            except ValueError:
                action_json["arg2"] = params.arg2

    result = state.perform_action(action_json)
    return json.dumps(result, indent=2)


@define_tool(
    name="list_available_actions",
    description=(
        "List all available actions and their argument requirements. "
        "Actions that take 'arg1'/'arg2' expect object UUIDs unless noted otherwise."
    ),
    skip_permission=True,
)
async def list_available_actions(params: EmptyParams) -> str:
    state = _get_state()
    actions = state.list_actions()
    return json.dumps(actions, indent=2)


@define_tool(
    name="list_teleport_locations",
    description="List all teleport-accessible locations by name.",
    skip_permission=True,
)
async def list_teleport_locations(params: EmptyParams) -> str:
    state = _get_state()
    locs = state.list_teleport_locations()
    return json.dumps(locs, indent=2)


@define_tool(
    name="get_task_scorecard",
    description="Check task completion progress and scores.",
    skip_permission=True,
)
async def get_task_scorecard(params: EmptyParams) -> str:
    state = _get_state()
    sc = state.get_scorecard()
    return json.dumps(sc, indent=2)


@define_tool(
    name="check_dialog_status",
    description="Check whether the agent is currently in a dialog, and if so what the dialog options are.",
    skip_permission=True,
)
async def check_dialog_status(params: EmptyParams) -> str:
    state = _get_state()
    in_dialog = state.is_in_dialog()
    if not in_dialog:
        return json.dumps({"in_dialog": False})
    # Get dialog options from observation
    obs = state.get_observation()
    dialog_box = obs.get("dialog_box", {})
    return json.dumps({"in_dialog": True, "dialog_box": dialog_box}, indent=2)


@define_tool(
    name="check_task_completion",
    description="Check if all tasks in the scenario are complete. Returns true/false.",
    skip_permission=True,
)
async def check_task_completion(params: EmptyParams) -> str:
    state = _get_state()
    complete = state.are_tasks_complete()
    return json.dumps({"all_tasks_complete": complete, "step": state.step_count})


# ── Cognitive tools ──────────────────────────────────────────────────


@define_tool(
    name="think",
    description=(
        "A free reasoning step that does NOT consume a game tick. "
        "Use this to think through complex decisions, interpret measurements, "
        "form or revise hypotheses, plan multi-step action sequences, or "
        "reflect on what you've learned before committing to an action."
    ),
    skip_permission=True,
)
async def think(params: ThinkParams) -> str:
    return json.dumps({"thought_recorded": True, "thought": params.thought})


@define_tool(
    name="save_note",
    description=(
        "Save a note to your persistent scratchpad. Notes survive conversation "
        "compaction — use this to record measurements, NPC instructions, "
        "hypotheses, task checklists, and anything you'll need later. "
        "Re-using an existing key overwrites that note."
    ),
    skip_permission=True,
)
async def save_note(params: SaveNoteParams) -> str:
    state = _get_state()
    result = state.save_note(params.key, params.content)
    return json.dumps(result, indent=2)


@define_tool(
    name="read_notes",
    description=(
        "Read your persistent notes. Provide a key to read one note, "
        "or omit the key to list all notes. Call this after compaction "
        "or at the start of a new reasoning cycle to recall prior context."
    ),
    skip_permission=True,
)
async def read_notes(params: ReadNotesParams) -> str:
    state = _get_state()
    result = state.read_notes(params.key)
    return json.dumps(result, indent=2)


@define_tool(
    name="delete_note",
    description="Delete a note by key when it's no longer needed.",
    skip_permission=True,
)
async def delete_note(params: DeleteNoteParams) -> str:
    state = _get_state()
    result = state.delete_note(params.key)
    return json.dumps(result, indent=2)


@define_tool(
    name="get_step_budget",
    description=(
        "Check how many game steps you've used vs. the maximum allowed. "
        "Use this to gauge urgency and decide whether to keep exploring "
        "or focus on completing known tasks."
    ),
    skip_permission=True,
)
async def get_step_budget(params: EmptyParams) -> str:
    state = _get_state()
    result = state.get_step_budget()
    return json.dumps(result, indent=2)


# Convenience list for session registration
ALL_TOOLS = [
    load_scenario,
    observe_environment,
    get_visual_observation,
    perform_action,
    list_available_actions,
    list_teleport_locations,
    get_task_scorecard,
    check_dialog_status,
    check_task_completion,
    think,
    save_note,
    read_notes,
    delete_note,
    get_step_budget,
]
