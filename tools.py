"""Custom Copilot SDK tools wrapping the Discovery World API."""

from __future__ import annotations

import ast
import json
import math
import operator
import statistics
from typing import Optional

import numpy as np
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


# ── Analysis tool parameter models ───────────────────────────────────

_MAX_DATA_LEN = 1000  # cap input arrays to prevent huge payloads


class SummaryStatsParams(BaseModel):
    data: list[float] = Field(
        description="Array of numeric values to summarise.",
    )
    label: Optional[str] = Field(
        default=None,
        description="Optional label for the dataset (e.g. 'temperature readings').",
    )


class FitRegressionParams(BaseModel):
    x: list[float] = Field(description="Independent variable values.")
    y: list[float] = Field(description="Dependent variable values (same length as x).")
    degree: int = Field(
        default=1,
        description="Polynomial degree: 1 for linear, 2 for quadratic (max 3).",
    )


class EvaluateFormulaParams(BaseModel):
    expression: str = Field(
        description=(
            "A mathematical expression to evaluate, e.g. "
            "'sqrt(2 * G * M / R)' or '2 * pi * sqrt(L / g)'. "
            "Supports: +, -, *, /, **, %, parentheses, and functions: "
            "sqrt, sin, cos, tan, asin, acos, atan, log, log10, exp, abs, pi, e."
        )
    )
    variables: dict[str, float] = Field(
        description=(
            "Variable name → numeric value mapping. Every variable used "
            "in the expression must be defined here unless it is a built-in "
            "constant (pi, e) or function."
        )
    )


class ComputeDistancesParams(BaseModel):
    points: list[list[float]] = Field(
        description=(
            "List of data points. Each point is a list of coordinates, "
            "e.g. [[1.0, 2.0], [3.0, 4.0], ...]. All points must have "
            "the same number of dimensions."
        )
    )
    labels: Optional[list[str]] = Field(
        default=None,
        description="Optional labels for each point (same length as points).",
    )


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


# ── Analysis tools (no game ticks, no game-state access) ─────────────


@define_tool(
    name="summary_stats",
    description=(
        "Compute descriptive statistics for a list of numbers. "
        "Returns count, mean, median, stdev, min, max, Q1, Q3. "
        "Does NOT consume a game tick."
    ),
    skip_permission=True,
)
async def summary_stats(params: SummaryStatsParams) -> str:
    data = params.data
    if not data:
        return json.dumps({"error": "data must be non-empty"})
    if len(data) > _MAX_DATA_LEN:
        return json.dumps({"error": f"data too large ({len(data)} > {_MAX_DATA_LEN})"})

    sorted_d = sorted(data)
    n = len(sorted_d)
    result: dict = {
        "count": n,
        "mean": statistics.mean(data),
        "median": statistics.median(data),
        "stdev": statistics.stdev(data) if n >= 2 else 0.0,
        "min": sorted_d[0],
        "max": sorted_d[-1],
    }
    if n >= 4:
        mid = n // 2
        lower = sorted_d[:mid]
        upper = sorted_d[mid + (n % 2):]
        result["Q1"] = statistics.median(lower)
        result["Q3"] = statistics.median(upper)
    if params.label:
        result["label"] = params.label
    return json.dumps(result, indent=2)


@define_tool(
    name="fit_regression",
    description=(
        "Fit a polynomial regression (degree 1 = linear, 2 = quadratic, max 3) "
        "to paired x/y data. Returns coefficients (highest degree first), "
        "R-squared, and predicted y values. Does NOT consume a game tick."
    ),
    skip_permission=True,
)
async def fit_regression(params: FitRegressionParams) -> str:
    x, y = params.x, params.y
    if len(x) != len(y):
        return json.dumps({"error": "x and y must have the same length"})
    if len(x) < 2:
        return json.dumps({"error": "need at least 2 data points"})
    if len(x) > _MAX_DATA_LEN:
        return json.dumps({"error": f"data too large ({len(x)} > {_MAX_DATA_LEN})"})

    degree = max(1, min(params.degree, 3))
    xa, ya = np.array(x, dtype=float), np.array(y, dtype=float)

    coeffs = np.polyfit(xa, ya, degree)
    y_pred = np.polyval(coeffs, xa)

    ss_res = float(np.sum((ya - y_pred) ** 2))
    ss_tot = float(np.sum((ya - np.mean(ya)) ** 2))
    r_squared = 1.0 - (ss_res / ss_tot) if ss_tot != 0 else 0.0

    # Build human-readable equation
    terms = []
    for i, c in enumerate(coeffs):
        power = degree - i
        coeff_str = f"{c:.6g}"
        if power == 0:
            terms.append(coeff_str)
        elif power == 1:
            terms.append(f"{coeff_str}*x")
        else:
            terms.append(f"{coeff_str}*x^{power}")
    equation = " + ".join(terms)

    result = {
        "degree": degree,
        "coefficients": [round(float(c), 10) for c in coeffs],
        "equation": f"y = {equation}",
        "r_squared": round(r_squared, 6),
        "predictions": [round(float(v), 6) for v in y_pred],
    }
    return json.dumps(result, indent=2)


# ── Safe expression evaluator (AST-walking, never calls eval) ────────

_SAFE_FUNCTIONS = {
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "asin": math.asin,
    "acos": math.acos,
    "atan": math.atan,
    "log": math.log,
    "log10": math.log10,
    "log2": math.log2,
    "exp": math.exp,
    "abs": abs,
    "pow": pow,
    "round": round,
}

_SAFE_CONSTANTS = {
    "pi": math.pi,
    "e": math.e,
}

_SAFE_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_SAFE_UNARYOPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _eval_node(node: ast.AST, variables: dict[str, float]) -> float:
    """Recursively evaluate an AST node using only whitelisted operations."""
    if isinstance(node, ast.Expression):
        return _eval_node(node.body, variables)

    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)

    if isinstance(node, ast.Name):
        name = node.id
        if name in variables:
            return float(variables[name])
        if name in _SAFE_CONSTANTS:
            return _SAFE_CONSTANTS[name]
        if name in _SAFE_FUNCTIONS:
            raise ValueError(f"'{name}' is a function — call it like {name}(...)")
        raise ValueError(f"Unknown variable: '{name}'")

    if isinstance(node, ast.BinOp):
        op_type = type(node.op)
        if op_type not in _SAFE_BINOPS:
            raise ValueError(f"Unsupported operator: {op_type.__name__}")
        left = _eval_node(node.left, variables)
        right = _eval_node(node.right, variables)
        return _SAFE_BINOPS[op_type](left, right)

    if isinstance(node, ast.UnaryOp):
        op_type = type(node.op)
        if op_type not in _SAFE_UNARYOPS:
            raise ValueError(f"Unsupported unary operator: {op_type.__name__}")
        operand = _eval_node(node.operand, variables)
        return _SAFE_UNARYOPS[op_type](operand)

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
            raise ValueError("Only simple function calls allowed (e.g. sqrt(x))")
        fname = node.func.id
        if fname not in _SAFE_FUNCTIONS:
            raise ValueError(
                f"Unknown function: '{fname}'. Allowed: {', '.join(sorted(_SAFE_FUNCTIONS))}"
            )
        args = [_eval_node(a, variables) for a in node.args]
        if node.keywords:
            raise ValueError("Keyword arguments not allowed in formulas")
        return float(_SAFE_FUNCTIONS[fname](*args))

    raise ValueError(
        f"Unsupported expression element: {type(node).__name__}. "
        "Only arithmetic, variables, and math functions are allowed."
    )


@define_tool(
    name="evaluate_formula",
    description=(
        "Safely evaluate a mathematical expression with variables. "
        "Supports arithmetic (+, -, *, /, **, %), parentheses, and math "
        "functions (sqrt, sin, cos, tan, log, log10, exp, abs, pow, round). "
        "Built-in constants: pi, e. All other variables must be provided. "
        "Does NOT consume a game tick."
    ),
    skip_permission=True,
)
async def evaluate_formula(params: EvaluateFormulaParams) -> str:
    expr = params.expression.strip()
    if len(expr) > 500:
        return json.dumps({"error": "expression too long (max 500 chars)"})

    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as exc:
        return json.dumps({"error": f"syntax error: {exc}"})

    try:
        value = _eval_node(tree, params.variables)
    except (ValueError, TypeError, ZeroDivisionError, OverflowError) as exc:
        return json.dumps({"error": str(exc)})

    result = {
        "expression": expr,
        "variables": params.variables,
        "result": value,
    }
    return json.dumps(result, indent=2)


@define_tool(
    name="compute_distances",
    description=(
        "Compute pairwise Euclidean distances between data points and "
        "identify the outlier (point with highest mean distance to others). "
        "Each point is a list of coordinates (2D, 3D, etc.). "
        "Does NOT consume a game tick."
    ),
    skip_permission=True,
)
async def compute_distances(params: ComputeDistancesParams) -> str:
    points = params.points
    if len(points) < 2:
        return json.dumps({"error": "need at least 2 points"})
    if len(points) > _MAX_DATA_LEN:
        return json.dumps({"error": f"too many points ({len(points)} > {_MAX_DATA_LEN})"})

    dims = len(points[0])
    if not all(len(p) == dims for p in points):
        return json.dumps({"error": "all points must have the same number of dimensions"})

    labels = params.labels or [f"point_{i}" for i in range(len(points))]
    if len(labels) != len(points):
        return json.dumps({"error": "labels length must match points length"})

    pts = np.array(points, dtype=float)
    n = len(pts)

    # Pairwise distance matrix
    dist_matrix = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            d = float(np.linalg.norm(pts[i] - pts[j]))
            dist_matrix[i, j] = d
            dist_matrix[j, i] = d

    # Mean distance from each point to all others
    mean_dists = [float(np.mean(dist_matrix[i])) for i in range(n)]

    # Outlier = point with highest mean distance
    outlier_idx = int(np.argmax(mean_dists))

    # Build labeled distance table
    distance_table = {}
    for i in range(n):
        row = {}
        for j in range(n):
            if i != j:
                row[labels[j]] = round(dist_matrix[i, j], 6)
        distance_table[labels[i]] = row

    result = {
        "distance_table": distance_table,
        "mean_distance_to_others": {
            labels[i]: round(mean_dists[i], 6) for i in range(n)
        },
        "outlier": {
            "label": labels[outlier_idx],
            "index": outlier_idx,
            "mean_distance": round(mean_dists[outlier_idx], 6),
        },
    }
    return json.dumps(result, indent=2)


# Convenience list for session registration
MAIN_TOOLS = [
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
# Analysis tools are separate since they don't need game-state access or permissions
STATS_TOOLS = [
    summary_stats,
    fit_regression,
    evaluate_formula,
    compute_distances,
]

def builtin_tool(tool_dict: dict) -> object:
    """Helper to convert a simple dict description into a tool-like object for the model's available_tools list."""
    class DummyTool:
        def __init__(self):
            self.name = tool_dict["name"]
            self.description = tool_dict.get("description", "")
    return DummyTool()

ALLOWED_BUILTIN_TOOLS = [] #put any built-in tools here that you want the agent to be able to call directly 


ALL_TOOLS = [*MAIN_TOOLS, *STATS_TOOLS] #and more if added in the future