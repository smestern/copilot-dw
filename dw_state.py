"""DW State Manager — wraps DiscoveryWorldAPI for the Copilot agent."""

from __future__ import annotations

import json
import sys
import os

# Add the discoveryworld package to the path so we can import it
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "discoveryworld"))

from discoveryworld.DiscoveryWorldAPI import DiscoveryWorldAPI
from discoveryworld.ScenarioMaker import SCENARIO_NAMES, SCENARIO_INFOS, SCENARIO_DIFFICULTY_OPTIONS


class DWState:
    """Thin wrapper around DiscoveryWorldAPI that tracks game state."""

    def __init__(self, thread_id: int = 1):
        self.api = DiscoveryWorldAPI(threadID=thread_id)
        self.step_count: int = 0
        self.last_action_result: dict | None = None
        self.scenario_loaded: bool = False

    # ------------------------------------------------------------------
    # Scenario lifecycle
    # ------------------------------------------------------------------

    def load_scenario(
        self, scenario_name: str, difficulty: str = "Normal", seed: int = 0
    ) -> str:
        """Load a scenario and return its task description."""
        success = self.api.loadScenario(
            scenarioName=scenario_name,
            difficultyStr=difficulty,
            randomSeed=seed,
            numUserAgents=1,
        )
        if not success:
            raise RuntimeError(
                f"Could not load scenario '{scenario_name}' "
                f"with difficulty '{difficulty}'."
            )
        self.scenario_loaded = True
        self.step_count = 0

        # Pull the initial observation to get the task description
        obs = self.api.getAgentObservation(agentIdx=0)
        task_progress = obs.get("ui", {}).get("taskProgress", [])
        task_desc = ""
        if task_progress:
            task_desc = json.dumps(task_progress, indent=2)

        return (
            f"Scenario '{scenario_name}' loaded (difficulty={difficulty}, seed={seed}).\n"
            f"Task progress:\n{task_desc}"
        )

    # ------------------------------------------------------------------
    # Observation helpers
    # ------------------------------------------------------------------

    def get_observation(self) -> dict:
        """Return a trimmed observation dict (~2K tokens)."""
        raw = self.api.getAgentObservation(agentIdx=0)
        ui = raw.get("ui", {})

        trimmed: dict = {}

        # Core fields to keep verbatim
        for key in (
            "accessibleEnvironmentObjects",
            "agentLocation",
            "dialog_box",
            "inventoryObjects",
            "lastActionMessage",
            "taskProgress",
        ):
            if key in ui:
                trimmed[key] = ui[key]

        # Summarise nearbyObjects: unique names + closest distance per direction
        nearby = ui.get("nearbyObjects", {})
        if nearby:
            summary: dict = {}
            for direction, obj_list in nearby.items():
                if direction == "objects":
                    obj_list_items = obj_list if isinstance(obj_list, list) else []
                    seen: dict = {}
                    for obj in obj_list_items:
                        name = obj.get("name", "unknown")
                        dist = obj.get("distance", 999)
                        if name not in seen or dist < seen[name]:
                            seen[name] = dist
                    if seen:
                        summary[direction] = {n: d for n, d in sorted(seen.items(), key=lambda x: x[1])}
                else:
                    # direction-specific lists
                    if isinstance(obj_list, list):
                        seen = {}
                        for obj in obj_list:
                            name = obj.get("name", "unknown")
                            dist = obj.get("distance", 999)
                            if name not in seen or dist < seen[name]:
                                seen[name] = dist
                        if seen:
                            summary[direction] = {n: d for n, d in sorted(seen.items(), key=lambda x: x[1])}
            if summary:
                trimmed["nearbyObjects_summary"] = summary

        trimmed["world_steps"] = ui.get("world_steps", self.step_count)
        return trimmed

    def get_vision(self) -> str | None:
        """Return the base64-encoded image (no grid) from the latest observation."""
        raw = self.api.getAgentObservation(agentIdx=0)
        vision = raw.get("vision", {})
        return vision.get("base64_no_grid")

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------

    def perform_action(self, action_json: dict) -> dict:
        """Execute an action, tick the world, and return the result."""
        result = self.api.performAgentAction(agentIdx=0, actionJSON=action_json)
        self.api.tick()
        self.step_count += 1
        self.last_action_result = result

        # Also grab the post-action message
        obs = self.api.getAgentObservation(agentIdx=0)
        last_msg = obs.get("ui", {}).get("lastActionMessage", "")
        result["lastActionMessage"] = last_msg
        result["step"] = self.step_count
        return result

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def list_actions(self) -> dict:
        """Return all known actions (unlimited)."""
        return self.api.listKnownActions(limited=False)

    def list_teleport_locations(self) -> dict:
        """Return teleport location name → [x, y] mapping."""
        return self.api.listTeleportLocationsDict()

    def is_in_dialog(self) -> bool:
        return self.api.isAgentInDialog(agentIdx=0)

    def are_tasks_complete(self) -> bool:
        return self.api.areTasksComplete()

    def get_scorecard(self) -> list:
        """Return scorecard with oracle-only fields stripped.

        The raw scorecard from the API contains criticalHypotheses and
        criticalQuestions which reveal the answers the agent is supposed
        to discover through gameplay.  We strip those so the agent
        cannot cheat.
        """
        raw = self.api.getTaskScorecard()
        if not raw:
            return raw
        sanitised = []
        for task in raw:
            task = dict(task)  # shallow copy
            task.pop("criticalHypotheses", None)
            task.pop("criticalQuestions", None)
            sanitised.append(task)
        return sanitised

    def get_scorecard_full(self) -> list:
        """Return the unfiltered oracle scorecard (for final reporting only)."""
        return self.api.getTaskScorecard()

    def get_step_counter(self) -> int:
        return self.api.getStepCounter()

    # ------------------------------------------------------------------
    # Static helpers
    # ------------------------------------------------------------------

    @staticmethod
    def available_scenarios() -> dict:
        """Return scenario name → difficulty/variation info."""
        return SCENARIO_INFOS

    @staticmethod
    def available_scenario_names() -> list[str]:
        return list(SCENARIO_NAMES)
