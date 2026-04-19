"""Benchmark logger — records per-step history and cost data in
HypothesizerAgent-compatible format for use with analysisAgent.py.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path


# ── Model cost table ($ per token) ──────────────────────────────────
# Matches HypothesizerAgent's modelCostsPerToken structure.
# Copilot SDK models are best-effort estimates; update as pricing changes.
MODEL_COSTS_PER_TOKEN: dict[str, dict[str, float]] = {
    # OpenAI models (from HypothesizerAgent)
    "gpt-4o": {"send": 5.0 / 1e6, "receive": 15.0 / 1e6},
    "gpt-4o-2024-05-13": {"send": 5.0 / 1e6, "receive": 15.0 / 1e6},
    "gpt-4o-mini": {"send": 0.15 / 1e6, "receive": 0.60 / 1e6},
    "gpt-4-turbo-2024-04-09": {"send": 10.0 / 1e6, "receive": 30.0 / 1e6},
    "gpt-3.5-turbo-0125": {"send": 0.5 / 1e6, "receive": 1.5 / 1e6},
    "gpt-5.4": {"send": 5.0 / 1e6, "receive": 15.0 / 1e6},
    # Anthropic models (best-effort)
    "claude-sonnet-4.6": {"send": 3.0 / 1e6, "receive": 15.0 / 1e6},
    "claude-sonnet-4": {"send": 3.0 / 1e6, "receive": 15.0 / 1e6},
    "claude-opus-4": {"send": 15.0 / 1e6, "receive": 75.0 / 1e6},
}

# Fallback for unknown models
_DEFAULT_COST = {"send": 0.0, "receive": 0.0}


# ── Thread ID generation ────────────────────────────────────────────
# Matches HypothesizerAgent convention:  A*1000 + B*100 + CD
# A = difficulty id, B = seed, CD = scenario index
_DIFFICULTY_ID = {"Easy": 1, "Normal": 2, "Challenge": 3, "Test": 4}

SCENARIO_INDEX: dict[str, int] = {
    "Tutorial": 0,
    "Combinatorial Chemistry": 1,
    "Archaeology Dating": 2,
    "Plant Nutrients": 3,
    "Reactor Lab": 4,
    "Lost in Translation": 5,
    "Space Sick": 6,
    "Proteomics": 7,
    "It's (not) Rocket Science!": 8,
    "Small Skills: Dialog Test": 9,
    "Small Skills: Pick and Place Test": 10,
    "Small Skills: Pick and Give Test": 11,
    "Small Skills: Instrument Measurement Test": 12,
    "Small Skills: Doors Test": 13,
    "Small Skills: Doors with Keys Test": 14,
    "Small Skills: Navigation in a House Test": 15,
    "Small Skills: Search Test": 16,
    "Small Skills: Discovery Feed Test": 17,
    "Small Skills: Moving Agents Test": 18,
}


def generate_thread_id(scenario: str, difficulty: str, seed: int) -> int:
    """Generate a deterministic thread ID matching HypothesizerAgent convention."""
    diff_id = _DIFFICULTY_ID.get(difficulty, 2)
    sc_idx = SCENARIO_INDEX.get(scenario, 99)
    return diff_id * 1000 + seed * 100 + sc_idx


class BenchmarkLogger:
    """Records per-step history and usage data, then writes output files
    compatible with the HypothesizerAgent / analysisAgent.py pipeline.
    """

    def __init__(
        self,
        scenario_name: str,
        difficulty: str,
        seed: int,
        model: str,
        thread_id: int,
        images: bool = True,
        output_dir: str = ".",
    ):
        self.scenario_name = scenario_name
        self.difficulty = difficulty
        self.seed = seed
        self.model = model
        self.thread_id = thread_id
        self.images = images
        self.output_dir = Path(output_dir)
        self.timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")

        # Build the filename suffix (must match analysisAgent.py parsing)
        self._suffix = (
            f"{scenario_name}-{difficulty}-s{seed}"
            f"-images{images}"
            f"-model{model}"
            f"-thread{thread_id}"
            f".{self.timestamp}"
        )

        # Per-step history (the "allhistory" array)
        self.history: list[dict] = []

        # Token / cost accumulators
        self.total_tokens_sent: int = 0
        self.total_tokens_received: int = 0

        costs = MODEL_COSTS_PER_TOKEN.get(model, _DEFAULT_COST)
        self.cost_per_token_sent: float = costs["send"]
        self.cost_per_token_received: float = costs["receive"]
        if model not in MODEL_COSTS_PER_TOKEN:
            print(
                f"[benchmark] WARNING: No cost data for model '{model}'. "
                f"Cost tracking will report $0."
            )

    # ── Per-step logging ─────────────────────────────────────────────

    def log_step(
        self,
        step_idx: int,
        observation: dict | None = None,
        action: dict | None = None,
        action_result: dict | None = None,
        oracle_scorecard: list | None = None,
        agent_knowledge: dict | None = None,
    ) -> None:
        """Append a step record matching the HypothesizerAgent schema."""
        record: dict = {
            "stepIdx": step_idx,
            "nextAction": action,
            "actionSuccess": action_result,
            "observation": observation,
        }
        if oracle_scorecard is not None:
            record["oracle_scorecard"] = oracle_scorecard
        if agent_knowledge is not None:
            record["currentScientificKnowledge"] = agent_knowledge
        self.history.append(record)

    # ── Token / cost accumulation ────────────────────────────────────

    def log_usage(self, tokens_sent: int = 0, tokens_received: int = 0) -> None:
        """Accumulate token counts from a Copilot SDK usage event."""
        self.total_tokens_sent += tokens_sent
        self.total_tokens_received += tokens_received

    # ── File output ──────────────────────────────────────────────────

    def _allhistory_path(self) -> Path:
        return self.output_dir / f"output_allhistory.{self._suffix}.json"

    def _costanalysis_path(self) -> Path:
        return self.output_dir / f"output_costAnalysis.{self._suffix}.json"

    def save(self) -> dict[str, str]:
        """Write output_allhistory and output_costAnalysis JSON files.

        Returns a dict mapping file type → path written.
        """
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # ── allhistory ───────────────────────────────────────────────
        ah_path = self._allhistory_path()
        with open(ah_path, "w", encoding="utf-8") as f:
            json.dump(self.history, f, indent=2)
        print(f"[benchmark] Wrote {len(self.history)} steps → {ah_path}")

        # ── costAnalysis ─────────────────────────────────────────────
        total_cost_sent = self.total_tokens_sent * self.cost_per_token_sent
        total_cost_received = self.total_tokens_received * self.cost_per_token_received
        total_cost = total_cost_sent + total_cost_received
        num_steps = len(self.history) or 1

        cost_data = {
            "model": self.model,
            "total_tokens_sent": self.total_tokens_sent,
            "total_tokens_received": self.total_tokens_received,
            "cost_per_million_tokens_sent": self.cost_per_token_sent * 1e6,
            "cost_per_million_tokens_received": self.cost_per_token_received * 1e6,
            "total_cost_sent": round(total_cost_sent, 6),
            "total_cost_received": round(total_cost_received, 6),
            "total_cost": round(total_cost, 6),
            "total_steps": num_steps,
            "cost_per_step": round(total_cost / num_steps, 6),
            "hard_cost_limit": 0.0,
            "cost_limit_exceeded": False,
        }

        ca_path = self._costanalysis_path()
        with open(ca_path, "w", encoding="utf-8") as f:
            json.dump(cost_data, f, indent=2)
        print(f"[benchmark] Wrote cost analysis → {ca_path}")

        return {"allhistory": str(ah_path), "costanalysis": str(ca_path)}

    # ── Convenience ──────────────────────────────────────────────────

    @property
    def allhistory_filename(self) -> str:
        return f"output_allhistory.{self._suffix}.json"

    @property
    def video_filename(self) -> str:
        return f"output_video.{self._suffix}.mp4"
