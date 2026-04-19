"""Batch runner for benchmarking copilot-dw across all Discovery World scenarios.

Usage examples:
    # Dry run — show what would be executed
    python run_benchmark.py --dry-run

    # Run all scenarios (Normal, seed 0)
    python run_benchmark.py --output-dir ./benchmark-results

    # Run only unit tests
    python run_benchmark.py --filter "Small Skills"

    # Resume an interrupted benchmark (skips existing output files)
    python run_benchmark.py --output-dir ./benchmark-results --resume

    # Single scenario test
    python run_benchmark.py --filter "Dialog Test" --output-dir ./benchmark-test
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

# ── Scenario definitions ─────────────────────────────────────────────

DISCOVERY_TASKS = [
    "Combinatorial Chemistry",
    "Archaeology Dating",
    "Plant Nutrients",
    "Reactor Lab",
    "Lost in Translation",
    "Space Sick",
    "Proteomics",
    "It's (not) Rocket Science!",
]

UNIT_TESTS = [
    "Small Skills: Dialog Test",
    "Small Skills: Pick and Place Test",
    "Small Skills: Pick and Give Test",
    "Small Skills: Instrument Measurement Test",
    "Small Skills: Doors Test",
    "Small Skills: Doors with Keys Test",
    "Small Skills: Navigation in a House Test",
    "Small Skills: Search Test",
    "Small Skills: Discovery Feed Test",
    "Small Skills: Moving Agents Test",
]

TUTORIAL = ["Tutorial"]

ALL_SCENARIOS = TUTORIAL + UNIT_TESTS + DISCOVERY_TASKS

# Step budgets (matching official benchmark conventions)
STEP_BUDGET = {
    "unit_test": 100,
    "tutorial": 100,
    "discovery": 1000,
}


def scenario_category(name: str) -> str:
    if name in UNIT_TESTS:
        return "unit_test"
    if name in DISCOVERY_TASKS:
        return "discovery"
    return "tutorial"


def max_steps_for(name: str) -> int:
    return STEP_BUDGET[scenario_category(name)]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Batch benchmark runner for copilot-dw agent"
    )
    p.add_argument(
        "--output-dir",
        type=str,
        default="./benchmark-results",
        help="Directory for all output files (default: ./benchmark-results)",
    )
    p.add_argument(
        "--model",
        type=str,
        default="claude-sonnet-4.6",
        help="LLM model to use (default: claude-sonnet-4.6)",
    )
    p.add_argument(
        "--difficulty",
        type=str,
        default="Normal",
        help="Difficulty level (default: Normal)",
    )
    p.add_argument(
        "--seeds",
        type=str,
        default="0",
        help="Comma-separated seeds to run, e.g. '0,1,2,3,4' (default: 0)",
    )
    p.add_argument(
        "--filter",
        type=str,
        default=None,
        help="Only run scenarios matching this substring (case-insensitive)",
    )
    p.add_argument(
        "--scenarios",
        type=str,
        default=None,
        help=(
            "Comma-separated list of exact scenario names to run, e.g. "
            "'Tutorial,Space Sick,Small Skills: Dialog Test'"
        ),
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="Skip scenarios that already have output_allhistory files",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Print commands without executing them",
    )
    p.add_argument(
        "--video",
        action="store_true",
        help="Enable video rendering for each run",
    )
    p.add_argument(
        "--noimages",
        action="store_true",
        help="Disable visual observations",
    )
    p.add_argument(
        "--log-level",
        type=str,
        default="error",
        help="Copilot SDK log level (default: error for batch runs)",
    )
    p.add_argument(
        "--toolset",
        type=str,
        default="main",
        choices=["main", "all"],
        help="Which toolset to use (default: main)",
    )
    return p.parse_args()


def has_existing_output(output_dir: str, scenario: str, difficulty: str, seed: int, model: str) -> bool:
    """Check if output_allhistory file already exists for this run configuration."""
    prefix = f"output_allhistory.{scenario}-{difficulty}-s{seed}-"
    out_path = Path(output_dir)
    if not out_path.exists():
        return False
    for f in out_path.iterdir():
        if f.name.startswith(prefix) and f.name.endswith(".json") and f"-model{model}-" in f.name:
            return True
    return False


def build_command(
    scenario: str,
    difficulty: str,
    seed: int,
    model: str,
    output_dir: str,
    max_steps: int,
    video: bool,
    noimages: bool,
    log_level: str,
    toolset: str,
) -> list[str]:
    """Build the main.py command for a single run."""
    cmd = [
        sys.executable,
        "main.py",
        "--scenario", scenario,
        "--difficulty", difficulty,
        "--seed", str(seed),
        "--max-steps", str(max_steps),
        "--model", model,
        "--output-dir", output_dir,
        "--log-level", log_level,
        "--toolset", toolset,
    ]
    if video:
        cmd.append("--video")
    if noimages:
        cmd.append("--noimages")
    return cmd


def main() -> None:
    args = parse_args()
    seeds = [int(s.strip()) for s in args.seeds.split(",")]
    output_dir = args.output_dir

    # Filter scenarios
    scenarios = ALL_SCENARIOS
    if args.scenarios:
        # Explicit comma-separated list of scenario names
        requested = [s.strip() for s in args.scenarios.split(",")]
        valid = {s for s in ALL_SCENARIOS}
        bad = [s for s in requested if s not in valid]
        if bad:
            print(f"Unknown scenarios: {bad}")
            print(f"Valid names: {sorted(valid)}")
            sys.exit(1)
        scenarios = requested
    elif args.filter:
        pattern = args.filter.lower()
        scenarios = [
            s for s in scenarios if pattern in s.lower()
        ]

    if not scenarios:
        print("No scenarios selected.")
        sys.exit(1)

    # Build the run matrix
    runs: list[dict] = []
    for scenario in scenarios:
        for seed in seeds:
            runs.append({
                "scenario": scenario,
                "difficulty": args.difficulty,
                "seed": seed,
                "max_steps": max_steps_for(scenario),
                "category": scenario_category(scenario),
            })

    print(f"[benchmark] {len(runs)} total runs planned")
    print(f"[benchmark] Model: {args.model}")
    print(f"[benchmark] Output: {output_dir}")
    print(f"[benchmark] Scenarios: {len(scenarios)}, Seeds: {seeds}")
    print()

    # Execute runs
    results: list[dict] = []
    skipped = 0

    for i, run in enumerate(runs, 1):
        scenario = run["scenario"]
        seed = run["seed"]
        category = run["category"]

        tag = f"[{i}/{len(runs)}] {scenario} (seed={seed}, {category}, max={run['max_steps']})"

        # Resume check
        if args.resume and has_existing_output(
            output_dir, scenario, args.difficulty, seed, args.model
        ):
            print(f"  SKIP {tag} — output already exists")
            skipped += 1
            continue

        cmd = build_command(
            scenario=scenario,
            difficulty=args.difficulty,
            seed=seed,
            model=args.model,
            output_dir=output_dir,
            max_steps=run["max_steps"],
            video=args.video,
            noimages=args.noimages,
            log_level=args.log_level,
            toolset=args.toolset,
        )

        cmd_str = " ".join(f'"{c}"' if " " in c else c for c in cmd)

        if args.dry_run:
            print(f"  DRY  {tag}")
            print(f"       {cmd_str}")
            print()
            continue

        print(f"  RUN  {tag}")
        print(f"       {cmd_str}")

        start_time = time.time()
        try:
            proc = subprocess.run(
                cmd,
                timeout=7200,  # 2 hour timeout per run
            )
            elapsed = time.time() - start_time
            exit_code = proc.returncode
            status = "success" if exit_code == 0 else f"failed (exit={exit_code})"
        except subprocess.TimeoutExpired:
            elapsed = time.time() - start_time
            exit_code = -1
            status = "timeout"
        except Exception as e:
            elapsed = time.time() - start_time
            exit_code = -2
            status = f"error: {e}"

        result = {
            "scenario": scenario,
            "seed": seed,
            "difficulty": args.difficulty,
            "category": category,
            "status": status,
            "exit_code": exit_code,
            "elapsed_seconds": round(elapsed, 1),
        }
        results.append(result)
        print(f"  DONE {tag} — {status} ({elapsed:.1f}s)")
        print()

    # Summary
    if args.dry_run:
        print(f"[benchmark] Dry run complete. {len(runs)} runs would be executed.")
        return

    succeeded = sum(1 for r in results if r["exit_code"] == 0)
    failed = sum(1 for r in results if r["exit_code"] != 0)
    total_time = sum(r["elapsed_seconds"] for r in results)

    print("=" * 60)
    print(f"[benchmark] Complete: {succeeded} succeeded, {failed} failed, {skipped} skipped")
    print(f"[benchmark] Total time: {total_time:.1f}s")
    print(f"[benchmark] Output dir: {output_dir}")

    # Write run summary
    summary_path = Path(output_dir) / f"benchmark_run_summary.{datetime.now().strftime('%Y%m%d-%H%M%S')}.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "timestamp": datetime.now().isoformat(),
        "model": args.model,
        "difficulty": args.difficulty,
        "seeds": seeds,
        "total_runs": len(runs),
        "succeeded": succeeded,
        "failed": failed,
        "skipped": skipped,
        "total_time_seconds": round(total_time, 1),
        "results": results,
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[benchmark] Run summary → {summary_path}")

    if failed > 0:
        print("\n[benchmark] Failed runs:")
        for r in results:
            if r["exit_code"] != 0:
                print(f"  - {r['scenario']} (seed={r['seed']}): {r['status']}")


if __name__ == "__main__":
    main()
