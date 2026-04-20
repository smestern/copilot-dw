"""CLI entry point for the Copilot × Discovery World agent."""

from __future__ import annotations

import argparse
import asyncio
import json as _json
import subprocess
import sys
from pathlib import Path

from copilot import CopilotClient, SubprocessConfig
from copilot.session import PermissionHandler

from agent import SYSTEM_PROMPT, INITIAL_PROMPT_TEMPLATE, CONTINUE_PROMPT
from benchmark_logger import BenchmarkLogger, generate_thread_id
from dw_state import DWState
from event_printer import print_event, set_benchmark_logger
from tools import MAIN_TOOLS, ALL_TOOLS, ALLOWED_BUILTIN_TOOLS, set_state


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Copilot SDK agent for Discovery World")
    p.add_argument(
        "--scenario",
        type=str,
        default="Tutorial",
        help="Scenario name (default: Tutorial)",
    )
    p.add_argument(
        "--difficulty",
        type=str,
        default="Normal",
        help="Difficulty: Easy, Normal, Challenge (default: Normal)",
    )
    p.add_argument("--seed", type=int, default=0, help="Random seed (default: 0)")
    p.add_argument(
        "--max-steps",
        type=int,
        default=100,
        help="Maximum game steps before stopping (default: 100)",
    )
    p.add_argument(
        "--model",
        type=str,
        default="claude-sonnet-4.6",
        help="LLM model to use (default: claude-sonnet-4.6)",
    )
    p.add_argument(
        "--interactive",
        action="store_true",
        help="Interactive mode: you send messages, agent uses tools",
    )
    p.add_argument(
        "--log-level",
        type=str,
        default="debug",
        help="Log level for CopilotClient (default: debug)",
    )
    p.add_argument(
        "--toolset",
        type=str,
        default="main",
        choices=["main", "all"],
        help="Which toolset to use: main (game interaction tools only) or all (includes analysis tools) (default: main)",
    )
    p.add_argument(
        "--output-dir",
        type=str,
        default=".",
        help="Directory for benchmark output files (default: current dir)",
    )
    p.add_argument(
        "--thread-id",
        type=int,
        default=None,
        help="Explicit thread ID (default: auto-generated from scenario/difficulty/seed)",
    )
    p.add_argument(
        "--noimages",
        action="store_true",
        help="Disable visual observations (sets images=False in output filenames)",
    )
    p.add_argument(
        "--video",
        action="store_true",
        help="Render MP4 video from captured frames after the run",
    )
    p.add_argument(
        "--video-fps",
        type=float,
        default=2.0,
        help="Frames per second for video output (default: 2.0)",
    )


    return p.parse_args()


async def run_autonomous(
    session,
    state: DWState,
    scenario: str,
    difficulty: str,
    seed: int,
    max_steps: int,
    logger: BenchmarkLogger | None = None,
) -> None:
    """Autonomous loop: send initial prompt, wait for idle, check completion, repeat."""

    # Load the scenario via the DW API directly (so the agent can immediately observe)
    print(f"\n[copilot-dw] Loading scenario: {scenario} ({difficulty}, seed={seed})")
    load_msg = state.load_scenario(scenario, difficulty, seed)
    print(f"[copilot-dw] {load_msg}\n")

    # Log initial state (step 0)
    if logger is not None:
        scorecard = state.get_scorecard_full()
        obs = state.get_observation()
        logger.log_step(
            step_idx=0,
            observation=obs,
            oracle_scorecard=scorecard,
        )

    # Send the initial prompt
    initial_prompt = INITIAL_PROMPT_TEMPLATE.format(
        scenario_name=scenario, difficulty=difficulty, seed=seed
    )

    idle_event = asyncio.Event()

    def on_event(event):
        print_event(event)
        if event.type.value == "session.idle":
            idle_event.set()

    session.on(on_event)

    print("[copilot-dw] Sending initial prompt to agent...\n")
    await session.send(initial_prompt)
    await idle_event.wait()

    # Autonomous continue loop
    turns = 0
    while turns < max_steps:
        # Check if tasks are done
        if state.scenario_loaded and state.are_tasks_complete():
            print("\n[copilot-dw] All tasks complete!")
            scorecard = state.get_scorecard_full()
            print(f"[copilot-dw] Final scorecard: {scorecard}")
            break

        # Check step budget
        if state.step_count >= max_steps:
            print(f"\n[copilot-dw] Reached max steps ({max_steps}). Stopping.")
            break

        # Send continue prompt
        idle_event.clear()
        await session.send(CONTINUE_PROMPT)
        await idle_event.wait()
        turns += 1

        # Log this turn
        if logger is not None:
            scorecard = state.get_scorecard_full()
            obs = state.get_observation()
            logger.log_step(
                step_idx=state.step_count,
                observation=obs,
                action=state.last_action_result,
                oracle_scorecard=scorecard,
            )

    # Final scorecard (full oracle version — printed locally, never sent to agent)
    if state.scenario_loaded:
        print("\n[copilot-dw] Final scorecard:")
        print(_json.dumps(state.get_scorecard_full(), indent=2))

    # Save benchmark logs
    if logger is not None:
        logger.save()


async def run_interactive(session) -> None:
    """Interactive loop: user types messages, agent responds with tools."""

    idle_event = asyncio.Event()

    def on_event(event):
        print_event(event)
        if event.type.value == "session.idle":
            idle_event.set()

    session.on(on_event)

    print("[copilot-dw] Interactive mode. Type your messages (Ctrl+C to quit).\n")
    print("Hint: start with 'Load the Tutorial scenario and begin exploring.'\n")

    while True:
        try:
            user_input = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n[copilot-dw] Goodbye.")
            break

        if not user_input:
            continue

        idle_event.clear()
        await session.send(user_input)
        await idle_event.wait()


async def main() -> None:
    args = parse_args()

    # Resolve thread ID
    thread_id = args.thread_id
    if thread_id is None:
        thread_id = generate_thread_id(args.scenario, args.difficulty, args.seed)

    # Initialise Discovery World state
    state = DWState(thread_id=thread_id, max_steps=args.max_steps)
    set_state(state)

    # Set up benchmark logger
    images_flag = not args.noimages
    logger = BenchmarkLogger(
        scenario_name=args.scenario,
        difficulty=args.difficulty,
        seed=args.seed,
        model=args.model,
        thread_id=thread_id,
        images=images_flag,
        output_dir=args.output_dir,
    )
    set_benchmark_logger(logger)

    print("[copilot-dw] Starting Copilot client...")

    STR_TOOLS = [*MAIN_TOOLS, *ALLOWED_BUILTIN_TOOLS] #we have to explicitly list the builtin tools we want to allow, otherwise the model will just ignore the blocklist 
    # and use tools like "view" to see the game state directly and cheat instead of learning to use the in-game observation tools effectively. 
    # we let the agent check its task progress without letting it see the full game state directly.

    #copilot api is floating, sometimes this will error out as they change keywords etc. If that happens, check the latest copilot api docs and update the arguments to create_session accordingly.
    # The main thing is to make sure we are passing the full tool list and allowing the built-in "task" tool so the agent can check its progress.
    async with CopilotClient(config=SubprocessConfig(log_level=args.log_level)) as client: 
        async with await client.create_session(
            model=args.model,
            on_permission_request=PermissionHandler.approve_all,
            tools=MAIN_TOOLS, #here we don't need to reexpose the the builtin tools like "task" because those are always available, we just need to make sure not to block them. The agent can use the "task" tool to check its progress on the tasks, which is important for learning when to explore vs when to execute.
            available_tools=[tool.name for tool in MAIN_TOOLS], #see note below about why we are doing this, turns out the model even cheats around a blocklist
            streaming=True,
            system_message={"content": SYSTEM_PROMPT},
            infinite_sessions={
                "enabled": True,
                "background_compaction_threshold": 0.80,
                "buffer_exhaustion_threshold": 0.95,
            },
            # excluded_tools=[ #tried this first but the model just ignored it and used the excluded tools anyway, so switched to only allowing specific built-in tools instead of blocklisting.
            #     "bash", "write_bash", "read_bash", "stop_bash", "list_bash", "powershell"
            #     "view",  "report_intent", "skill", 
            #     "read_agent", "list_agents"], #disable code execution tools etc. Otherwise the agent tried to read the DW source code and cheat lol. Could also disable /
            #     #other tools "sql" etc. but those aren't as obviously game-breaking as "view" which lets the agent see any file in the DW codebase including the scenario definitions and task logic.
            #     #also view etc confuses the agent and makes it think it can see the game state directly, which breaks the immersion and makes it less likely to learn to use the in-game tools like "observe" effectively.
        ) as session:
            print(f"[copilot-dw] Session created (model={args.model})\n")

            if args.interactive:
                await run_interactive(session)
            else:
                await run_autonomous(
                    session,
                    state,
                    scenario=args.scenario,
                    difficulty=args.difficulty,
                    seed=args.seed,
                    max_steps=args.max_steps,
                    logger=logger,
                )

    # Post-run: render video from captured frames
    if args.video and not args.interactive:
        _render_video(thread_id, logger, fps=args.video_fps)


def _render_video(
    thread_id: int, logger: BenchmarkLogger, fps: float = 2.0
) -> None:
    """Compile captured frames into an MP4 video using render_vido.py."""
    frames_dir = Path(f"video/frames-thread{thread_id}")
    if not frames_dir.exists():
        print(f"[copilot-dw] No frames directory found at {frames_dir}; skipping video.")
        return

    output_path = Path(logger.output_dir) / logger.video_filename
    print(f"[copilot-dw] Rendering video: {frames_dir} → {output_path} ({fps} fps)")

    try:
        result = subprocess.run(
            [
                sys.executable,
                "render_vido.py",
                "--input-dir",
                str(frames_dir),
                "--output",
                str(output_path),
                "--fps",
                str(fps),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        print(f"[copilot-dw] Video created: {output_path}")
        if result.stdout.strip():
            print(result.stdout.strip())
    except subprocess.CalledProcessError as e:
        print(f"[copilot-dw] Video rendering failed (exit code {e.returncode})")
        if e.stderr:
            print(e.stderr[:500])
    except FileNotFoundError:
        print("[copilot-dw] ffmpeg not found — skipping video rendering.")


def cli_main():
    """Entry point for the console_scripts wrapper."""
    asyncio.run(main())


if __name__ == "__main__":
    asyncio.run(main())
