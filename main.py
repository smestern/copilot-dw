"""CLI entry point for the Copilot × Discovery World agent."""

from __future__ import annotations

import argparse
import asyncio
import json as _json
import sys

from copilot import CopilotClient, SubprocessConfig
from copilot.session import PermissionHandler

from agent import SYSTEM_PROMPT, INITIAL_PROMPT_TEMPLATE, CONTINUE_PROMPT, ALLOWED_BULTIN_TOOLS
from dw_state import DWState
from event_printer import print_event
from tools import MAIN_TOOLS, set_state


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


    return p.parse_args()


async def run_autonomous(
    session,
    state: DWState,
    scenario: str,
    difficulty: str,
    seed: int,
    max_steps: int,
) -> None:
    """Autonomous loop: send initial prompt, wait for idle, check completion, repeat."""

    # Load the scenario via the DW API directly (so the agent can immediately observe)
    print(f"\n[copilot-dw] Loading scenario: {scenario} ({difficulty}, seed={seed})")
    load_msg = state.load_scenario(scenario, difficulty, seed)
    print(f"[copilot-dw] {load_msg}\n")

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

    # Final scorecard (full oracle version — printed locally, never sent to agent)
    if state.scenario_loaded:
        print("\n[copilot-dw] Final scorecard:")
        print(_json.dumps(state.get_scorecard_full(), indent=2))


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

    # Initialise Discovery World state
    state = DWState(thread_id=1, max_steps=args.max_steps)
    set_state(state)

    print("[copilot-dw] Starting Copilot client...")

    full_tools = [*MAIN_TOOLS, *ALLOWED_BULTIN_TOOLS] #we have to explicitly list the builtin tools we want to allow, otherwise the model will just ignore the blocklist 
    # and use tools like "view" to see the game state directly and cheat instead of learning to use the in-game observation tools effectively. 
    # we let the agent check its task progress without letting it see the full game state directly.

    #copilot api is floating, sometimes this will error out as they change keywords etc. If that happens, check the latest copilot api docs and update the arguments to create_session accordingly.
    # The main thing is to make sure we are passing the full tool list and allowing the built-in "task" tool so the agent can check its progress.
    async with CopilotClient(config=SubprocessConfig(log_level=args.log_level)) as client: 
        async with await client.create_session(
            model=args.model,
            on_permission_request=PermissionHandler.approve_all,
            tools=ALL_TOOLS,
            available_tools=[tool.name for tool in ALL_TOOLS], #see note below about why we are doing this, turns out the model even cheats around a blocklist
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
                )


def cli_main():
    """Entry point for the console_scripts wrapper."""
    asyncio.run(main())


if __name__ == "__main__":
    asyncio.run(main())
