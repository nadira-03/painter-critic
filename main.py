"""Run the Painter-Critic system once and log the whole conversation.

The runner is called exactly ONCE. All rounds are driven by ADK's LoopAgent
(see agents.py); this script only streams and logs the events it produces.
"""
import asyncio
import glob
import os
import warnings

warnings.filterwarnings("ignore", category=DeprecationWarning)

from google.adk.agents.run_config import RunConfig
from google.adk.runners import InMemoryRunner
from google.genai import types

from agents import MAX_ROUNDS, SUBJECT, root_agent
from canvas import CANVAS, OUTPUT_DIR

APP_NAME = "painter_critic"
USER_ID = "student"
LOG_PATH = os.path.join(OUTPUT_DIR, "conversation_log.txt")

async def main() -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    for old in glob.glob(os.path.join(OUTPUT_DIR, "round_*.png")):
        os.remove(old)

    runner = InMemoryRunner(agent=root_agent, app_name=APP_NAME)
    session = await runner.session_service.create_session(app_name=APP_NAME, user_id=USER_ID)
    start = types.Content(
        role="user",
        parts=[types.Part(text=f"Start the drawing session. Subject: {SUBJECT}")],
    )

    with open(LOG_PATH, "w", encoding="utf-8") as log:
        def out(line: str = "") -> None:
            print(line)
            log.write(line + "\n")
            log.flush()

        out(f"SUBJECT: {SUBJECT}")
        out(f"MAX ROUNDS: {MAX_ROUNDS}")

        rnd, last_author = 0, None
        async for event in runner.run_async(
            user_id=USER_ID,
            session_id=session.id,
            new_message=start,
            run_config=RunConfig(max_llm_calls=3000),
        ):
            if event.author == "painter" and last_author != "painter":
                rnd += 1
                out("\n" + "=" * 70)
                out(f"ROUND {rnd}")
                out("=" * 70)
            if event.author != last_author and event.author in ("painter", "critic"):
                out(f"\n--- {event.author.upper()} ---")
            last_author = event.author

            parts = (event.content.parts if event.content else None) or []
            for part in parts:
                if part.text and part.text.strip():
                    out(part.text.strip())
                if part.function_call:
                    out(f"  > {part.function_call.name}({dict(part.function_call.args or {})})")
                if part.function_response:
                    out(f"    < {part.function_response.response}")
                    if part.function_response.name == "reject_round":
                        out(f"\n*** CRITIC REJECTED ROUND {rnd}: canvas restored to round {rnd - 1} ***")
            if event.actions and event.actions.escalate:
                out("\n*** CRITIC STOPPED THE DRAWING SESSION (exit_loop) ***")

        CANVAS.save(os.path.join(OUTPUT_DIR, "final.png"))
        out(f"\nFinished after {rnd} round(s). Images and this log are in '{OUTPUT_DIR}/'.")

if __name__ == "__main__":
    asyncio.run(main())