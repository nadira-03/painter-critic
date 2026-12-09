"""Shared helpers for the Tuesday smoke tests."""
import os

from dotenv import load_dotenv
from google.adk.models.lite_llm import LiteLlm
from google.adk.runners import InMemoryRunner
from google.genai import types

load_dotenv()


def make_model() -> LiteLlm:
    return LiteLlm(
        model="openai/jwwqblcgkizlhxjjbkcp",
        api_base="https://api.lehmus-ai.oulu.fi/v1",
        api_key=os.environ["LEHMUS_API_KEY"],
    )


async def run_once(agent, prompt: str) -> None:
    """Send one message to an agent and print every event it produces."""
    runner = InMemoryRunner(agent=agent, app_name="smoke_test")
    session = await runner.session_service.create_session(
        app_name="smoke_test", user_id="me"
    )
    msg = types.Content(role="user", parts=[types.Part(text=prompt)])
    async for event in runner.run_async(
        user_id="me", session_id=session.id, new_message=msg
    ):
        for part in (event.content.parts if event.content else []) or []:
            if part.text:
                print(f"[{event.author}] {part.text}")
            if part.function_call:
                print(f"[{event.author}] CALL {part.function_call.name}({part.function_call.args})")
            if part.function_response:
                print(f"[{event.author}] RESULT {part.function_response.response}")
