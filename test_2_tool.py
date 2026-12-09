"""Test 2: does Gemma call tools correctly through LiteLLM?"""
import asyncio

from google.adk.agents import LlmAgent

from common import make_model, run_once


def draw_rectangle(x0: int, y0: int, x1: int, y1: int, color: str) -> dict:
    """Draw a filled rectangle on the 200x200 canvas.

    Args:
        x0: left edge (0-199)
        y0: top edge (0-199)
        x1: right edge (0-199)
        y1: bottom edge (0-199)
        color: a colour name like "red" or a hex code like "#ff0000"
    """
    print(f"   >> tool ran: rectangle ({x0},{y0})-({x1},{y1}) in {color}")
    return {"status": "ok"}


agent = LlmAgent(
    name="tool_agent",
    model=make_model(),
    instruction="You draw on a 200x200 canvas using your tools. Always use the tools.",
    tools=[draw_rectangle],
)

if __name__ == "__main__":
    asyncio.run(run_once(agent, "Draw a red square in the middle of the canvas."))
