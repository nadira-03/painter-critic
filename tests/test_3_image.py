"""Test 3 (the important one): can Gemma SEE an image injected by a callback?

This is the same mechanism the Painter and Critic will use later:
a before_model_callback renders the canvas to PNG and appends it to the
request as an inline_data image Part.
"""
import asyncio
import io

from google.adk.agents import LlmAgent
from google.genai import types
from PIL import Image, ImageDraw

from common import make_model, run_once


def make_test_image() -> bytes:
    img = Image.new("RGB", (200, 200), "white")
    d = ImageDraw.Draw(img)
    d.ellipse((40, 40, 120, 120), fill="red")       # red circle, upper left
    d.rectangle((130, 130, 190, 190), fill="blue")  # blue square, lower right
    img.save("test_image.png")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def inject_image(callback_context, llm_request):
    png = make_test_image()
    llm_request.contents.append(
        types.Content(
            role="user",
            parts=[
                types.Part(text="Here is the current canvas image:"),
                types.Part(inline_data=types.Blob(mime_type="image/png", data=png)),
            ],
        )
    )
    return None  # None = continue with the (modified) request


agent = LlmAgent(
    name="vision_agent",
    model=make_model(),
    instruction="You look at images and describe exactly what shapes, colours and positions you see.",
    before_model_callback=inject_image,
)

if __name__ == "__main__":
    asyncio.run(run_once(agent, "Describe the image. Which shapes, which colours, where?"))
