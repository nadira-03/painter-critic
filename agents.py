"""Painter and Critic agents, their callbacks, and the LoopAgent that runs the rounds."""
import os

from dotenv import load_dotenv
from google.adk.agents import LlmAgent, LoopAgent
from google.adk.models.lite_llm import LiteLlm
from google.adk.tools import exit_loop
from google.genai import types

from canvas import CANVAS, MAX_TOOL_CALLS_PER_ROUND, OUTPUT_DIR, PAINTER_TOOLS, reject_round

load_dotenv()

SUBJECT = (
    "A snowman in a winter landscape. The snowman has three white snowballs "
    "stacked on top of each other (largest at the bottom), two black dot eyes, "
    "an orange carrot nose and a black top hat. White snow covers the ground, "
    "the sky is light blue, and two dark green pine trees stand on the left "
    "and right sides of the picture."
)
MAX_ROUNDS = 30

def make_model() -> LiteLlm:
    return LiteLlm(
        model="openai/jwwqblcgkizlhxjjbkcp",
        api_base="https://api.lehmus-ai.oulu.fi/v1",
        api_key=os.environ["LEHMUS_API_KEY"],
    )

def _image_part(png: bytes) -> types.Part:
    return types.Part(inline_data=types.Blob(mime_type="image/png", data=png))

def show_canvas_to_painter(callback_context, llm_request):
    """Before EVERY Painter model call: attach the current canvas (with grid).

    Because this runs before each call, the Painter also sees the result of
    its own previous tool calls within the same round.
    """
    llm_request.contents.append(types.Content(role="user", parts=[
        types.Part(text="This is the canvas RIGHT NOW, enlarged 2x. The faint grid "
                        "lines are every 25 px and the labels give canvas coordinates "
                        "(0-199). The grid is only a guide and is not part of the painting."),
        _image_part(CANVAS.view_png(with_grid=True)),
    ]))
    return None

def show_canvas_to_critic(callback_context, llm_request):
    """Before the Critic's model call: attach the previous and the new image.

    Seeing both lets the Critic notice when a round made the drawing worse.
    Both images carry the same coordinate grid as the Painter's view, so the
    coordinates in the Critic's feedback are measured, not guessed.
    """
    rnd = callback_context.state.get("round", 1)
    parts = []
    if rnd > 1:
        parts += [
            types.Part(text=f"IMAGE A - the drawing BEFORE round {rnd} (result of round {rnd - 1}):"),
            _image_part(CANVAS.view_png(with_grid=True, previous=True)),
        ]
    parts += [
        types.Part(text=f"IMAGE B - the drawing AFTER round {rnd} (the one you are reviewing):"),
        _image_part(CANVAS.view_png(with_grid=True)),
    ]
    llm_request.contents.append(types.Content(role="user", parts=parts))
    return None

def start_round(callback_context):
    """Before the Painter runs: next round number, reset tool budget, snapshot canvas."""
    rnd = callback_context.state.get("round", 0) + 1
    callback_context.state["round"] = rnd
    callback_context.state["tool_calls_this_round"] = 0
    CANVAS.remember()
    return None

def save_round_image(callback_context):
    """After the Painter finishes: save this round's image as round_NNN.png.

    If the Critic later rejects the round, reject_round() keeps this attempt as
    round_NNN_rejected.png and overwrites round_NNN.png with the restored canvas.
    """
    rnd = callback_context.state.get("round", 1)
    path = os.path.join(OUTPUT_DIR, f"round_{rnd:03d}.png")
    CANVAS.save(path)
    print(f"   [saved {path}]")
    return None

def store_critique(callback_context, llm_response):
    """After each Critic model call: keep its written review in state['critique'].

    Used instead of output_key, because output_key would store whatever the
    LAST message says, which can be empty when the Critic ends with a tool call.
    """
    content = llm_response.content
    text = "".join(
        p.text for p in ((content.parts if content else None) or [])
        if p.text and not getattr(p, "thought", False)
    ).strip()
    if "CHANGES FOR NEXT ROUND" in text.upper() or len(text) > 80:
        callback_context.state["critique"] = text
    return None

def clear_rejection_flag(callback_context):
    """Before the Critic runs: forget the previous round's rejection."""
    callback_context.state["last_round_rejected"] = ""
    return None

PAINTER_INSTRUCTION = f"""You are the PAINTER. You create a picture on a 200x200 pixel digital canvas by calling drawing tools.

SUBJECT TO DRAW:
{SUBJECT}

COORDINATES: x runs from 0 (left) to 199 (right); y runs from 0 (top) to 199 (bottom).
You are always shown the current canvas as an image with a faint coordinate grid. Look at it before every decision, so you know where things already are.

TOOLS: fill_background, draw_rectangle, draw_circle, draw_ellipse, draw_triangle, draw_line.
Colours: CSS names such as "lightblue", "white", "darkgreen" or hex codes such as "#8B4513".

RULES:
- Shapes are painted on top of each other: large background areas first, small details last.
- PROTECT WHAT WORKS. Every shape covers what is underneath. Never paint a big shape over an area that already contains finished details, unless you redraw those details on top afterwards in the same round.
- Make small, local changes. Only touch the parts the critic asked you to change.
- The critic's coordinates are estimates. Before each change, find the target object on the grid yourself (for example where the head really is) and correct the coordinates if they would put the shape in the wrong place.
- Make details big enough to see: small details such as eyes or buttons need a radius of at least 4 px.
- If the critic says your last round had NO VISIBLE CHANGE (SAME), do not repeat the same tool calls. Re-check positions on the grid and change the position, size or colour.
- Use between 3 and {MAX_TOOL_CALLS_PER_ROUND} tool calls in this round.
- When you are done for this round, stop calling tools and reply with 2-4 sentences: what you changed and which critic points you addressed.

THIS IS ROUND {{round?}}.

FEEDBACK FROM THE CRITIC ON THE PREVIOUS ROUND:
{{critique?}}

If your previous attempt was rejected, the reason is given here (otherwise this is empty): {{last_round_rejected?}}
A rejected attempt has already been undone: the canvas you see is the better earlier version. Try the changes again more carefully.

If the feedback above is empty, this is the first round: draw the whole scene.
Otherwise carry out the critic's CHANGES FOR NEXT ROUND one by one, and do not damage anything listed under KEEP.
"""

CRITIC_INSTRUCTION = f"""You are the CRITIC: a strict but helpful art teacher reviewing a digital drawing. You never draw yourself; you only evaluate the images you are shown.

The drawing is supposed to show:
{SUBJECT}

The canvas is 200x200 px. x runs from 0 (left) to 199 (right); y from 0 (top) to 199 (bottom). The images are enlarged 2x and carry a faint grid: lines every 25 px, labels every 50 px, all in canvas coordinates. Read positions from the grid labels; never guess. The grid is only a measuring aid and is not part of the painting, so never criticise it. Judge only what you actually SEE.

This is round {{round?}} of at most {MAX_ROUNDS}.
From round 2 on you see IMAGE A (before this round) and IMAGE B (after this round). In round 1 you only see IMAGE B.
The Painter's own notes on this round: {{painter_notes?}}
Your review of the previous round (empty in round 1): {{critique?}}

Write your review in exactly this format:
SCORE: <1-10 for IMAGE B>
COMPARED TO PREVIOUS ROUND: <BETTER, SAME or WORSE; in round 1 write FIRST ROUND> - <one sentence: what improved or what got lost>
KEEP:
- <parts that already look right and must NOT be painted over>
PROBLEMS:
- <missing elements, wrong colours, wrong positions, sizes or proportions>
CHANGES FOR NEXT ROUND:
1. <small, local, concrete instruction with coordinates, sizes and colours, e.g. "Draw an orange triangle with corners (100,62), (100,68), (115,65) for the carrot nose.">
(give at most 3 numbered changes, most important first; never ask the Painter to repaint a large area that contains finished details)
Measure each object on the grid before giving coordinates, and also say where it goes relative to existing objects (e.g. "on the head, which spans about x 85-115, y 30-60").
If this round was SAME (no visible change), your previous coordinates were probably wrong: measure again and give NEW, corrected coordinates or sizes. Never repeat an instruction word for word.

DECISIONS (after writing the review):
- If IMAGE B is clearly WORSE than IMAGE A (something that worked was damaged or erased), call the reject_round tool with a one-sentence reason. The canvas is then reset to IMAGE A, so write your CHANGES FOR NEXT ROUND relative to IMAGE A.
- If the drawing clearly shows every element of the subject, looks good, and your SCORE is 8 or higher, call the exit_loop tool to end the session. Never stop in round 1.
- Otherwise call no tool.
Never call both reject_round and exit_loop in the same round.
"""

model = make_model()

painter = LlmAgent(
    name="painter",
    model=model,
    description="Draws and refines the picture on the canvas using drawing tools.",
    instruction=PAINTER_INSTRUCTION,
    tools=PAINTER_TOOLS,
    include_contents="none",
    output_key="painter_notes",
    before_agent_callback=start_round,
    before_model_callback=show_canvas_to_painter,
    after_agent_callback=save_round_image,
)

critic = LlmAgent(
    name="critic",
    model=model,
    description="Compares the new image with the previous one, gives structured "
                "feedback, rejects rounds that made it worse, or stops the loop.",
    instruction=CRITIC_INSTRUCTION,
    tools=[reject_round, exit_loop],
    include_contents="none",
    before_agent_callback=clear_rejection_flag,
    before_model_callback=show_canvas_to_critic,
    after_model_callback=store_critique,
)

root_agent = LoopAgent(
    name="painter_critic_loop",
    sub_agents=[painter, critic],
    max_iterations=MAX_ROUNDS,
)