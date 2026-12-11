# Painter–Critic: a multi-agent drawing loop with Google ADK

Two ADK agents work together to make a 200×200 digital drawing. A **Painter** draws on a canvas with drawing tools. A **Critic** looks at the rendered image and gives structured feedback. They take turns in rounds until the Critic decides the drawing is good enough, or until 30 rounds have run.

## Subject prompt

> A snowman in a winter landscape. The snowman has three white snowballs stacked on top of each other (largest at the bottom), two black dot eyes, an orange carrot nose and a black top hat. White snow covers the ground, the sky is light blue, and two dark green pine trees stand on the left and right sides of the picture.

The subject is set in `agents.py` (`SUBJECT`).

## How to run

Requires Python 3.11 or newer, and access to the Lehmus API, which works **only on the University network or VPN**. Plain campus Wi-Fi may not be enough, so connect the VPN.

```bash
python -m venv .venv
# Windows (PowerShell): .\.venv\Scripts\Activate.ps1
# macOS/Linux:          source .venv/bin/activate
pip install -r requirements.txt
```

Create a `.env` file in the project folder (see `.env.example`):

```
LEHMUS_API_KEY=your_key_here
```

Then run:

```bash
python main.py
```

Output, all in `outputs/`:
- `round_001.png`, `round_002.png`, … is the canvas after each round's Painter step, which is the image the Critic reviewed
- `final.png` is the last canvas
- `conversation_log.txt` is the full Painter/Critic conversation, including every tool call

`test_1_text.py`, `test_2_tool.py` and `test_3_image.py` are small smoke tests for the model connection, tool calling and image input.

## Project structure

| File | Purpose |
|---|---|
| `canvas.py` | The shared 200×200 PIL canvas, how it is rendered for the model, and the five drawing tools |
| `agents.py` | Subject, model, both `LlmAgent`s, their callbacks and instructions, and the `LoopAgent` |
| `main.py` | Calls the runner **once** and streams and logs every event |

## Design decisions

### Pattern: generator–critic loop (`LoopAgent`)
The task is iterative refinement: generate, evaluate, revise. ADK's `LoopAgent` matches this directly. Its `sub_agents=[painter, critic]` run in order on each iteration, so one iteration is exactly one round, and `max_iterations=30` enforces the round limit. The Critic owns the stop decision. It has ADK's built-in `exit_loop` tool, which sets `escalate` and ends the loop. The Python code never loops over agents. `main.py` calls `runner.run_async` once and only logs events.

### Distinct roles
- **Painter:** the only agent with drawing tools. Its instruction gives the subject, explains the coordinate system, says to paint background first and details last, limits it to 3–15 tool calls per round, and tells it to work through the Critic's numbered changes.
- **Critic:** has no drawing tools, only `exit_loop`. It must answer in a fixed format (`SCORE`, `WHAT WORKS`, `PROBLEMS`, `CHANGES FOR NEXT ROUND` with coordinates and colours) so the feedback is concrete enough to act on. It may stop only when every element is present and its score is at least 8, and never in round 1.

### How the agents see the image (multimodal)
Both agents have a `before_model_callback` that renders the current canvas to PNG and adds it to the model request as a `google.genai.types.Part` with `inline_data`. LiteLLM converts this to the OpenAI vision format.
- The **Painter** sees the canvas with a faint coordinate grid (lines every 25 px, labelled every 50 px), so it doesn't have to guess where to put pixels. The callback runs before *every* Painter model call, so within a round it also sees the results of its own previous tool calls.
- The **Critic** sees the clean image without a grid. This is the same picture that is saved as `round_NNN.png`.
- Images are enlarged 2× with nearest-neighbour scaling, so small details stay sharp for the vision model. The saved files keep the real 200×200 size.

### Passing feedback between rounds (session state)
Both agents use `include_contents="none"` and `output_key`. The Critic's review is saved to the state key `critique`, and the Painter's summary to `painter_notes`. The instructions read these back through ADK templating (`{critique?}`, `{painter_notes?}`, `{round?}`). Each model call therefore gets a short, focused context (instruction, latest feedback, current image) instead of a history that grows with every round. This keeps the token count steady across 30 rounds and stops the Painter from acting on old feedback.

### Tools (5, all drawing many pixels per call)
| Tool | Why |
|---|---|
| `fill_background(color)` | Sky or base colour in one call |
| `draw_rectangle(x0,y0,x1,y1,color)` | Walls, door, window, ground, trunk |
| `draw_circle(cx,cy,radius,color)` | Sun, tree crown |
| `draw_triangle(x0,y0,x1,y1,x2,y2,color)` | Roof, mountains, pine trees |
| `draw_line(x0,y0,x1,y1,width,color)` | Outlines, branches, window frames, sun rays |

Each tool draws a filled shape rather than single pixels, so progress is visible in every round. Every argument is a plain int or string, because simple schemas make tool calling more reliable with an open model. Colours accept CSS names or hex codes. Coordinates are clamped to the canvas, and bad colours return a helpful error message instead of crashing. Each round has a budget of 15 tool calls, enforced in session state, so the Painter cannot loop forever inside one round.

### Callbacks used
| Callback | Agent | Purpose |
|---|---|---|
| `before_agent_callback=start_round` | Painter | Increments `round` and resets the tool budget |
| `before_model_callback` | both | Attaches the current canvas image |
| `after_agent_callback=save_round_image` | Painter | Saves `outputs/round_NNN.png` |

## Observations on the output images

### Final run (snowman, 21 rounds)
The Critic ended the session with `exit_loop` after round 21 (score 10/10).
Images: `outputs/round_001.png` … `outputs/round_021.png`, log: `outputs/conversation_log.txt`.

**What went well**
- The scene composition was right early on: light blue sky, white snowy ground, two dark green pine trees left and right, and the snowman in the centre. These elements stayed stable for the whole run because the Critic listed them under KEEP and the Painter did not paint over them.
- The face and hat (black dot eyes, orange carrot nose, black top hat) were present from round 1 and kept afterwards, although the eyes and nose disappeared in some rounds (e.g. 6, 7, 10).
- Round 1 vs. final: round 1 followed the prompt perfectly; the drawing was easily recognizable and can be considered a good drawing. Round 21 is extremely botched, with blue horizontal lines cutting the snowman, and the face appearing in front of the hat.
- From round 19 to 20 the Painter acted on the Critic's request to "soften the blocky sides" by adding white circles on both sides of the body. This is a clear example of feedback turning directly into a visible change.
- The feedback loop worked as intended: the Critic's numbered changes with coordinates were usually carried out one by one in the next round's tool calls (see the log).

**What went wrong**
- **The snowman never really became three separate snowballs.** The Painter built the body as one stacked white shape and suggested the three balls with thin light-blue "separation lines". Later rounds spent most of their effort fixing gaps in these lines instead of reshaping the snowballs.
- **The Critic overrated the final rounds.** Round 20 and round 21 look practically identical, but the Critic rated round 21 as "BETTER" and raised its score from 9 to 10, saying it had "no problems". Small fixes, like a few pixels of line, are hard to see even at 2× zoom, so the Critic seems to have trusted the Painter's notes ("I filled the gaps") more than the image.
- **The hat overlaps the top of the head**, and the head is small compared to the body. The Critic did not point this out.
- **Progress slowed down in the late rounds**, when the changes became pixel-level touch-ups that are hard for both models to see.

**Possible improvements**
- Stop the Critic from relying on the Painter's notes: hide `painter_notes` from it, or require it to describe the visible difference between image A and B before it may answer BETTER.
- A stricter stop rule, for example requiring two rounds in a row with score ≥ 9, or a check of each subject element ("are there three separate round snowballs?").
- An outline or "erase" tool so the Painter can shape forms more precisely.