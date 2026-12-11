"""The shared 200x200 canvas and the Painter's drawing tools.

The canvas is a single module-level PIL image. Every drawing tool paints
directly onto it, so whatever the Painter draws is immediately visible in
the next image that the callbacks show to the model.
"""
import io
import os
import shutil

from google.adk.tools import ToolContext
from PIL import Image, ImageColor, ImageDraw

OUTPUT_DIR = "outputs"
SIZE = 200
VIEW_SCALE = 2
GRID_STEP = 25
MAX_TOOL_CALLS_PER_ROUND = 15


class Canvas:
    def __init__(self, size: int = SIZE, background: str = "white"):
        self.size = size
        self.image = Image.new("RGB", (size, size), background)
        self.previous = self.image.copy()

    def remember(self) -> None:
        """Snapshot the canvas at the start of a round (= result of the last accepted round)."""
        self.previous = self.image.copy()

    def restore(self) -> None:
        """Undo the current round: go back to the snapshot."""
        self.image = self.previous.copy()

    def save(self, path: str) -> None:
        """Save the real 200x200 canvas (no grid, no zoom)."""
        self.image.save(path)

    def view_png(self, with_grid: bool, previous: bool = False) -> bytes:
        """PNG bytes of the canvas as shown to a model.

        The image is enlarged with nearest-neighbour scaling (pixels stay sharp).
        With with_grid=True a faint coordinate grid with labels is laid on top,
        so the Painter can see *where* things are in canvas coordinates.
        With previous=True the snapshot from the start of the round is rendered.
        """
        src = self.previous if previous else self.image
        big = src.resize(
            (self.size * VIEW_SCALE, self.size * VIEW_SCALE), Image.NEAREST
        )
        if with_grid:
            big = big.convert("RGBA")
            overlay = Image.new("RGBA", big.size, (0, 0, 0, 0))
            d = ImageDraw.Draw(overlay)
            for v in range(GRID_STEP, self.size, GRID_STEP):
                p = v * VIEW_SCALE
                alpha = 140 if v % 50 == 0 else 70
                d.line([(p, 0), (p, big.height)], fill=(90, 90, 90, alpha), width=1)
                d.line([(0, p), (big.width, p)], fill=(90, 90, 90, alpha), width=1)
                if v % 50 == 0:
                    d.text((p + 2, 2), str(v), fill=(0, 0, 0, 255))
                    d.text((2, p + 2), str(v), fill=(0, 0, 0, 255))
            big = Image.alpha_composite(big, overlay).convert("RGB")
        buf = io.BytesIO()
        big.save(buf, format="PNG")
        return buf.getvalue()

CANVAS = Canvas()

def _rgb(color: str):
    try:
        return ImageColor.getrgb(str(color).strip())
    except ValueError:
        return None

def _c(v) -> int:
    """Clamp a coordinate into the canvas."""
    return max(0, min(SIZE - 1, int(round(float(v)))))

def _spend_budget(tool_context: ToolContext):
    """Count tool calls per round; return an error dict once the cap is hit."""
    n = tool_context.state.get("tool_calls_this_round", 0)
    if n >= MAX_TOOL_CALLS_PER_ROUND:
        return {
            "status": "error",
            "message": "Tool budget for this round is used up. Stop calling tools "
                       "and write your short summary of this round now.",
        }
    tool_context.state["tool_calls_this_round"] = n + 1
    return None

def _bad_color(color: str) -> dict:
    return {
        "status": "error",
        "message": f"Unknown colour '{color}'. Use a CSS colour name like "
                   "'skyblue' or a hex code like '#8B4513'.",
    }

def fill_background(color: str, tool_context: ToolContext) -> dict:
    """Fill the ENTIRE canvas with one colour. This erases everything drawn so far,
    so only use it at the very start or when you deliberately want to restart.

    Args:
        color: CSS colour name (e.g. "skyblue") or hex code (e.g. "#87CEEB").
    """
    if err := _spend_budget(tool_context):
        return err
    rgb = _rgb(color)
    if rgb is None:
        return _bad_color(color)
    ImageDraw.Draw(CANVAS.image).rectangle([0, 0, SIZE - 1, SIZE - 1], fill=rgb)
    return {"status": "ok", "drew": f"whole canvas filled with {color}"}


def draw_rectangle(x0: int, y0: int, x1: int, y1: int, color: str,
                   tool_context: ToolContext) -> dict:
    """Draw a filled rectangle between two opposite corners.

    Args:
        x0: x of the first corner (0 = left edge, 199 = right edge).
        y0: y of the first corner (0 = top edge, 199 = bottom edge).
        x1: x of the opposite corner.
        y1: y of the opposite corner.
        color: CSS colour name or hex code.
    """
    if err := _spend_budget(tool_context):
        return err
    rgb = _rgb(color)
    if rgb is None:
        return _bad_color(color)
    xa, xb = sorted((_c(x0), _c(x1)))
    ya, yb = sorted((_c(y0), _c(y1)))
    ImageDraw.Draw(CANVAS.image).rectangle([xa, ya, xb, yb], fill=rgb)
    return {"status": "ok", "drew": f"{color} rectangle ({xa},{ya})-({xb},{yb})"}

def draw_circle(cx: int, cy: int, radius: int, color: str,
                tool_context: ToolContext) -> dict:
    """Draw a filled circle.

    Args:
        cx: x of the centre (0-199, left to right).
        cy: y of the centre (0-199, top to bottom).
        radius: radius in pixels (1-100).
        color: CSS colour name or hex code.
    """
    if err := _spend_budget(tool_context):
        return err
    rgb = _rgb(color)
    if rgb is None:
        return _bad_color(color)
    r = max(1, min(100, int(radius)))
    x, y = int(cx), int(cy)
    ImageDraw.Draw(CANVAS.image).ellipse([x - r, y - r, x + r, y + r], fill=rgb)
    return {"status": "ok", "drew": f"{color} circle centre ({x},{y}) radius {r}"}

def draw_ellipse(x0: int, y0: int, x1: int, y1: int, color: str,
                 tool_context: ToolContext) -> dict:
    """Draw a filled ellipse (oval) that fits inside the box between two opposite
    corners. Good for bodies, heads, eyes, clouds, bushes.

    Args:
        x0: x of the first corner of the bounding box.
        y0: y of the first corner of the bounding box.
        x1: x of the opposite corner.
        y1: y of the opposite corner.
        color: CSS colour name or hex code.
    """
    if err := _spend_budget(tool_context):
        return err
    rgb = _rgb(color)
    if rgb is None:
        return _bad_color(color)
    xa, xb = sorted((_c(x0), _c(x1)))
    ya, yb = sorted((_c(y0), _c(y1)))
    ImageDraw.Draw(CANVAS.image).ellipse([xa, ya, xb, yb], fill=rgb)
    return {"status": "ok", "drew": f"{color} ellipse in box ({xa},{ya})-({xb},{yb})"}

def draw_triangle(x0: int, y0: int, x1: int, y1: int, x2: int, y2: int,
                  color: str, tool_context: ToolContext) -> dict:
    """Draw a filled triangle through three corner points (good for roofs,
    mountains, tree tops).

    Args:
        x0: x of corner 1.
        y0: y of corner 1.
        x1: x of corner 2.
        y1: y of corner 2.
        x2: x of corner 3.
        y2: y of corner 3.
        color: CSS colour name or hex code.
    """
    if err := _spend_budget(tool_context):
        return err
    rgb = _rgb(color)
    if rgb is None:
        return _bad_color(color)
    pts = [(_c(x0), _c(y0)), (_c(x1), _c(y1)), (_c(x2), _c(y2))]
    ImageDraw.Draw(CANVAS.image).polygon(pts, fill=rgb)
    return {"status": "ok", "drew": f"{color} triangle {pts}"}

def draw_line(x0: int, y0: int, x1: int, y1: int, width: int, color: str,
              tool_context: ToolContext) -> dict:
    """Draw a straight line (good for outlines, branches, window frames, rays).

    Args:
        x0: x of the start point.
        y0: y of the start point.
        x1: x of the end point.
        y1: y of the end point.
        width: line thickness in pixels (1-20).
        color: CSS colour name or hex code.
    """
    if err := _spend_budget(tool_context):
        return err
    rgb = _rgb(color)
    if rgb is None:
        return _bad_color(color)
    w = max(1, min(20, int(width)))
    ImageDraw.Draw(CANVAS.image).line(
        [(_c(x0), _c(y0)), (_c(x1), _c(y1))], fill=rgb, width=w
    )
    return {"status": "ok", "drew": f"{color} line ({x0},{y0})-({x1},{y1}) width {w}"}


PAINTER_TOOLS = [fill_background, draw_rectangle, draw_circle, draw_ellipse,
                 draw_triangle, draw_line]

def reject_round(reason: str, tool_context: ToolContext) -> dict:
    """Reject the Painter's latest round because it made the drawing WORSE than
    the previous round. The canvas is reset to how it looked before this round,
    so the Painter can try again from the better version.

    Args:
        reason: one sentence saying what got worse (e.g. "the window crossbars were erased").
    """
    rnd = tool_context.state.get("round", 1)
    if rnd <= 1:
        return {"status": "error", "message": "Round 1 cannot be rejected."}
    final_path = os.path.join(OUTPUT_DIR, f"round_{rnd:03d}.png")
    if os.path.exists(final_path):   # keep the rejected attempt for the record
        shutil.copy(final_path, os.path.join(OUTPUT_DIR, f"round_{rnd:03d}_rejected.png"))
    CANVAS.restore()
    CANVAS.save(final_path)          # round_NNN.png = accepted canvas after round NNN
    tool_context.state["last_round_rejected"] = reason
    tool_context.actions.skip_summarization = True   # end the Critic's turn here
    return {"status": "ok",
            "message": f"Round {rnd} rejected and canvas restored to round {rnd - 1}."}