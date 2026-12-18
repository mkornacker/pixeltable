"""Write what-is-pixeltable-python-{a-numbers,b-colors}-{light,dark}.svg: the four points of what_is_pixeltable.py,
linked to the code by numbered badges instead of arrows. Variant A draws all badges in the accent color, variant B gives
each point its own color.

Requires the same packages and fonts as what_is_pixeltable.py.
"""

from pathlib import Path

from pygments.lexers import PythonLexer
from what_is_pixeltable import (
    CODE_LINE,
    CODE_PAD,
    CODE_SIZE,
    EXAMPLES,
    LEFT_WIDTH,
    MARGIN,
    MONO,
    POINT_GAP,
    POINTS,
    SANS,
    SANS_BOLD,
    TEXT_LINE,
    TEXT_SIZE,
    THEMES,
    TITLE_SIZE,
    WIDTH,
    Canvas,
    Example,
    colored_tokens,
)

# without arrows, summarize can come before the class, as Python requires
EXAMPLE = Example(
    PythonLexer(),
    """\
import pixeltable as pxt

TableModel = pxt.model_base()

@pxt.udf
def summarize(video: pxt.Video) -> str:
    return my_model.summarize(video)

class Videos(TableModel, name='videos'):
    video: pxt.Video
    first_frame = video.extract_frame(timestamp=0.0)
    summary = summarize(video)
""",
    [(8, 8), (9, 9), (10, 11), (4, 6)],
)

# GitHub's blue, green, orange and purple
POINT_COLORS = {
    'light': ['#0969da', '#1a7f37', '#bc4c00', '#8250df'],
    'dark': ['#4493f8', '#3fb950', '#db6d28', '#ab7df8'],
}

BADGE_R = 8.0
BADGE_SIZE = 10.5
# room for the badges left of the code
GUTTER = 16.0


def badge(canvas: Canvas, n: int, cx: float, cy: float, fill: str, ink: str) -> None:
    canvas.body.append(f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{BADGE_R:g}" fill="{fill}"/>')
    label = str(n)
    canvas.text(SANS_BOLD, label, cx - SANS_BOLD.width(label, BADGE_SIZE) / 2, cy + BADGE_SIZE * 0.36, BADGE_SIZE, ink)


def render(theme: str, colored: bool) -> str:
    colors = THEMES[theme]
    markers = POINT_COLORS[theme] if colored else [colors['accent']] * len(POINTS)
    canvas = Canvas(defs={}, body=[])
    code_lines = EXAMPLE.code.splitlines()
    char_width = MONO.advance('x', CODE_SIZE)
    # the code panel of the arrow version, which fits both languages, plus the gutter
    panel_w = (
        max(len(line) for e in EXAMPLES.values() for line in e.code.splitlines()) * char_width + 2 * CODE_PAD + GUTTER
    )
    panel_h = max(len(e.code.splitlines()) for e in EXAMPLES.values()) * CODE_LINE + 2 * CODE_PAD
    panel_x = WIDTH - 2 * MARGIN - panel_w
    code_x = panel_x + CODE_PAD + GUTTER

    blocks = []
    for title, text in POINTS:
        title_lines = SANS_BOLD.wrap(title, TITLE_SIZE, LEFT_WIDTH)
        text_lines = SANS.wrap(text, TEXT_SIZE, LEFT_WIDTH)
        blocks.append((title_lines, text_lines, (len(title_lines) + len(text_lines)) * TEXT_LINE))
    stack_h = sum(b[2] for b in blocks) + (len(blocks) - 1) * POINT_GAP
    badge_x = (
        max(SANS_BOLD.width(line, TITLE_SIZE) for title_lines, _, _ in blocks for line in title_lines) + 14 + BADGE_R
    )
    panel_y = max(0.0, (stack_h - panel_h) / 2)
    stack_y = max(0.0, (panel_h - stack_h) / 2)
    height = max(panel_y + panel_h, stack_y + stack_h) + 4 + 2 * MARGIN
    tops = [panel_y + CODE_PAD + i * CODE_LINE for i in range(len(code_lines))]

    canvas.body.append(
        f'<rect x="{panel_x:.2f}" y="{panel_y:.2f}" width="{panel_w:.2f}" height="{panel_h:.2f}" rx="6" '
        f'fill="{colors["code_bg"]}"/>'
    )
    y = stack_y
    for k, ((title_lines, text_lines, block_h), (first, last)) in enumerate(zip(blocks, EXAMPLE.targets)):
        baseline = y + TEXT_LINE / 2 + TITLE_SIZE * 0.35
        for line in title_lines:
            canvas.text(SANS_BOLD, line, 0, baseline, TITLE_SIZE, colors['title'])
            baseline += TEXT_LINE
        for line in text_lines:
            canvas.text(SANS, line, 0, baseline, TEXT_SIZE, colors['text'])
            baseline += TEXT_LINE
        badge(canvas, k + 1, badge_x, y + len(title_lines) * TEXT_LINE / 2, markers[k], colors['page_bg'])

        indent = min(len(code_lines[i]) - len(code_lines[i].lstrip()) for i in range(first, last + 1))
        longest = max(len(code_lines[i]) for i in range(first, last + 1))
        x0 = code_x + indent * char_width - 5
        x1 = code_x + longest * char_width + 5
        y0 = tops[first] + 2
        y1 = tops[last] + CODE_LINE - 2
        canvas.body.append(
            f'<rect x="{x0:.2f}" y="{y0:.2f}" width="{x1 - x0:.2f}" height="{y1 - y0:.2f}" rx="4" '
            f'fill="{markers[k]}" fill-opacity="0.1" stroke="{markers[k]}" stroke-opacity="0.6"/>'
        )
        badge(canvas, k + 1, x0 - BADGE_R - 3, tops[first] + CODE_LINE / 2, markers[k], colors['page_bg'])
        y += block_h + POINT_GAP

    for i, tokens in enumerate(colored_tokens(EXAMPLE, colors)):
        x = code_x
        baseline = tops[i] + CODE_LINE / 2 + CODE_SIZE * 0.35
        for part, color in tokens:
            x = canvas.text(MONO, part, x, baseline, CODE_SIZE, color)

    title = 'What is Pixeltable (Python): ' + '; '.join(f'{p[0]}: {p[1]}' for p in POINTS)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH:.0f}" height="{height:.0f}" '
        f'viewBox="0 0 {WIDTH:.0f} {height:.0f}" role="img">\n<title>{title}</title>\n'
        f'<defs>\n' + '\n'.join(canvas.defs.values()) + '\n</defs>\n'
        f'<rect width="{WIDTH:.0f}" height="{height:.0f}" rx="8" fill="{colors["page_bg"]}"/>\n'
        f'<g transform="translate({MARGIN:g},{MARGIN:g})">\n' + '\n'.join(canvas.body) + '\n</g>\n</svg>\n'
    )


if __name__ == '__main__':
    out_dir = Path(__file__).parent
    for theme in THEMES:
        (out_dir / f'what-is-pixeltable-python-a-numbers-{theme}.svg').write_text(render(theme, colored=False))
        (out_dir / f'what-is-pixeltable-python-b-colors-{theme}.svg').write_text(render(theme, colored=True))
