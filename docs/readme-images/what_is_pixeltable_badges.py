"""Write what-is-pixeltable-{python,typescript}-badges-{light,dark}.svg: the four points of what_is_pixeltable.py, each
with a numbered badge, and the code of what_is_pixeltable_files.py, with the same badge on a tinted band behind each
point's code lines.

The accent colors meet WCAG 2.0 AA (4.5:1) as text on the card, on the badge fills and on the bands, and so do the
text colors on each of their backgrounds. Requires the packages of what_is_pixeltable.py and the Noto Sans Mono
fonts in /usr/share/fonts.
"""

import re
from dataclasses import dataclass
from pathlib import Path

from pygments.token import Token
from what_is_pixeltable import POINTS, SANS, SANS_BOLD, TEXT_LINE, TEXT_SIZE, TITLE_SIZE, WIDTH, Canvas, Example, Font
from what_is_pixeltable_files import APPS, UDFS, SourceFile

MONO = Font('/usr/share/fonts/truetype/noto/NotoSansMono-Regular.ttf', 'n')
MONO_BOLD = Font('/usr/share/fonts/truetype/noto/NotoSansMono-Bold.ttf', 'N')


@dataclass
class Accent:
    color: str  # badge number, badge outline and bar
    fill: str  # badge background
    band: str  # background of the code lines


@dataclass
class Palette:
    card: str
    border: str
    panel: str
    header: str
    title: str  # titles, file names and code
    text: str
    keyword: str
    string: str
    number: str
    accents: list[Accent]


PALETTES = {
    'light': Palette(
        card='#f3efe6',
        border='#dcd4c6',
        panel='#fffdf9',
        header='#f9f5ee',
        title='#1c2541',
        text='#63656b',
        keyword='#4a5471',
        string='#56617a',
        number='#5c6370',
        accents=[
            Accent('#535dab', '#dfdff4', '#ececf9'),
            Accent('#79622a', '#f9e1b0', '#fff3d5'),
            Accent('#885132', '#f6d1bc', '#f9e4d8'),
            Accent('#8e3654', '#f2cad6', '#f6dde4'),
        ],
    ),
    'dark': Palette(
        card='#1c1b19',
        border='#3b372f',
        panel='#232120',
        header='#2a2826',
        title='#efe9de',
        text='#b2aa9c',
        keyword='#a9b3cf',
        string='#bcc4d6',
        number='#bdb7ab',
        accents=[
            Accent('#999fce', '#383841', '#35343a'),
            Accent('#bf9c47', '#403723', '#3a3326'),
            Accent('#cd9677', '#43362e', '#3c332d'),
            Accent('#d48ea6', '#443438', '#3e3134'),
        ],
    ),
}

PAD = 20.0
BADGE = 22.0
BAND_BADGE = 19.0
NUMBER_SIZE = 12.5
POINT_GAP = 28.0
COLUMN_GAP = 22.0
CODE_SIZE = 12.0
CODE_LINE = 21.0
HEADER_H = 38.0
NAME_SIZE = 12.5
CODE_PAD_Y = 12.0
# room for the band badges left of the code
GUTTER = 38.0
PANEL_GAP = 16.0


@dataclass
class Panel:
    file: SourceFile
    x: float
    y: float
    w: float
    h: float

    def line_top(self, i: int) -> float:
        return self.y + HEADER_H + CODE_PAD_Y + i * CODE_LINE


def colored_lines(example: Example, palette: Palette) -> list[list[tuple[str, str]]]:
    """Split the code into lines of (text, color), with keywords, strings and numbers set off from the rest."""
    lines: list[list[tuple[str, str]]] = [[]]
    for ttype, value in example.lexer.get_tokens(example.code):
        if re.fullmatch(r'\d+(\.\d+)?', value) is not None:
            color = palette.number
        elif ttype in Token.Literal.String:
            color = palette.string
        elif ttype in Token.Keyword or ttype in Token.Operator.Word or ttype in Token.Name.Decorator:
            color = palette.keyword
        else:
            color = palette.title
        for j, part in enumerate(value.split('\n')):
            if j > 0:
                lines.append([])
            if part != '':
                lines[-1].append((part, color))
    return lines[: len(example.code.splitlines())]


def badge(canvas: Canvas, n: int, x: float, cy: float, size: float, accent: Accent) -> None:
    canvas.body.append(
        f'<rect x="{x:.2f}" y="{cy - size / 2:.2f}" width="{size:g}" height="{size:g}" rx="5" fill="{accent.fill}" '
        f'stroke="{accent.color}" stroke-width="1.2"/>'
    )
    label = str(n)
    label_x = x + size / 2 - SANS_BOLD.width(label, NUMBER_SIZE) / 2
    canvas.text(SANS_BOLD, label, label_x, cy + NUMBER_SIZE * 0.36, NUMBER_SIZE, accent.color)


def draw_panel(canvas: Canvas, panel: Panel, palette: Palette) -> None:
    x, y, w, h, r = panel.x, panel.y, panel.w, panel.h, 8
    canvas.body.append(
        f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" rx="{r}" fill="{palette.panel}"/>'
    )
    hy = y + HEADER_H
    canvas.body.append(
        f'<path d="M{x:.2f},{hy:.2f} V{y + r:.2f} Q{x:.2f},{y:.2f} {x + r:.2f},{y:.2f} H{x + w - r:.2f} '
        f'Q{x + w:.2f},{y:.2f} {x + w:.2f},{y + r:.2f} V{hy:.2f} z" fill="{palette.header}"/>'
    )
    canvas.body.append(f'<path d="M{x:.2f},{hy:.2f} H{x + w:.2f}" stroke="{palette.border}" stroke-width="1"/>')
    canvas.body.append(
        f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" rx="{r}" fill="none" '
        f'stroke="{palette.border}" stroke-width="1"/>'
    )
    canvas.text(MONO_BOLD, panel.file.name, x + 16, y + HEADER_H / 2 + NAME_SIZE * 0.35, NAME_SIZE, palette.title)


def render(lang: str, theme: str) -> str:
    palette = PALETTES[theme]
    canvas = Canvas(defs={}, body=[])
    char_width = MONO.advance('x', CODE_SIZE)
    all_files = [*APPS.values(), UDFS]
    panel_w = GUTTER + max(len(line) for f in all_files for line in f.example.code.splitlines()) * char_width + 14
    panel_x = WIDTH - PAD - panel_w
    code_x = panel_x + GUTTER
    title_x = PAD + BADGE + 12
    text_w = panel_x - COLUMN_GAP - title_x

    blocks = []
    for title, text in POINTS:
        title_lines = SANS_BOLD.wrap(title, TITLE_SIZE, text_w)
        text_lines = SANS.wrap(text, TEXT_SIZE, text_w)
        blocks.append((title_lines, text_lines, (len(title_lines) + len(text_lines)) * TEXT_LINE))
    # the points start at even intervals, as far apart as the tallest point needs
    pitch = max(b[2] for b in blocks) + POINT_GAP
    stack_h = (len(blocks) - 1) * pitch + blocks[-1][2]

    # both languages share the panel heights, which keeps the points in the same place
    app_lines = max(len(f.example.code.splitlines()) for f in APPS.values())
    app_h = HEADER_H + 2 * CODE_PAD_Y + app_lines * CODE_LINE
    udfs_h = HEADER_H + 2 * CODE_PAD_Y + len(UDFS.example.code.splitlines()) * CODE_LINE
    code_h = app_h + PANEL_GAP + udfs_h
    # the stack of points and the two panels share a vertical midpoint
    content_h = max(stack_h, code_h)
    stack_y = PAD + (content_h - stack_h) / 2
    code_y = PAD + (content_h - code_h) / 2
    height = content_h + 2 * PAD
    app = Panel(APPS[lang], panel_x, code_y, panel_w, app_h)
    udfs = Panel(UDFS, panel_x, code_y + app_h + PANEL_GAP, panel_w, udfs_h)
    # (panel, first line, last line) for each point
    targets = [(app, first, last) for first, last in app.file.example.targets] + [
        (udfs, first, last) for first, last in UDFS.example.targets
    ]

    canvas.body.append(
        f'<rect x="0.5" y="0.5" width="{WIDTH - 1:g}" height="{height - 1:g}" rx="10" fill="{palette.card}" '
        f'stroke="{palette.border}" stroke-width="1"/>'
    )
    for k, ((title_lines, text_lines, block_h), accent) in enumerate(zip(blocks, palette.accents)):
        top = stack_y + k * pitch
        badge_cy = top + TEXT_LINE / 2
        badge(canvas, k + 1, PAD, badge_cy, BADGE, accent)
        bar_x = PAD + BADGE / 2
        canvas.body.append(
            f'<path d="M{bar_x:.2f},{badge_cy + BADGE / 2 + 6:.2f} V{top + block_h - 4:.2f}" stroke="{accent.color}" '
            f'stroke-width="2" stroke-linecap="round"/>'
        )
        baseline = top + TEXT_LINE / 2 + TITLE_SIZE * 0.35
        for line in title_lines:
            canvas.text(SANS_BOLD, line, title_x, baseline, TITLE_SIZE, palette.title)
            baseline += TEXT_LINE
        for line in text_lines:
            canvas.text(SANS, line, title_x, baseline, TEXT_SIZE, palette.text)
            baseline += TEXT_LINE

    for panel in (app, udfs):
        draw_panel(canvas, panel, palette)
    for k, ((panel, first, last), accent) in enumerate(zip(targets, palette.accents)):
        y0 = panel.line_top(first) + 1
        y1 = panel.line_top(last) + CODE_LINE - 1
        canvas.body.append(
            f'<rect x="{panel.x + 6:.2f}" y="{y0:.2f}" width="{panel.w - 12:.2f}" height="{y1 - y0:.2f}" rx="5" '
            f'fill="{accent.band}"/>'
        )
        badge(canvas, k + 1, panel.x + 9, (y0 + y1) / 2, BAND_BADGE, accent)
    for panel in (app, udfs):
        for i, tokens in enumerate(colored_lines(panel.file.example, palette)):
            x = code_x
            baseline = panel.line_top(i) + CODE_LINE / 2 + CODE_SIZE * 0.35
            for part, color in tokens:
                x = canvas.text(MONO, part, x, baseline, CODE_SIZE, color)

    language = {'python': 'Python', 'typescript': 'TypeScript'}[lang]
    title = f'What is Pixeltable ({language}): ' + '; '.join(f'{p[0]}: {p[1]}' for p in POINTS)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH:.0f}" height="{height:.0f}" '
        f'viewBox="0 0 {WIDTH:.0f} {height:.0f}" role="img">\n<title>{title}</title>\n'
        f'<defs>\n' + '\n'.join(canvas.defs.values()) + '\n</defs>\n' + '\n'.join(canvas.body) + '\n</svg>\n'
    )


if __name__ == '__main__':
    out_dir = Path(__file__).parent
    for lang in APPS:
        for theme in PALETTES:
            (out_dir / f'what-is-pixeltable-{lang}-badges-{theme}.svg').write_text(render(lang, theme))
