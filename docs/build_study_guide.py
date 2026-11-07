"""Build an offline handbook from the authored guide and verified source metadata.

This is document tooling, not a scheduler entry point. It reads the repository,
extracts its own AST/docstrings and existing schema reference, and creates a PDF.
It never imports project modules, loads model pickles, or launches learning.
"""

import ast
from datetime import datetime, timezone
from hashlib import sha256
from html import escape
import json
from pathlib import Path
import re
import subprocess

import reportlab
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.pdfmetrics import Font
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate,
    Flowable,
    Frame,
    KeepTogether,
    PageBreak,
    PageTemplate,
    Paragraph,
    Preformatted,
    Spacer,
    Table,
    TableStyle,
)
from reportlab.platypus.tableofcontents import TableOfContents


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "output/pdf/codebase-study-guide.pdf"
TEMP = ROOT / "tmp/pdfs"
RUNTIME = Path("/Users/ananth/.cache/codex-runtimes/codex-primary-runtime/dependencies")
FONT_DIR = RUNTIME / "node/node_modules/pdfjs-dist/standard_fonts"
MONO = (
    RUNTIME
    / "native/libreoffice-headless/libreoffice/LibreOfficeDev.app/Contents/Resources/fonts/truetype/DejaVuSansMono.ttf"
)

for name, filename in (
    ("Guide", "LiberationSans-Regular.ttf"),
    ("Guide-Bold", "LiberationSans-Bold.ttf"),
    ("Guide-Italic", "LiberationSans-Italic.ttf"),
    ("Guide-BoldItalic", "LiberationSans-BoldItalic.ttf"),
):
    # Codex's fonts are optional: a normal ReportLab installation includes Vera,
    # so rebuilding this handbook does not require an AI subscription/runtime.
    fallback_name = {
        "Guide": "Vera.ttf",
        "Guide-Bold": "VeraBd.ttf",
        "Guide-Italic": "VeraIt.ttf",
        "Guide-BoldItalic": "VeraBI.ttf",
    }[name]
    font_path = FONT_DIR / filename
    if not font_path.exists():
        font_path = Path(reportlab.__file__).parent / "fonts" / fallback_name
    pdfmetrics.registerFont(TTFont(name, str(font_path)))
if MONO.exists():
    pdfmetrics.registerFont(TTFont("Guide-Mono", str(MONO)))
else:
    pdfmetrics.registerFont(Font("Guide-Mono", "Courier", "WinAnsiEncoding"))
pdfmetrics.registerFontFamily(
    "Guide",
    normal="Guide",
    bold="Guide-Bold",
    italic="Guide-Italic",
    boldItalic="Guide-BoldItalic",
)

NAVY = colors.HexColor("#17334A")
TEAL = colors.HexColor("#087D82")
INK = colors.HexColor("#253544")
MUTED = colors.HexColor("#586A79")
PALE = colors.HexColor("#EDF5F6")
BORDER = colors.HexColor("#D5E2E9")
PAGE_WIDTH, PAGE_HEIGHT = A4
MARGIN = 48
WIDTH = PAGE_WIDTH - 2 * MARGIN

styles = getSampleStyleSheet()
styles.add(
    ParagraphStyle(
        "GuideBody",
        fontName="Guide",
        fontSize=10.1,
        leading=14.6,
        textColor=INK,
        spaceAfter=8,
        splitLongWords=True,
        allowWidows=0,
        allowOrphans=0,
    )
)
styles.add(
    ParagraphStyle(
        "GuideH1",
        parent=styles["GuideBody"],
        fontName="Guide-Bold",
        fontSize=22,
        leading=27,
        textColor=NAVY,
        spaceBefore=0,
        spaceAfter=17,
        keepWithNext=True,
    )
)
styles.add(
    ParagraphStyle(
        "GuideH2",
        parent=styles["GuideBody"],
        fontName="Guide-Bold",
        fontSize=13.1,
        leading=17,
        textColor=TEAL,
        spaceBefore=13,
        spaceAfter=7,
        keepWithNext=True,
    )
)
styles.add(
    ParagraphStyle(
        "GuideH3",
        parent=styles["GuideBody"],
        fontName="Guide-Bold",
        fontSize=10.7,
        leading=14,
        textColor=NAVY,
        spaceBefore=11,
        spaceAfter=5,
        keepWithNext=True,
    )
)
styles.add(
    ParagraphStyle(
        "GuideSmall",
        parent=styles["GuideBody"],
        fontSize=8.3,
        leading=11.1,
        spaceAfter=5,
    )
)
styles.add(
    ParagraphStyle(
        "GuideTable",
        parent=styles["GuideSmall"],
        fontSize=8.1,
        leading=10.7,
        spaceAfter=0,
    )
)
styles.add(
    ParagraphStyle(
        "GuideTableHead",
        parent=styles["GuideTable"],
        fontName="Guide-Bold",
        textColor=colors.white,
    )
)
styles.add(
    ParagraphStyle(
        "GuideQuote",
        parent=styles["GuideBody"],
        fontName="Guide-Italic",
        backColor=PALE,
        borderColor=BORDER,
        borderWidth=0.5,
        borderPadding=10,
        leftIndent=12,
        rightIndent=12,
        spaceBefore=8,
        spaceAfter=14,
    )
)
styles.add(
    ParagraphStyle(
        "GuideCode",
        fontName="Guide-Mono",
        fontSize=7.9,
        leading=10.8,
        textColor=INK,
        backColor=colors.HexColor("#F3F6F8"),
        borderColor=BORDER,
        borderWidth=0.4,
        borderPadding=8,
        spaceBefore=5,
        spaceAfter=11,
    )
)


def normalize(text):
    """Use reliably rendered punctuation; retain mathematical meaning in prose."""
    translations = {
        "\u2010": "-",
        "\u2011": "-",
        "\u2012": "-",
        "\u2013": "-",
        "\u2014": " - ",
        "\u2212": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u00a0": " ",
        "\u00d7": " x ",
        "\u2192": " -> ",
        "\u0393": "Gamma",
        "\u03a6": "Phi",
        "\u03b3": "gamma",
        "\u03c4": "tau",
        "\u00b5": "mu",
        "\u03bc": "mu",
        "\u03c3": "sigma",
        "\u2264": "<=",
        "\u2265": ">=",
    }
    for source, replacement in translations.items():
        text = text.replace(source, replacement)
    return text


def inline(text):
    """Render a small, controlled Markdown subset without treating code as XML."""
    text = normalize(text)
    pieces = re.split(r"(`[^`]+`)", text)
    result = []
    for piece in pieces:
        if piece.startswith("`") and piece.endswith("`"):
            result.append(
                '<font name="Guide-Mono" size="8.6">' + escape(piece[1:-1]) + "</font>"
            )
        else:
            value = escape(piece)
            value = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", value)
            value = re.sub(
                r"\[([^\]]+)\]\(([^)]+)\)", r'<link href="\2">\1</link>', value
            )
            result.append(value)
    return "".join(result)


class Diagram(Flowable):
    """Small repository-native diagrams; all figures are illustrative, not data."""

    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.width = WIDTH
        self.height = {"system": 190, "network": 178, "reward": 148, "branches": 152}[
            kind
        ]

    def box(self, x, y, width, height, title, lines=()):
        canvas = self.canv
        canvas.setFillColor(PALE)
        canvas.setStrokeColor(BORDER)
        canvas.roundRect(x, y, width, height, 6, fill=1, stroke=1)
        canvas.setFillColor(NAVY)
        canvas.setFont("Guide-Bold", 10)
        canvas.drawCentredString(x + width / 2, y + height - 18, title)
        canvas.setFont("Guide", 8.5)
        for index, line in enumerate(lines):
            canvas.drawCentredString(x + width / 2, y + height - 33 - index * 12, line)

    def arrow(self, x1, y1, x2, y2):
        canvas = self.canv
        canvas.setStrokeColor(TEAL)
        canvas.setLineWidth(1.2)
        canvas.line(x1, y1, x2, y2)
        if x2 != x1:
            direction = 1 if x2 > x1 else -1
            canvas.line(x2, y2, x2 - direction * 5, y2 + 3)
            canvas.line(x2, y2, x2 - direction * 5, y2 - 3)
        else:
            direction = 1 if y2 > y1 else -1
            canvas.line(x2, y2, x2 - 3, y2 - direction * 5)
            canvas.line(x2, y2, x2 + 3, y2 - direction * 5)

    def draw(self):
        canvas = self.canv
        if self.kind == "system":
            self.box(
                0,
                105,
                146,
                62,
                "Data + carbon",
                ("Job records / profiles", "May-only preparation"),
            )
            self.box(
                176,
                105,
                146,
                62,
                "Environment",
                ("Observation + legal mask", "One arriving job"),
            )
            self.box(
                352,
                105,
                WIDTH - 352,
                62,
                "Policy",
                ("3 learners / 1 action", "Choose a VC"),
            )
            self.arrow(146, 136, 176, 136)
            self.arrow(322, 136, 352, 136)
            self.box(
                176,
                13,
                146,
                62,
                "Reservation + cost",
                ("Slots / complete tails", "QoS / provisional kg"),
            )
            self.box(
                352,
                13,
                WIDTH - 352,
                62,
                "Learn + compare",
                ("Separate agent rewards", "May checks / frozen June"),
            )
            self.arrow(423, 105, 423, 90)
            self.arrow(423, 90, 249, 90)
            self.arrow(249, 90, 249, 75)
            self.arrow(322, 44, 352, 44)
            self.arrow(176, 44, 157, 44)
            self.arrow(157, 44, 157, 93)
            self.arrow(157, 93, 249, 93)
            self.arrow(249, 93, 249, 105)
        elif self.kind == "network":
            self.box(0, 56, 90, 68, "Input", ("B x F", "F = 28"))
            self.box(
                119, 56, 132, 68, "Shared trunk", ("128 / 128 / 128", "ReLU features")
            )
            self.box(281, 100, 124, 61, "Value head", ("64 / 32 -> 1", "V(s)"))
            self.box(281, 17, 124, 61, "Advantage head", ("64 / 32 -> J", "A(s,*)"))
            self.arrow(90, 90, 119, 90)
            self.arrow(251, 109, 281, 130)
            self.arrow(251, 70, 281, 48)
            canvas.setFont("Guide-Bold", 10)
            canvas.setFillColor(NAVY)
            canvas.drawString(419, 100, "Q(s,*)")
            canvas.setFont("Guide", 8.4)
            canvas.drawString(419, 83, "V + A")
            canvas.drawString(419, 70, "- mean(A)")
            canvas.drawString(419, 53, "B x J")
            self.arrow(405, 130, 438, 112)
            self.arrow(405, 48, 438, 38)
        elif self.kind == "reward":
            self.box(
                0,
                63,
                151,
                65,
                "Business objective",
                ("-wc * kg / C0 + wq * QoS", "Checkpoint selection"),
            )
            self.box(
                174,
                63,
                151,
                65,
                "Reference centering",
                ("Fixed per-job offsets", "Same fixed-case ranking"),
            )
            self.box(
                348,
                63,
                WIDTH - 348,
                65,
                "Potential difference",
                ("gamma * Phi(next) - Phi(now)", "Terminal Phi = 0"),
            )
            self.arrow(151, 96, 174, 96)
            self.arrow(325, 96, 348, 96)
            canvas.setFillColor(NAVY)
            canvas.setFont("Guide-Bold", 10)
            canvas.drawCentredString(
                WIDTH / 2,
                34,
                "Actual replay reward = centered preference utility + shared shaping",
            )
            canvas.setFont("Guide", 8.5)
            canvas.drawCentredString(
                WIDTH / 2,
                15,
                "Resource / service masks constrain actions separately; shaped reward is not kg saved.",
            )
        else:
            left, span = 85, WIDTH - 107
            for y, label in [(102, "VC0 GPU0"), (64, "VC0 GPU1")]:
                canvas.setFillColor(INK)
                canvas.setFont("Guide-Bold", 9)
                canvas.drawString(0, y + 8, label)
                canvas.setStrokeColor(BORDER)
                canvas.line(left, y, left + span, y)
            for y, start, end, label, color in [
                (102, 0, 120, "Job 1", TEAL),
                (102, 120, 180, "Job 3", NAVY),
                (64, 0, 60, "Job 2", colors.HexColor("#739AA0")),
                (64, 60, 120, "Job 3", NAVY),
            ]:
                x = left + span * start / 180
                width = span * (end - start) / 180
                canvas.setFillColor(color)
                canvas.roundRect(x, y + 1, width - 1, 23, 3, fill=1, stroke=0)
                canvas.setFillColor(colors.white)
                canvas.setFont("Guide-Bold", 8.5)
                canvas.drawCentredString(x + width / 2, y + 9, label)
            canvas.setFillColor(MUTED)
            canvas.setFont("Guide", 8.5)
            for value in (0, 60, 120, 180):
                canvas.drawCentredString(
                    left + span * value / 180, 46, str(value) + " s"
                )
            canvas.drawString(
                0,
                22,
                "All arrive at 0. Job 3 starts in parts; last start = 120 s, runtime = 60 s, QoS = 1/3.",
            )
            canvas.drawString(
                0,
                8,
                "Teaching case: service guard and shaping disabled; this is not the production legal route.",
            )


class Handbook(BaseDocTemplate):
    def __init__(self, path):
        super().__init__(
            str(path),
            pagesize=A4,
            leftMargin=MARGIN,
            rightMargin=MARGIN,
            topMargin=50,
            bottomMargin=47,
            title="Sustainable Data Center Scheduling - Independent Developer Study Guide",
            author="Project documentation",
            subject="Bottom-up codebase study, contracts, worked examples, tests and future plans",
        )
        frame = Frame(
            MARGIN,
            47,
            WIDTH,
            PAGE_HEIGHT - 97,
            leftPadding=0,
            rightPadding=0,
            topPadding=0,
            bottomPadding=0,
        )
        self.addPageTemplates(PageTemplate(id="main", frames=[frame], onPage=self.page))
        self.bookmark_count = 0

    def page(self, canvas, document):
        canvas.saveState()
        if document.page > 1:
            canvas.setFillColor(MUTED)
            canvas.setFont("Guide", 8)
            canvas.drawString(
                MARGIN, PAGE_HEIGHT - 30, "SUSTAINABLE DATA CENTER SCHEDULING"
            )
            canvas.drawRightString(
                PAGE_WIDTH - MARGIN, PAGE_HEIGHT - 30, "Independent study guide | v4"
            )
            canvas.setStrokeColor(BORDER)
            canvas.line(MARGIN, PAGE_HEIGHT - 36, PAGE_WIDTH - MARGIN, PAGE_HEIGHT - 36)
        canvas.setStrokeColor(BORDER)
        canvas.line(MARGIN, 35, PAGE_WIDTH - MARGIN, 35)
        canvas.setFont("Guide", 8)
        canvas.setFillColor(MUTED)
        canvas.drawString(
            MARGIN,
            23,
            "Code snapshot: 29 October 2026 | Not a verified physical-emissions claim",
        )
        canvas.drawRightString(PAGE_WIDTH - MARGIN, 23, str(document.page))
        canvas.restoreState()

    def afterFlowable(self, flowable):
        if isinstance(flowable, Paragraph) and hasattr(flowable, "heading_level"):
            title = flowable.getPlainText()
            key = flowable.bookmark_key
            self.canv.bookmarkPage(key)
            self.canv.addOutlineEntry(
                title, key, level=flowable.heading_level, closed=True
            )
            if flowable.heading_level == 0:
                self.notify("TOCEntry", (0, title, self.page, key))


def wrap_code(text, limit=91):
    """Wrap code only at display boundaries; examples remain readable and labeled."""
    lines = []
    for line in normalize(text).expandtabs(4).splitlines():
        # Font widths, rather than character counts, prevent clipped long paths.
        while pdfmetrics.stringWidth(line, "Guide-Mono", 7.9) > WIDTH - 21:
            cut = min(limit, len(line))
            while (
                cut > 20
                and pdfmetrics.stringWidth(line[:cut], "Guide-Mono", 7.9) > WIDTH - 21
            ):
                cut -= 1
            boundary = line.rfind(" ", 10, cut)
            if boundary > 25:
                cut = boundary
            lines.append(line[:cut] + " \\")
            line = "    " + line[cut:].lstrip()
        lines.append(line)
    return "\n".join(lines)


def table_flowable(lines):
    rows = []
    for line in lines:
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if all(re.fullmatch(r":?-+:?", cell or " ") for cell in cells):
            continue
        rows.append(cells)
    columns = len(rows[0])
    if any(len(row) != columns for row in rows):
        raise ValueError("Table with inconsistent column count: " + repr(rows[:2]))
    if columns == 2:
        widths = [WIDTH * 0.34, WIDTH * 0.66]
    elif columns == 3:
        widths = [WIDTH * 0.22, WIDTH * 0.37, WIDTH * 0.41]
    elif columns == 4:
        widths = [WIDTH * 0.12, WIDTH * 0.50, WIDTH * 0.19, WIDTH * 0.19]
    else:
        widths = [WIDTH / columns] * columns
    content = [
        [
            Paragraph(
                inline(cell), styles["GuideTableHead" if index == 0 else "GuideTable"]
            )
            for cell in row
        ]
        for index, row in enumerate(rows)
    ]
    result = Table(content, colWidths=widths, repeatRows=1, hAlign="LEFT")
    result.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                (
                    "ROWBACKGROUNDS",
                    (0, 1),
                    (-1, -1),
                    [colors.white, colors.HexColor("#F5F8FA")],
                ),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 7),
                ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                ("LINEBELOW", (0, 0), (-1, 0), 0.6, TEAL),
                ("LINEBELOW", (0, 1), (-1, -1), 0.25, BORDER),
            ]
        )
    )
    return [result, Spacer(1, 10)]


def parse_markdown(text, first_heading=False):
    """Keep original paragraph/code order and add stable bookmarked headings."""
    lines = normalize(text).splitlines()
    story = []
    index = 0
    heading_index = 0
    while index < len(lines):
        line = lines[index].strip()
        if not line:
            index += 1
            continue
        if line.startswith("```"):
            code = []
            index += 1
            while index < len(lines) and not lines[index].strip().startswith("```"):
                code.append(lines[index])
                index += 1
            story.append(Preformatted(wrap_code("\n".join(code)), styles["GuideCode"]))
            index += 1
            continue
        if line.startswith("|"):
            table_lines = []
            while index < len(lines) and lines[index].strip().startswith("|"):
                table_lines.append(lines[index])
                index += 1
            story.extend(table_flowable(table_lines))
            continue
        match = re.match(r"^(#{1,3}) (.+)", line)
        if match:
            level = len(match.group(1))
            if level == 1 and (story or not first_heading):
                story.append(PageBreak())
            # Heading filenames should be as legible as the surrounding title,
            # not shrunk to the body-code font size.
            heading_text = re.sub(r"`([^`]+)`", r"\1", match.group(2))
            heading = Paragraph(inline(heading_text), styles[f"GuideH{level}"])
            heading_index += 1
            if level <= 2:
                heading.heading_level = level - 1
                heading.bookmark_key = (
                    f"heading-{heading_index}-{sha256(line.encode()).hexdigest()[:10]}"
                )
            story.append(heading)
            index += 1
            continue
        if line.startswith("[[FIGURE:"):
            story.append(KeepTogether([Diagram(line[9:-2]), Spacer(1, 9)]))
            index += 1
            continue
        paragraph = []
        quoted = line.startswith(">")
        while index < len(lines) and lines[index].strip():
            if paragraph and re.match(
                r"^(#{1,3} |```|\||\[\[FIGURE:)", lines[index].strip()
            ):
                break
            value = lines[index].strip()
            if quoted:
                value = value.removeprefix(">").strip()
            paragraph.append(value)
            index += 1
        value = " ".join(paragraph)
        if re.match(r"^\d+\. ", value) and len(paragraph) > 1:
            # Numbered steps appear on distinct authored lines; preserve them.
            value = "<br/>".join(inline(piece) for piece in paragraph)
        else:
            value = inline(value)
        paragraph_style = "GuideQuote" if quoted else "GuideBody"
        if paragraph[0].startswith("`test_"):
            # The appendix is an index, not body prose; compact names prevent
            # a final single test spilling onto an otherwise empty page.
            paragraph_style = "GuideSmall"
        story.append(Paragraph(value, styles[paragraph_style]))
    return story


def definitions(path):
    """Return source definitions without importing or executing the project."""
    source = path.read_text()
    tree = ast.parse(source)
    results = []

    def visit(nodes, prefix=""):
        for node in nodes:
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                qualified = prefix + node.name
                if isinstance(node, ast.ClassDef):
                    signature = "class " + qualified
                    visit_prefix = qualified + "."
                else:
                    signature = qualified + "(" + ast.unparse(node.args) + ")"
                    if node.returns is not None:
                        signature += " -> " + ast.unparse(node.returns)
                    visit_prefix = qualified + "."
                results.append(
                    (
                        node.lineno,
                        node.end_lineno,
                        signature,
                        ast.get_docstring(node) or "",
                    )
                )
                visit(node.body, visit_prefix)

    visit(tree.body)
    return sorted(results)


def appendices():
    """Embed exact schemas, contracts, tests, config, and hashes for offline use."""
    reference = (ROOT / "docs/code_guide.md").read_text()
    schema = reference[
        reference.index("## 3. Source fields") : reference.index("## 10. Focused tests")
    ]
    number = 0

    def schema_heading(match):
        nonlocal number
        number += 1
        return "## A." + str(number) + " " + match.group(1)

    schema = re.sub(r"^## \d+\. (.+)$", schema_heading, schema, flags=re.MULTILINE)
    chunks = [
        "# Appendix A. Exact schema and configuration reference\n\n",
        "Reproduced from the current project's code guide for self-contained offline use. "
        "These are stored fields and metric contracts, not all policy observations. "
        "The preceding chapters explain their behavior and limitations.\n\n",
        schema,
        "# Appendix B. Complete source-definition atlas\n\n",
        "Every class/function/method in the nine maintained runtime/entry-point modules "
        "is listed below, with exact signature, source line span, and its own contract "
        "docstring. Nested helpers are included. Line numbers identify this snapshot, "
        "not future edited files. Docstrings state intent; the worked chapters and tests "
        "supply the qualifications.\n\n",
    ]
    paths = [
        "src/data.py",
        "src/model.py",
        "src/rewards.py",
        "src/environment.py",
        "src/evaluate.py",
        "src/train.py",
        "train.py",
        "eda.py",
        "src/__init__.py",
    ]
    counts = {}
    for name in paths:
        found = definitions(ROOT / name)
        counts[name] = len(found)
        chunks.append("## " + name + "\n\n")
        for start, end, signature, docstring in found:
            chunks.append(
                "### " + signature.split("(")[0] + f" - lines {start}-{end}\n\n"
            )
            chunks.append("```python\n" + signature + "\n```\n\n")
            if docstring:
                # Keep schema-like indentation as a compact readable contract.
                paragraphs = re.split(r"\n\s*\n", docstring)
                for paragraph in paragraphs:
                    chunks.append(
                        " ".join(part.strip() for part in paragraph.splitlines())
                        + "\n\n"
                    )
            else:
                chunks.append(
                    "No separate docstring; read its containing module chapter and source body.\n\n"
                )
    chunks += [
        "# Appendix C. Executable test index\n\n",
        "Use `-k` with a distinctive part of a test name. Parameterized examples "
        "can create multiple collected tests per listed definition. All names below "
        "were extracted from this snapshot rather than guessed.\n\n",
    ]
    tests = {}
    for path in sorted((ROOT / "tests").glob("*.py")):
        found = [
            item
            for item in definitions(path)
            if item[2].startswith("test_") and "." not in item[2].split("(")[0]
        ]
        tests[str(path.relative_to(ROOT))] = len(found)
        if not found:
            continue
        chunks.append("## " + str(path.relative_to(ROOT)) + "\n\n")
        for start, end, signature, docstring in found:
            name = signature.split("(")[0]
            chunks.append(f"`{name}` (lines {start}-{end}).\n\n")
            if docstring:
                chunks.append(" ".join(docstring.split()) + "\n\n")
    chunks += [
        "# Appendix D. Exact current settings and fingerprint manifest\n\n",
        "This is the current root configuration, not necessarily the profiled/frozen "
        "configuration of an old run. In particular, batch size can be replaced by "
        "CPU profiling. No training was launched for this document.\n\n",
        "```json\n" + (ROOT / "config.json").read_text().strip() + "\n```\n\n",
        "## Snapshot identity\n\n",
    ]
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    chunks.append(
        "Last committed Git revision: `" + commit + "`. "
        "The working tree also contains earlier Makefile/README/requirements changes; "
        "the hashes below, not the commit alone, identify the inspected bytes.\n\n"
    )
    hashes = {}
    for name in paths + [
        "config.json",
        "requirements.txt",
        "Makefile",
        "pyproject.toml",
    ]:
        digest = sha256((ROOT / name).read_bytes()).hexdigest()
        hashes[name] = digest
        chunks.append("### " + name + "\n\n```text\nSHA256 " + digest + "\n```\n\n")
    chunks += [
        "## Verification record\n\n",
        "For this guide: `make check` completed with 16 Python files unchanged by "
        "format checking, configured lint checks passed, and 100 tests passed "
        "with 14 third-party deprecation warnings in 10.48 seconds. A three-job "
        "branch-accounting example was executed separately and matches Chapter 6. "
        "No raw-table re-audit, production training, model selection, or June evaluation "
        "was started for this document. Historical evidence is labeled in the text.\n\n",
        "## What to update after a change\n\n",
        "Update the authored guide, regenerate schemas/signatures/hashes against the "
        "new source, rerun focused/full checks, and re-render the PDF. Do not reuse "
        "this snapshot's test counts or percentages as if they were fresh evidence. "
        "Keep existing run identities and frozen artifacts unchanged.\n\n",
    ]
    metadata = dict(
        commit=commit,
        definition_counts=counts,
        test_function_counts=tests,
        source_sha256=hashes,
        generated_utc=datetime.now(timezone.utc).isoformat(),
    )
    return "".join(chunks), metadata


def cover():
    title_style = ParagraphStyle(
        "CoverTitle",
        parent=styles["GuideH1"],
        fontSize=33,
        leading=39,
        spaceAfter=20,
    )
    subtitle_style = ParagraphStyle(
        "CoverSubtitle",
        parent=styles["GuideBody"],
        fontSize=18,
        leading=25,
        textColor=TEAL,
        spaceAfter=24,
    )
    return [
        Spacer(1, 56),
        Paragraph("Sustainable<br/>Data Center<br/>Scheduling", title_style),
        Paragraph("Your independent developer's<br/>study guide", subtitle_style),
        Paragraph(
            "BOTTOM-UP CODE READING  /  WORKED EXAMPLES<br/>SAFE EDITS  /  TESTS  /  NEXT-STAGE PLANS",
            styles["GuideBody"],
        ),
        Spacer(1, 25),
        Paragraph(
            "A self-contained handbook for understanding the current simulator, "
            "reward system, D3QN learners, experiment pipeline, and the proposed "
            "Streamlit inspector - without depending on a live AI conversation.",
            styles["GuideBody"],
        ),
        Spacer(1, 20),
        Paragraph(
            "SNAPSHOT: 29 OCTOBER 2026<br/>PROTOCOL: paper-vc-v4<br/>STATUS: "
            "Current correctness checks pass; useful real-workload gains are not yet established.",
            styles["GuideQuote"],
        ),
        Spacer(1, 15),
        Paragraph(
            "Important: recorded runtime is an oracle assumption. Job power and carbon "
            "attribution remain provisional. The Streamlit interface is an implementation "
            "plan, not an existing feature. No production training was started for this guide.",
            styles["GuideSmall"],
        ),
        PageBreak(),
    ]


def main():
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    TEMP.mkdir(parents=True, exist_ok=True)
    original = (ROOT / "docs/study_guide.md").read_text()
    # The book has its own cover; skip the Markdown document title/subtitle.
    start = original.index("Code snapshot:")
    chapter_start = original.index("# 1. Start here")
    introduction = original[start:chapter_start]
    heading_end = original.index("\n", chapter_start)
    # Incorporate the short preface into Chapter 1 instead of wasting a page.
    body = (
        original[chapter_start:heading_end]
        + "\n\n"
        + introduction
        + original[heading_end:]
    )
    extra, metadata = appendices()
    compiled = body + "\n\n" + extra
    story = cover()
    story.append(Paragraph("Contents", styles["GuideH1"]))
    story.append(
        Paragraph(
            "Chapter bookmarks and the contents entries are clickable. "
            "Read Chapters 1-2 first; use the appendices as offline references.",
            styles["GuideBody"],
        )
    )
    toc = TableOfContents()
    toc.levelStyles = [
        ParagraphStyle(
            "ContentsEntry",
            fontName="Guide",
            fontSize=9.4,
            leading=13,
            leftIndent=0,
            firstLineIndent=0,
            rightIndent=25,
            spaceBefore=3.5,
            textColor=INK,
        )
    ]
    story.append(toc)
    story.append(PageBreak())
    story.extend(parse_markdown(compiled, first_heading=True))
    doc = Handbook(OUTPUT)
    doc.multiBuild(story)
    metadata.update(
        authored_word_count=len(original.split()),
        compiled_word_count=len(compiled.split()),
        output=str(OUTPUT.relative_to(ROOT)),
        pdf_sha256=sha256(OUTPUT.read_bytes()).hexdigest(),
    )
    (TEMP / "build_manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
