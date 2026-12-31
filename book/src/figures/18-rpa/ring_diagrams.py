"""The diagrams of direct RPA, for the book and the user guide.

Five drawings: the parts of a diagram, the second-order diagrams, the ring series, the
screened interaction and the ring-amplitude equation. Drawn by hand-placed coordinates;
nothing is computed, so no ferric build is needed.

Writes diagram_*.svg next to this file and the copies the user guide shows. Run:
  python book/src/figures/18-rpa/ring_diagrams.py
"""
# SPDX-License-Identifier: MIT OR Apache-2.0

from math import cos, hypot, pi, sin
from pathlib import Path

HERE = Path(__file__).resolve().parent
GUIDE = HERE.parents[3] / "site" / "src" / "methods" / "figures"

ELECTRON, HOLE, INK, SOFT = "#1f6fb4", "#c4501b", "#222222", "#5c5c5c"


class Canvas:
    """SVG elements on a white card, readable on light and dark pages alike."""

    def __init__(self, width, height, title):
        self.width, self.height, self.title = width, height, title
        self.parts = []

    def text(self, x, y, s, size=16, color=INK, anchor="middle", style=""):
        self.parts.append(
            f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{color}" text-anchor="{anchor}"{style}>{s}</text>'
        )

    def symbol(self, x, y, s, size=17, color=INK):
        self.text(x, y, s, size, color, style=' font-style="italic"')

    def line(self, p, q, bulge, color, at=0.5):
        """A propagator from p to q, bent sideways by `bulge`, its arrow at the fraction `at`."""
        dx, dy = q[0] - p[0], q[1] - p[1]
        length = hypot(dx, dy)
        nx, ny = dy / length, -dx / length
        cx, cy = (p[0] + q[0]) / 2 + 2 * bulge * nx, (p[1] + q[1]) / 2 + 2 * bulge * ny
        self.parts.append(
            f'<path d="M{p[0]:.1f} {p[1]:.1f} Q{cx:.1f} {cy:.1f} {q[0]:.1f} {q[1]:.1f}" fill="none" '
            f'stroke="{color}" stroke-width="2.4"/>'
        )
        side = 4 * at * (1 - at) * bulge
        mx, my = p[0] + at * dx + side * nx, p[1] + at * dy + side * ny
        ux, uy = dx / length, dy / length
        tip = (mx + 7 * ux, my + 7 * uy)
        a = (mx - 5 * ux + 5.5 * nx, my - 5 * uy + 5.5 * ny)
        b = (mx - 5 * ux - 5.5 * nx, my - 5 * uy - 5.5 * ny)
        points = " ".join(f"{x:.1f},{y:.1f}" for x, y in (tip, a, b))
        self.parts.append(f'<polygon points="{points}" fill="{color}"/>')

    def straight(self, p, q, dash="7 5", width=2.4):
        dashes = f' stroke-dasharray="{dash}"' if dash else ""
        self.parts.append(
            f'<line x1="{p[0]:.1f}" y1="{p[1]:.1f}" x2="{q[0]:.1f}" y2="{q[1]:.1f}" stroke="{INK}" '
            f'stroke-width="{width}"{dashes}/>'
        )

    def dots(self, *points):
        for x, y in points:
            self.parts.append(
                f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.6" fill="{INK}"/>'
            )

    def interaction(self, p, q):
        self.straight(p, q)
        self.dots(p, q)

    def amplitude(self, p, q):
        self.straight(p, q, dash="", width=6)

    def wavy(self, p, q, waves=5):
        step = (q[0] - p[0]) / (2 * waves)
        d = f"M{p[0]:.1f} {p[1]:.1f}" + "".join(
            f" q{step / 2:.2f} {-13 if k % 2 == 0 else 13} {step:.2f} 0"
            for k in range(2 * waves)
        )
        self.parts.append(
            f'<path d="{d}" fill="none" stroke="{INK}" stroke-width="2.4"/>'
        )
        self.dots(p, q)

    def bubble(self, p, q, bulge=17):
        """An electron line from p to q and a hole line back."""
        self.line(p, q, bulge, ELECTRON)
        self.line(q, p, bulge, HOLE)

    def open_pair(self, p, spread=24, rise=62):
        """An electron line leaving p upward and a hole line arriving from above."""
        self.line(p, (p[0] - spread, p[1] - rise), 0, ELECTRON)
        self.line((p[0] + spread, p[1] - rise), p, 0, HOLE)

    def svg(self):
        head = (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.width} {self.height}" '
            f'width="{self.width}" height="{self.height}" role="img" font-family="Georgia, \'Times New Roman\', serif">'
        )
        card = (
            f'<rect width="{self.width}" height="{self.height}" rx="8" fill="#ffffff"/>'
        )
        return "\n".join(
            [head, f"<title>{self.title}</title>", card, *self.parts, "</svg>", ""]
        )


def parts():
    c = Canvas(720, 170, "The parts of an RPA diagram")
    c.line((70, 110), (70, 30), 0, ELECTRON)
    c.symbol(90, 76, "a", color=ELECTRON)
    c.text(70, 140, "electron in an", 14, SOFT)
    c.text(70, 157, "empty orbital", 14, SOFT)
    c.line((215, 30), (215, 110), 0, HOLE)
    c.symbol(235, 76, "i", color=HOLE)
    c.text(215, 140, "hole in an", 14, SOFT)
    c.text(215, 157, "occupied orbital", 14, SOFT)
    c.interaction((320, 70), (430, 70))
    c.symbol(375, 56, "v")
    c.text(375, 140, "one Coulomb", 14, SOFT)
    c.text(375, 157, "interaction", 14, SOFT)
    c.bubble((585, 112), (585, 28), 22)
    c.dots((585, 112), (585, 28))
    c.symbol(549, 76, "a", color=ELECTRON)
    c.symbol(622, 76, "i", color=HOLE)
    c.text(585, 140, "bubble: a pair is", 14, SOFT)
    c.text(585, 157, "created, then destroyed", 14, SOFT)
    return c


def second_order():
    c = Canvas(720, 215, "The two second-order diagrams: direct ring and exchange")
    low, high = 145, 45
    for x, (hole, electron) in ((140, "ia"), (250, "jb")):
        c.bubble((x, low), (x, high), 20)
        c.symbol(x - 32, 100, electron, color=ELECTRON)
        c.symbol(x + 32, 100, hole, color=HOLE)
    c.interaction((140, low), (250, low))
    c.interaction((140, high), (250, high))
    c.text(195, 180, "direct: two closed loops, a ring")
    c.text(195, 202, "kept by RPA", 14, SOFT)
    left, right = 470, 580
    c.line((left, low), (left, high), 14, ELECTRON)
    c.line((right, low), (right, high), -14, ELECTRON)
    c.line((right, high), (left, low), 0, HOLE, at=0.72)
    c.line((left, high), (right, low), 0, HOLE, at=0.72)
    c.symbol(left + 46, low - 13, "i", color=HOLE)
    c.symbol(right - 46, low - 13, "j", color=HOLE)
    c.interaction((left, low), (right, low))
    c.interaction((left, high), (right, high))
    c.symbol(left - 28, 100, "a", color=ELECTRON)
    c.symbol(right + 28, 100, "b", color=ELECTRON)
    c.text(525, 180, "exchange: one closed loop")
    c.text(525, 202, "in MP2, not in direct RPA", 14, SOFT)
    return c


def ring(c, center, radius, n):
    """`n` bubbles on a circle, neighbours joined by interactions."""
    half = {2: 0.62, 3: 0.40, 4: 0.30}[n]

    def at(angle):
        return (center[0] + radius * cos(angle), center[1] + radius * sin(angle))

    for k in range(n):
        mid = 2 * pi * k / n + (pi if n == 2 else -pi / 2)
        c.interaction(at(mid + half), at(mid + 2 * pi / n - half))
        c.bubble(at(mid - half), at(mid + half), 13)


def ring_series():
    c = Canvas(720, 240, "The ring series: two, three, four and more bubbles")
    c.symbol(48, 112, "E", 24)
    c.text(74, 112, "=", 22)
    for x, radius, n, sign, label in (
        (150, 50, 2, "", "−½ tr Π²"),
        (330, 58, 3, "+", "+⅓ tr Π³"),
        (530, 64, 4, "+", "−¼ tr Π⁴"),
    ):
        if sign:
            c.text(x - 92, 112, sign, 22)
        ring(c, (x, 106), radius, n)
        c.text(x, 212, label, 18)
    c.text(664, 112, "+  …", 22)
    c.text(150, 233, "direct MP2", 14, SOFT)
    c.text(430, 233, "screening: absent from MP2", 14, SOFT)
    return c


def screened():
    c = Canvas(760, 130, "The screened interaction as a chain of bubbles")
    y = 60
    c.wavy((24, y), (94, y))
    c.symbol(59, 105, "W")
    c.text(116, y + 6, "=", 22)
    c.interaction((138, y), (198, y))
    c.symbol(168, 105, "v")
    c.text(222, y + 6, "+", 22)
    c.interaction((246, y), (296, y))
    c.bubble((296, y), (356, y), 17)
    c.interaction((356, y), (406, y))
    c.symbol(326, 105, "v χ₀ v")
    c.text(430, y + 6, "+", 22)
    c.interaction((454, y), (492, y))
    c.bubble((492, y), (548, y), 17)
    c.interaction((548, y), (586, y))
    c.bubble((586, y), (642, y), 17)
    c.interaction((642, y), (680, y))
    c.symbol(567, 105, "v χ₀ v χ₀ v")
    c.text(718, y + 6, "+  …", 22)
    return c


def amplitudes():
    c = Canvas(900, 215, "The ring-amplitude equation")
    low, mid = 150, 88
    c.text(28, 112, "−Δ ×", 17)
    c.open_pair((72, low), 18)
    c.open_pair((132, low), 18)
    c.amplitude((72, low), (132, low))
    c.symbol(102, 190, "T")
    c.text(172, 112, "=", 22)
    c.open_pair((216, low), 18)
    c.open_pair((276, low), 18)
    c.interaction((216, low), (276, low))
    c.symbol(246, 190, "K")
    c.text(316, 112, "+", 22)
    c.open_pair((358, mid), 18)
    c.interaction((358, mid), (412, mid))
    c.bubble((412, low), (412, mid), 13)
    c.amplitude((412, low), (466, low))
    c.open_pair((466, low), 18, 124)
    c.symbol(412, 190, "K T")
    c.text(506, 112, "+", 22)
    c.open_pair((546, low), 18, 124)
    c.amplitude((546, low), (600, low))
    c.bubble((600, low), (600, mid), 13)
    c.interaction((600, mid), (654, mid))
    c.open_pair((654, mid), 18)
    c.symbol(600, 190, "T K")
    c.text(694, 112, "+", 22)
    c.open_pair((728, low), 14, 124)
    c.amplitude((728, low), (772, low))
    c.bubble((772, low), (772, mid), 13)
    c.interaction((772, mid), (822, mid))
    c.bubble((822, low), (822, mid), 13)
    c.amplitude((822, low), (866, low))
    c.open_pair((866, low), 14, 124)
    c.symbol(797, 190, "T K T")
    return c


FIGURES = {
    "diagram_parts": parts,
    "diagram_second_order": second_order,
    "diagram_ring_series": ring_series,
    "diagram_screened": screened,
    "diagram_amplitudes": amplitudes,
}
# The amplitude equation is in the book only.
IN_GUIDE = [
    "diagram_parts",
    "diagram_second_order",
    "diagram_ring_series",
    "diagram_screened",
]


def files():
    """Every file this script writes, with its text."""
    drawn = {name: draw().svg() for name, draw in FIGURES.items()}
    out = {HERE / f"{name}.svg": text for name, text in drawn.items()}
    out |= {GUIDE / f"{name}.svg": drawn[name] for name in IN_GUIDE}
    return out


def main() -> None:
    GUIDE.mkdir(exist_ok=True)
    for path, text in files().items():
        path.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
