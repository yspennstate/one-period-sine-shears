"""Values of s(A) for Figure 1, and the TikZ file that draws them.

The inner average over V has the closed form of the circle average lemma,
so each value is a one dimensional integral. Writes fig.tex.
"""
import io

import numpy as np

N = 3000
CU = np.cos(np.pi * (np.arange(N) + 0.5) / N)


def mean_log(A, phi):
    x, y = np.cos(phi), np.sin(phi)
    p = x + A * CU * y
    z = y + 1j * p
    d = A * p
    root = np.sqrt(z * z - d * d)
    r = np.maximum(np.abs(z + root), np.abs(z - root)) / 2
    return float(np.mean(np.log(r)))


def s_of(A):
    grid = np.linspace(0, np.pi, 121)
    grid = np.concatenate([grid, [np.arctan(1 / A), np.pi - np.arctan(1 / A)]])
    vals = [mean_log(A, t) for t in grid]
    best = float(grid[int(np.argmin(vals))])
    step = np.pi / 120
    for _ in range(5):
        local = np.linspace(best - step, best + step, 21)
        vals = [mean_log(A, t) for t in local]
        best = float(local[int(np.argmin(vals))])
        step /= 8
    return mean_log(A, best)


XMIN, XMAX, YMIN, YMAX = np.log10(0.2), np.log10(40), -6.5, 1.0
W, H = 11.0, 6.6


def pt(A, v):
    return (W * (np.log10(A) - XMIN) / (XMAX - XMIN), H * (np.log10(v) - YMIN) / (YMAX - YMIN))


def path(style, As, f):
    pts = [pt(A, f(A)) for A in As if f(A) > 0 and 10 ** YMIN <= f(A) <= 10 ** YMAX]
    return "\\draw[%s] %s;\n" % (style, " -- ".join("(%.3f,%.3f)" % q for q in pts))


def main():
    As = np.logspace(XMIN, XMAX, 40)
    s = {float(A): s_of(float(A)) for A in As}
    low1 = lambda A: (A * A / 4) ** 2 / (128 * (1 + A * A / 4) ** 3)
    low2 = lambda A: np.log(A / 4) + np.log(1 + 1 / np.sqrt(1 + A * A))
    up = lambda A: np.log(A / 4) + 4 / A
    for A, v in s.items():
        assert low1(A) <= v <= up(A) and low2(A) <= v, (A, v)
    dense = np.logspace(XMIN, XMAX, 600)
    out = ["\\begin{tikzpicture}[line width=0.6pt]\n"]
    out.append("\\draw (0,0) rectangle (%.1f,%.1f);\n" % (W, H))
    for A, name in [(0.2, "0.2"), (0.5, "0.5"), (1, "1"), (2, "2"), (5, "5"), (10, "10"), (20, "20"), (40, "40")]:
        X = W * (np.log10(A) - XMIN) / (XMAX - XMIN)
        out.append("\\draw (%.3f,0) -- (%.3f,0.1) (%.3f,0) node[below] {$%s$};\n" % (X, X, X, name))
    for k in range(-6, 2):
        Y = H * (k - YMIN) / (YMAX - YMIN)
        out.append("\\draw (0,%.3f) -- (0.1,%.3f) (0,%.3f) node[left] {$10^{%d}$};\n" % (Y, Y, Y, k))
    out.append("\\node[below] at (%.2f,-0.55) {amplitude $A$};\n" % (W / 2))
    out.append(path("line width=1.4pt", list(s), lambda A: s[A]))
    out.append(path("dashed", [A for A in dense if A >= 1], up))
    out.append(path("dash pattern=on 5pt off 2pt on 1pt off 2pt", [A for A in dense if A > 3.07], low2))
    out.append(path("densely dotted,line width=1pt", dense, low1))
    x0, y0 = 4.3, 1.75
    for i, (style, label) in enumerate([
            ("line width=1.4pt", "$s(A)$, computed"),
            ("dashed", "$\\log(A/4)+4/A$"),
            ("dash pattern=on 5pt off 2pt on 1pt off 2pt", "$\\log(A/4)+\\log(1+1/\\sqrt{1+A^2})$"),
            ("densely dotted,line width=1pt", "$H^2/(128m^3)$")]):
        y = y0 - 0.5 * i
        out.append("\\draw[%s] (%.2f,%.2f) -- (%.2f,%.2f) node[right] {%s};\n" % (style, x0, y, x0 + 0.8, y, label))
    out.append("\\end{tikzpicture}\n")
    io.open("fig.tex", "w", encoding="utf-8", newline="\n").write("".join(out))
    for A in (0.2, 1.0, 3.0, 8.0, 40.0):
        print(A, s_of(A), 5 * A ** 4 / 64 - 9 * A ** 6 / 256, low1(A), low2(A), up(A))


if __name__ == "__main__":
    main()
