"""Draw the exact routes on a common clock and tabulate their components."""
from pathlib import Path
import sys

import p1
import p2
from check_routes import solve


def draw(executable):
    labels = ["1 / 5", "1 / 10", "2 / 10 A", "2 / 10 B", "2 / 20 A", "2 / 20 B"]
    rows, bars = [], []
    for problem in (p1, p2):
        for factory in (problem.get_small_instance, problem.get_large_instance):
            data = factory()
            for line in solve(executable, data)[1:]:
                dep, length, *route = map(int, line.split())
                y = -len(rows)
                label = labels[len(rows)]
                bars.append(rf"\node[anchor=east] at (0,{y+.25}) {{{label}}};")
                t, prev, travel, work = dep, 0, 0, 0
                def segment(stop, color):
                    if stop > t:
                        bars.append(rf"\fill[{color}] ({t-420},{y}) rectangle ({stop-420},{y+.5});")
                for j in route + [0]:
                    move = data.T[prev][j]
                    segment(t+move, "gray!60")
                    travel += move
                    t += move
                    if j == 0:
                        break
                    start = max(t, data.S[j-1])
                    segment(start, "orange!80")
                    t = start
                    d = data.d[j-1]
                    segment(t+d, "teal!75!black")
                    bars.append(rf"\node[white] at ({t-420+d/2},{y+.25}) {{{j}}};")
                    work += d
                    t += d
                    prev = j
                visits = ", ".join(map(str, route))
                hours = p2.minutes_to_hhmm(dep)+"--"+p2.minutes_to_hhmm(t)
                rows.append(f"{label} & {visits} & {hours} & {work} & {travel} & "
                            f"{length-work-travel} & {length} "+r"\\")
    for name, lines in [("shifts", rows), ("bars", bars)]:
        Path("report", name+".tex").write_text("\n".join(lines)+"\n")


if __name__ == "__main__":
    draw(sys.argv[1])
