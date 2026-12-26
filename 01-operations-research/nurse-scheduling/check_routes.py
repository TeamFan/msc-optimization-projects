"""Feed the four course instances to the exact solver and replay each visit."""
import subprocess
import sys

import p1
import p2


def solve(executable, data):
    nurses = getattr(data, "N", 1)
    lines = [(data.P, nurses, data.L, data.A), *zip(data.d, data.S, data.F), *data.T]
    payload = "".join(" ".join(map(str, line))+"\n" for line in lines)
    out = subprocess.check_output([executable], text=True, input=payload).splitlines()
    seen, total = [], 0
    assert len(out) == nurses + 1
    for line in out[1:]:
        dep, length, *route = map(int, line.split())
        t, prev = dep, 0
        assert dep >= data.L
        for j in route:
            t = max(t+data.T[prev][j], data.S[j-1])+data.d[j-1]
            assert t <= data.F[j-1]
            seen.append(j)
            prev = j
        t += data.T[prev][0]
        assert t <= data.A and t-dep == length
        total += length
    assert sorted(seen) == list(range(1, data.P+1)) and total == int(out[0])
    print(data.name, *out, sep="\n", flush=True)
    return out


if __name__ == "__main__":
    for problem in (p1, p2):
        for instance in (problem.get_small_instance, problem.get_large_instance):
            solve(sys.argv[1], instance())
