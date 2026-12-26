"""Capacitated charging through slots with zero incremental plant emissions."""
from collections import deque

import numpy as np
import smart_charging as sc


def allocate(ev, base, scale, ctx):
    # Flow is measured in simulated kW per slot. Each source arc fixes the
    # sum of an EV's power entries and each sink arc caps aggregate power.
    hydro, bio, nuclear = (ctx["cumulative_capacity_until"](name)
                           for name in ("Hydro pump.", "Bioenergy", "Nuclear"))
    free = np.where(base < hydro, hydro-base, np.where(base >= bio, np.maximum(nuclear-base, 0), 0))
    n = len(ev)
    source, sink = n+len(base), n+len(base)+1
    graph = [[] for _ in range(sink+1)]
    def edge(u, v, capacity):
        f = [v, float(capacity), len(graph[v])]
        graph[u].append(f)
        graph[v].append([u, 0., len(graph[u])-1])
        return f

    links = {}
    for i, row in enumerate(ev):
        edge(source, i, float(row["energy_need (kWh)"])/sc.SLOT_HOURS)
        for t in sc._available_slots(row["time_slot_arr"], row["time_slot_dep"]):
            links[i, t-1] = edge(i, n+t-1, sc.EV_MAX_POWER_KW)
    for t, mw in enumerate(free):
        edge(n+t, sink, mw*1000/scale)

    def augment(u, limit):
        if u == sink:
            return limit
        while ptr[u] < len(graph[u]):
            e = graph[u][ptr[u]]
            v, cap, rev = e
            if cap > 1e-10 and level[v] == level[u]+1:
                amount = augment(v, min(limit, cap))
                if amount > 1e-10:
                    e[1] -= amount
                    graph[v][rev][1] += amount
                    return amount
            ptr[u] += 1
        return 0.

    while True:
        level = [-1]*len(graph)
        level[source] = 0
        queue = deque([source])
        while queue:
            u = queue.popleft()
            for v, cap, _ in graph[u]:
                if cap > 1e-10 and level[v] < 0:
                    level[v] = level[u]+1
                    queue.append(v)
        if level[sink] < 0:
            break
        ptr = [0]*len(graph)
        while augment(source, float("inf")) > 1e-10:
            pass
    x = np.zeros((n, len(base)))
    for key, e in links.items():
        x[key] = sc.EV_MAX_POWER_KW-e[1]
    return x, sum(e[1] for e in graph[source])*sc.SLOT_HOURS*scale/1000
