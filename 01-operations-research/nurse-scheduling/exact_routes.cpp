// Exact one- and two-route benchmark with variable depot departure.
#include <algorithm>
#include <array>
#include <iostream>
#include <limits>
#include <vector>

struct Label {
    int last, earliest, length, latest;
    std::array<unsigned char, 20> visits{};
    bool dominates(const Label& other) const {
        return last == other.last && earliest <= other.earliest &&
               length <= other.length && latest >= other.latest;
    }
};

int main() {
    int n, nurses, open, close;
    if (!(std::cin >> n >> nurses >> open >> close) || n < 1 || n > 20 ||
        (nurses != 1 && nurses != 2)) return 1;
    int duration[21], start[21], finish[21], travel[21][21];
    for (int i=1; i<=n; ++i) std::cin >> duration[i] >> start[i] >> finish[i];
    for (int i=0; i<=n; ++i)
        for (int j=0; j<=n; ++j)
            if (!(std::cin >> travel[i][j])) return 1;
    const int all = (1<<n)-1, inf = std::numeric_limits<int>::max()/4;
    std::vector<std::vector<Label>> states(all+1);
    std::vector<int> cost(all+1, inf);
    std::vector<Label> route(all+1);
    states[0].push_back({0, open, 0, close});
    for (int mask=0; mask<=all; ++mask) {
        const int size = __builtin_popcount(mask);
        for (auto const& s: states[mask]) {
            const int back = travel[s.last][0];
            const int dep = std::min(s.latest, close-back-s.length);
            const int shift = std::max(s.earliest-dep, s.length)+back;
            if (dep >= open && dep+shift <= close && shift < cost[mask]) {
                cost[mask] = shift;
                route[mask] = s;
                route[mask].latest = dep;
            }
            for (int todo=all^mask; todo; todo &= todo-1) {
                const int j = __builtin_ctz(todo)+1;
                const int step = travel[s.last][j]+duration[j];
                Label t{j, std::max(s.earliest+step, start[j]+duration[j]),
                        s.length+step, std::min(s.latest, finish[j]-s.length-step)};
                if (t.earliest > finish[j] || t.latest < open || t.earliest > close) continue;
                auto& dest = states[mask | (1<<(j-1))];
                if (std::any_of(dest.begin(), dest.end(),
                                [&](const Label& u){return u.dominates(t);})) continue;
                dest.erase(std::remove_if(dest.begin(), dest.end(),
                                          [&](const Label& u){return t.dominates(u);}), dest.end());
                t.visits = s.visits;
                t.visits[size] = j;
                dest.push_back(t);
            }
        }
        std::vector<Label>().swap(states[mask]);
    }
    int best = cost[all], first = all;
    if (nurses == 2)
        for (int mask=1; mask<=all; mask+=2)
            if (cost[mask]+cost[all^mask] < best) {
                best = cost[mask]+cost[all^mask];
                first = mask;
            }
    if (best == inf) return 2;
    std::cout << best << '\n';
    auto print = [&](int mask) {
        std::cout << route[mask].latest << " " << cost[mask];
        for (int j: route[mask].visits) if (j) std::cout << " " << j;
        std::cout << '\n';
    };
    print(first);
    if (nurses == 2) print(all^first);
}
