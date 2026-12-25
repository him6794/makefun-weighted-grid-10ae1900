import heapq
import os

# Weighted-grid route: minimum-cost 4-directional path from (0,0) to
# (R-1,C-1), inclusive of both endpoints. A* with the admissible,
# consistent heuristic h = Manhattan distance * 1 (every cell costs >= 1),
# so the first pop of the target is optimal. Heap entries carry (r, c) to
# skip divmod, and tie-break on larger g (deeper) at equal f to reach the
# target sooner. Flat arrays + heapq only.


def solve_one(costs, rows, cols):
    target = rows * cols - 1
    dist = [1 << 62] * (rows * cols)
    start_cost = costs[0]
    dist[0] = start_cost
    # heap entries: (f = g + h, -g, flat_index, r, c)
    heap = [(start_cost + rows - 1 + cols - 1, -start_cost, 0, 0, 0, start_cost)]
    heappush = heapq.heappush
    heappop = heapq.heappop
    while heap:
        _, _, idx, r, c, g = heappop(heap)
        if g != dist[idx]:
            continue
        if idx == target:
            return g
        # A stale entry can only appear after a strictly better g was
        # already recorded; dist[idx] is that best g, so neighbours relax
        # from it. The tuple's own g is redundant: dist is authoritative.
        if r > 0:
            nidx = idx - cols
            ng = g + costs[nidx]
            if ng < dist[nidx]:
                dist[nidx] = ng
                heappush(heap, (ng + (rows - r) + (cols - 1 - c), -ng, nidx, r - 1, c, ng))
        if r + 1 < rows:
            nidx = idx + cols
            ng = g + costs[nidx]
            if ng < dist[nidx]:
                dist[nidx] = ng
                heappush(heap, (ng + (rows - 2 - r) + (cols - 1 - c), -ng, nidx, r + 1, c, ng))
        if c > 0:
            nidx = idx - 1
            ng = g + costs[nidx]
            if ng < dist[nidx]:
                dist[nidx] = ng
                heappush(heap, (ng + (rows - 1 - r) + (cols - c), -ng, nidx, r, c - 1, ng))
        if c + 1 < cols:
            nidx = idx + 1
            ng = g + costs[nidx]
            if ng < dist[nidx]:
                dist[nidx] = ng
                heappush(heap, (ng + (rows - 1 - r) + (cols - 2 - c), -ng, nidx, r, c + 1, ng))
    return -1


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    name = None
    for fn in os.listdir(in_dir):
        if fn.endswith(".in"):
            name = fn
            break
    if name is None:
        return
    with open(os.path.join(in_dir, name), "rb") as f:
        tokens = f.read().split()
    pos = 0
    t = int(tokens[pos])
    pos += 1
    out_lines = []
    for _ in range(t):
        rows = int(tokens[pos])
        cols = int(tokens[pos + 1])
        pos += 2
        n = rows * cols
        costs = list(map(int, tokens[pos:pos + n]))
        pos += n
        out_lines.append(str(solve_one(costs, rows, cols)))
    os.makedirs(out_dir, exist_ok=True)
    out_id = name[:-3] if name.endswith(".in") else name
    with open(os.path.join(out_dir, out_id + ".out"), "w") as f:
        f.write("\n".join(out_lines) + "\n")


if __name__ == "__main__":
    main()
