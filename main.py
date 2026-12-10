"""Exact 0/1 knapsack solver (Python 3.13, standard library only).

Reads the single batch file in /input, writes one optimal total value per
case to /output/<id>.out. Per case it picks the cheapest exact method:

  * everything fits            -> sum of values
  * n <= 30, DP products large -> meet in the middle
  * n * W smallest              -> dense DP over capacities
  * n * total value smallest    -> dense DP over values
  * otherwise (should not happen under the stated bounds) -> Pareto frontier
"""

import os
from bisect import bisect_right
from itertools import accumulate

INF = 1 << 62


def cap_dp(items, W):
    """Max value for weight <= w, dense array; list-comprehension update."""
    dp = [0] * (W + 1)
    for wt, val in items:
        dp[wt:] = [a if a >= b + val else b + val
                   for a, b in zip(dp[wt:], dp)]
    return dp[W]


def val_dp(items, W, total_v):
    """Min weight for exact value v, dense array; answer via suffix minima."""
    dp = [INF] * (total_v + 1)
    dp[0] = 0
    for wt, val in items:
        dp[val:] = [a if a <= b + wt else b + wt
                    for a, b in zip(dp[val:], dp)]
    # suff[v] = min weight to reach value >= v; non-decreasing in v.
    suff = list(accumulate(dp[::-1], min))[::-1]
    return bisect_right(suff, W) - 1


def _subsets(items, W):
    out = [(0, 0)]
    for wt, val in items:
        out += [(w + wt, v + val) for w, v in out if w + wt <= W]
    return out


def mitm(items, W):
    h = len(items) // 2
    left = _subsets(items[:h], W)
    right = _subsets(items[h:], W)
    right.sort()
    rw = [w for w, _ in right]
    rb = []
    best = -1
    for _, v in right:
        if v > best:
            best = v
        rb.append(best)
    ans = 0
    for w, v in left:
        i = bisect_right(rw, W - w) - 1
        if i >= 0:
            t = v + rb[i]
            if t > ans:
                ans = t
    return ans


def pareto(items, W):
    """Nondominated (weight, value) frontier; exact fallback.

    Sorted by (weight, -value) so that among equal weights only the
    largest value survives the strictly-increasing-value prune; without
    the -value key the frontier can keep one pair per item per weight
    and blow up (seen: 20000 items, W=60, frontier exploding).
    """
    frontier = [(0, 0)]
    for wt, val in items:
        cand = frontier + [(w + wt, v + val) for w, v in frontier
                           if w + wt <= W]
        cand.sort(key=lambda p: (p[0], -p[1]))
        pruned = []
        best = -1
        for w, v in cand:
            if v > best:
                pruned.append((w, v))
                best = v
        frontier = pruned
    return frontier[-1][1]


def solve_case(items, W):
    n = len(items)
    if n == 0:
        return 0
    total_w = 0
    total_v = 0
    for w, v in items:
        total_w += w
        total_v += v
    if total_w <= W:
        return total_v
    cap_cost = n * W
    val_cost = n * total_v
    if n <= 30 and min(cap_cost, val_cost) > 50000:
        return mitm(items, W)
    if cap_cost <= val_cost:
        if cap_cost > 2000000:
            return pareto(items, W)
        return cap_dp(items, W)
    if val_cost > 2000000:
        return pareto(items, W)
    return val_dp(items, W, total_v)


def main():
    # The harness mounts the batch at /input and expects answers at
    # /output; under the local process driver the same mounts arrive as
    # host directories named by these variables (house convention).
    in_dir = os.environ.get('MAKEFUN_INPUT_DIR', '/input')
    out_dir = os.environ.get('MAKEFUN_OUTPUT_DIR', '/output')
    names = [f for f in os.listdir(in_dir) if f.endswith('.in')]
    name = names[0]
    with open(in_dir + '/' + name, 'rb') as fh:
        nums = list(map(int, fh.read().split()))
    t = nums[0]
    i = 1
    out = []
    for _ in range(t):
        n = nums[i]
        W = nums[i + 1]
        i += 2
        items = []
        for _ in range(n):
            w = nums[i]
            v = nums[i + 1]
            i += 2
            if w <= W and v > 0:
                items.append((w, v))
        out.append(str(solve_case(items, W)))
    os.makedirs(out_dir, exist_ok=True)
    with open(out_dir + '/' + name[:-3] + '.out', 'wb') as fh:
        fh.write(('\n'.join(out) + '\n').encode())


if __name__ == '__main__':
    main()
