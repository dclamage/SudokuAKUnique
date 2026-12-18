"""Independently count anti-knight Disjoint Groups solutions with row one fixed."""

from itertools import permutations


def templates():
    # One digit occupies one column per row. Its first column identifies it.
    choices = [[] for _ in range(9)]
    for p in permutations(range(9)):
        if len({(r // 3, c // 3) for r, c in enumerate(p)}) != 9:
            continue
        if len({(r % 3, c % 3) for r, c in enumerate(p)}) != 9:
            continue
        if any(abs(p[i] - p[i - d]) == 3 - d
               for d in (1, 2) for i in range(d, 9)):
            continue
        choices[p[0]].append(sum(1 << (9 * r + c) for r, c in enumerate(p)))
    return choices


def count(choices):
    if not choices:
        return 1
    # Pick the most constrained digit and retain only nonoverlapping placements.
    choices.sort(key=len)
    total = 0
    for mask in choices[0]:
        remaining = [[m for m in group if not m & mask] for group in choices[1:]]
        total += count(remaining)
    return total


if __name__ == "__main__":
    print(count(templates()))
