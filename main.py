"""Sliding 15-puzzle: fewest moves per board, exact search.

Method: bucket A* (buckets by f = g + h, deepest node first inside a
bucket) guided by additive disjoint pattern databases. Two partitions of
the 15 tiles into three groups of five are used; the bound for a board is
the larger of the two partition sums. Each group table holds, for every
placement of its five tiles, the fewest moves of those tiles that bring
them home (blank position marginalized out, Manhattan distance of the
group subtracted), precomputed offline and stored deflated in tables.txt.
The bound never overshoots the true number of moves, and the search only
stops when the solved board is taken from the lowest bucket, so every
answer is proven minimal by the search itself.
"""

import base64
import os
import zlib

# Two partitions of the tiles into groups of five. The first partition was
# found by local search over tile swaps (maximizing the mean bound over
# sample boards); the second is a block partition. Together they bound
# much better than either alone.
PARTS = (
    ((1, 2, 3, 4, 8), (5, 6, 9, 10, 13), (7, 11, 12, 14, 15)),
    ((1, 2, 5, 6, 9), (3, 4, 7, 8, 12), (10, 11, 13, 14, 15)),
)

# Neighbours of each cell: (neighbour cell, nibble shift, info index base).
NBR = []
for _p in range(16):
    _r, _c = divmod(_p, 4)
    _ns = []
    if _r > 0:
        _ns.append(_p - 4)
    if _r < 3:
        _ns.append(_p + 4)
    if _c > 0:
        _ns.append(_p - 1)
    if _c < 3:
        _ns.append(_p + 1)
    NBR.append(tuple((nb, 4 * nb, _p * 16 + nb) for nb in _ns))
NBR = tuple(NBR)

# MD[tile][cell]: Manhattan distance from cell to the tile's home cell.
MD = [[0] * 16 for _ in range(16)]
for _t in range(1, 16):
    _home = _t - 1
    for _p in range(16):
        MD[_t][_p] = abs(_p // 4 - _home // 4) + abs(_p % 4 - _home % 4)


def load_tables():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tables.txt")
    with open(path, "rb") as fh:
        lines = fh.read().split()
    tables = [zlib.decompress(base64.b64decode(line)) for line in lines]
    return (tuple(tables[0:3]), tuple(tables[3:6]))


TABLES = load_tables()

# Tile -> (group index, nibble shift inside the group pack) per partition.
TG = []
for _part in PARTS:
    _m = [None] * 16
    for _gi, _grp in enumerate(_part):
        for _slot, _t in enumerate(_grp):
            _m[_t] = (_gi, 4 * _slot)
    TG.append(_m)

# INFO[tile * 256 + blank * 16 + neighbour] describes sliding `tile` from
# the neighbour cell into the blank:
#   (pack offset, pack delta, table) for partition 0,
#   (pack offset, pack delta, table) for partition 1,
#   Manhattan delta of the tile, board XOR mask.
# A group pack holds the five tile positions in 20 bits (4 bits each);
# three group packs of a partition sit side by side in one integer.
INFO = [None] * (16 * 256)
for _tile in range(1, 16):
    for _blank in range(16):
        for _nb, _sh_nb, _base in NBR[_blank]:
            _fields = []
            for _pi in range(2):
                _gi, _sh = TG[_pi][_tile]
                _fields += [20 * _gi, (_blank ^ _nb) << _sh, TABLES[_pi][_gi]]
            _fields.append(MD[_tile][_blank] - MD[_tile][_nb])
            _fields.append((_tile << (4 * _blank)) | (_tile << _sh_nb))
            INFO[_tile * 256 + _base] = tuple(_fields)

# Search buckets, allocated once and reused for every board of the file.
# buckets[f * 128 + g] is a stack of nodes; hi[f] is the largest g with a
# nonempty stack in bucket f (deepest first). Nodes are tuples:
# (board, blank, g, sum0, sum1, packs0, packs1, previous blank), where
# board packs the 16 cells in 4 bits each and sum0/sum1 are the two
# partition bounds.
BUCKETS = [[] for _ in range(160 * 128)]
HI = [-1] * 160
MAXG = [-1] * 160


def solve(tiles):
    info = INFO
    buckets = BUCKETS
    hi = HI
    maxg = MAXG
    nbr = NBR
    touched = []
    pos = [0] * 16
    board = 0
    for i, t in enumerate(tiles):
        board |= t << (4 * i)
        pos[t] = i
    blank = pos[0]
    packs = [0, 0]
    sums = [0, 0]
    for pi in range(2):
        tg = TG[pi]
        p = 0
        for t in range(1, 16):
            gi, sh = tg[t]
            p |= pos[t] << (20 * gi + sh)
        packs[pi] = p
        s = 0
        for gi in range(3):
            pack = (p >> (20 * gi)) & 0xFFFFF
            s += TABLES[pi][gi][pack]
            for t in PARTS[pi][gi]:
                s += MD[t][pos[t]]
        sums[pi] = s
    s0, s1 = sums
    h = s0 if s0 > s1 else s1
    if h == 0:
        return 0
    buckets[h << 7].append((board, blank, 0, s0, s1, packs[0], packs[1], -1))
    hi[h] = 0
    maxg[h] = 0
    touched.append(h)
    seen = {board: 0}
    seen_get = seen.get
    f = h
    result = None
    while result is None:
        while hi[f] < 0:
            f += 1
        while hi[f] >= 0 and not buckets[(f << 7) + hi[f]]:
            hi[f] -= 1
        if hi[f] < 0:
            f += 1
            continue
        node = buckets[(f << 7) + hi[f]].pop()
        board = node[0]
        blank = node[1]
        g = node[2]
        if seen_get(board, 99) < g:
            continue
        s0 = node[3]
        s1 = node[4]
        if s0 == 0 and s1 == 0:
            result = g
            break
        g1 = g + 1
        pa0 = node[5]
        pa1 = node[6]
        prev = node[7]
        for nb, sh_nb, base in nbr[blank]:
            if nb == prev:
                continue
            tile = (board >> sh_nb) & 15
            inf = info[(tile << 8) + base]
            nboard = board ^ inf[7]
            if seen_get(nboard, 99) <= g1:
                continue
            seen[nboard] = g1
            off0, delta0, t0, off1, delta1, t1, mdd, _ = inf
            oldp = (pa0 >> off0) & 0xFFFFF
            ns0 = s0 + mdd + t0[oldp ^ delta0] - t0[oldp]
            oldp = (pa1 >> off1) & 0xFFFFF
            ns1 = s1 + mdd + t1[oldp ^ delta1] - t1[oldp]
            nf = g1 + (ns0 if ns0 > ns1 else ns1)
            if nf < f:
                f = nf
            buckets[(nf << 7) + g1].append(
                (nboard, nb, g1, ns0, ns1,
                 pa0 ^ (delta0 << off0), pa1 ^ (delta1 << off1), blank))
            if g1 > hi[nf]:
                hi[nf] = g1
            if g1 > maxg[nf]:
                if maxg[nf] < 0:
                    touched.append(nf)
                maxg[nf] = g1
    for tf in touched:
        hi[tf] = -1
        base = tf << 7
        for gg in range(maxg[tf] + 1):
            lst = buckets[base + gg]
            if lst:
                lst.clear()
        maxg[tf] = -1
    return result


def main():
    indir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    outdir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = None
    for entry in os.listdir(indir):
        if entry.endswith(".in"):
            name = entry
            break
    with open(os.path.join(indir, name), "rb") as fh:
        nums = list(map(int, fh.read().split()))
    answers = []
    for i in range(0, len(nums), 16):
        answers.append(str(solve(nums[i:i + 16])))
    out_name = name[:-3] + ".out"
    with open(os.path.join(outdir, out_name), "w") as fh:
        fh.write("\n".join(answers) + "\n")


if __name__ == "__main__":
    main()
