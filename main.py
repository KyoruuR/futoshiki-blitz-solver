"""Futoshiki solver: bitmask domains, queue-driven propagation
(singleton peer elimination, inequality bound trimming, hidden singles
via row/column candidate counts), MRV branching."""
import os
import sys

_cache = {}


def _tables(n):
    t = _cache.get(n)
    if t is not None:
        return t
    nn = n * n
    stride = n + 1
    peers = []
    rows = []
    cols = []
    for r in range(n):
        rows.append(tuple(r * n + c for c in range(n)))
    for c in range(n):
        cols.append(tuple(r * n + c for r in range(n)))
    for r in range(n):
        for c in range(n):
            peers.append(tuple(
                [r * n + cc for cc in range(n) if cc != c] +
                [rr * n + c for rr in range(n) if rr != r]))
    full = (1 << (n + 1)) - 2  # bits 1..n
    # low[m]: values < m ; high[m]: values > m
    low = [((1 << m) - 2) & full for m in range(n + 2)]
    high = [full & ~((1 << (m + 1)) - 2) for m in range(n + 2)]
    # per cell: (row cells, col cells, row count base, col count base)
    cell_info = [(rows[i // n], cols[i % n], (i // n) * stride, (i % n) * stride)
                 for i in range(nn)]
    t = (peers, full, low, high, cell_info)
    _cache[n] = t
    return t


def solve(n, givens, ineqs):
    peers, full, low, high, cell_info = _tables(n)
    nn = n * n
    stride = n + 1
    # lt[i]: cells that must be greater than i; gt[i]: cells smaller than i
    lt = [[] for _ in range(nn)]
    gt = [[] for _ in range(nn)]
    for a, b in ineqs:
        lt[a].append(b)
        gt[b].append(a)
    degree = [len(lt[i]) + len(gt[i]) for i in range(nn)]

    def enqueue(queue, inq, i):
        if not inq[i]:
            inq[i] = 1
            queue.append(i)

    def after_removal(dom, rc, cc, queue, inq, i, bit, v):
        """Value v (bit) just left dom[i]: update counts, fire hidden
        singles. Return False on contradiction."""
        row_cells, col_cells, rbase, cbase = cell_info[i]
        k = rbase + v
        cnt = rc[k] - 1
        rc[k] = cnt
        if cnt == 0:
            return False
        if cnt == 1:
            for j in row_cells:
                if dom[j] & bit:
                    if dom[j] != bit and not shrink(dom, rc, cc, queue, inq, j, bit):
                        return False
                    break
        k = cbase + v
        cnt = cc[k] - 1
        cc[k] = cnt
        if cnt == 0:
            return False
        if cnt == 1:
            for j in col_cells:
                if dom[j] & bit:
                    if dom[j] != bit and not shrink(dom, rc, cc, queue, inq, j, bit):
                        return False
                    break
        return True

    def shrink(dom, rc, cc, queue, inq, i, newd):
        """dom[i] &= newd. Return False on contradiction."""
        old = dom[i]
        newd &= old
        if newd == old:
            return True
        if newd == 0:
            return False
        dom[i] = newd
        enqueue(queue, inq, i)
        removed = old & ~newd
        while removed:
            bit = removed & -removed
            removed ^= bit
            if not after_removal(dom, rc, cc, queue, inq, i, bit,
                                 bit.bit_length() - 1):
                return False
        return True

    def remove_bit(dom, rc, cc, queue, inq, i, bit, v):
        """Remove single value v from dom[i] (known present)."""
        newd = dom[i] & ~bit
        if newd == 0:
            return False
        dom[i] = newd
        enqueue(queue, inq, i)
        return after_removal(dom, rc, cc, queue, inq, i, bit, v)

    def propagate(dom, rc, cc, queue, inq):
        while queue:
            i = queue.pop()
            inq[i] = 0
            d = dom[i]
            if d & (d - 1) == 0:  # singleton: eliminate from peers
                v = d.bit_length() - 1
                for p in peers[i]:
                    if dom[p] & d:
                        if not remove_bit(dom, rc, cc, queue, inq, p, d, v):
                            return False
            for b in lt[i]:  # i < b
                lim = low[dom[b].bit_length() - 1]
                if dom[i] & ~lim:
                    if not shrink(dom, rc, cc, queue, inq, i, lim):
                        return False
                di = dom[i]
                lim = high[(di & -di).bit_length() - 1]
                if dom[b] & ~lim:
                    if not shrink(dom, rc, cc, queue, inq, b, lim):
                        return False
            for a in gt[i]:  # a < i
                lim = high[(dom[a] & -dom[a]).bit_length() - 1]
                if dom[i] & ~lim:
                    if not shrink(dom, rc, cc, queue, inq, i, lim):
                        return False
                lim = low[dom[i].bit_length() - 1]
                if dom[a] & ~lim:
                    if not shrink(dom, rc, cc, queue, inq, a, lim):
                        return False
        return True

    def search(dom, rc, cc):
        # pick open cell: fewest candidates, tie-break highest degree
        best = -1
        best_key = 1000
        for i in range(nn):
            d = dom[i]
            if d & (d - 1):
                key = d.bit_count() * 16 - min(degree[i], 15)
                if key < best_key:
                    best_key = key
                    best = i
        if best < 0:
            return dom
        d = dom[best]
        while d:
            bit = d & -d
            d ^= bit
            dom2 = dom[:]
            rc2 = rc[:]
            cc2 = cc[:]
            queue = []
            inq = bytearray(nn)
            if shrink(dom2, rc2, cc2, queue, inq, best, bit) and \
                    propagate(dom2, rc2, cc2, queue, inq):
                res = search(dom2, rc2, cc2)
                if res is not None:
                    return res
        return None

    dom = [full] * nn
    rc = [n] * (n * stride)
    cc = [n] * (n * stride)
    queue = list(range(nn))
    inq = bytearray(b"\x01") * nn
    for i, v in enumerate(givens):
        if v:
            if not shrink(dom, rc, cc, queue, inq, i, 1 << v):
                return None
    if not propagate(dom, rc, cc, queue, inq):
        return None
    res = search(dom, rc, cc)
    if res is None:
        return None
    return [d.bit_length() - 1 for d in res]


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    data = None
    out_path = None
    try:
        names = [f for f in os.listdir(in_dir) if f.endswith(".in")]
    except OSError:
        names = []
    if names:
        name = sorted(names)[0]
        with open(os.path.join(in_dir, name), "rb") as fh:
            data = fh.read()
        out_path = os.path.join(out_dir, name[:-3] + ".out")
    else:
        data = sys.stdin.buffer.read()
    nums = list(map(int, data.split()))
    pos = 0
    t = nums[pos]
    pos += 1
    out_lines = []
    for _ in range(t):
        n = nums[pos]
        k = nums[pos + 1]
        pos += 2
        givens = nums[pos:pos + n * n]
        pos += n * n
        ineqs = []
        for _ in range(k):
            r1, c1, r2, c2 = nums[pos:pos + 4]
            pos += 4
            ineqs.append((r1 * n + c1, r2 * n + c2))
        sol = solve(n, givens, ineqs)
        for r in range(n):
            out_lines.append(" ".join(map(str, sol[r * n:(r + 1) * n])))
    text = "\n".join(out_lines) + "\n"
    if out_path is not None:
        os.makedirs(out_dir, exist_ok=True)
        with open(out_path, "w") as fh:
            fh.write(text)
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
