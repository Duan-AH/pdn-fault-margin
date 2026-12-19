"""OpenROAD resistor networks, local metal/via stamps and sparse port responses."""

import csv
import json
import re
from collections import Counter
import numpy as np
from scipy import sparse
from scipy.sparse import tril
from scipy.sparse.linalg import splu
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull, QhullError
from scipy.linalg import cho_factor, cho_solve, eigh


def electrical(line):
    kind = line[:1]
    if kind == b"R":
        _, a, b, r = line.split()
        return kind, min(a, b), max(a, b), r
    if kind in (b"I", b"V"):
        _, a, b, dc, v = line.split()
        assert dc == b"DC"
        return kind, a, b, v


def read(path):
    return Counter(
        k for line in path.read_bytes().splitlines() if (k := electrical(line)) is not None
    )


def encode(c):
    return [[*[v.decode() for v in k], count] for k, count in sorted(c.items())]


def decode(x):
    return Counter({tuple(v.encode() for v in row[:-1]): row[-1] for row in x})


def layers(tech_file):
    data = tech_file.read_text()
    result = {}
    for layer in ("metal4", "via3", "via4"):
        block = re.search(r"(?ms)^LAYER " + layer + r"\s*$(.*?)^END " + layer + r"\s*$", data)[1]
        result[layer] = float(re.search(r"RESISTANCE\s+(?:RPERSQ\s+)?([\d.]+)", block)[1])
    return result


def point(name):
    m = re.fullmatch(rb"(?:ITerm)?Node_metal(\d+)_(-?\d+)_(-?\d+)", name)
    assert m, name
    return tuple(map(int, m.groups()))


def rectangle(r):
    return tuple(int(r[k]) for k in ("xl", "yl", "xh", "yh"))


def add_res(c, a, b, r):
    c[b"R", min(a, b), max(a, b), b"R=" + f"{r:.15e}".encode()] += 1


def m4node(x, y):
    return f"Node_metal4_{x}_{y}".encode()


def m4(k):
    return b"_metal4_" in k[1] or b"_metal4_" in k[2]


class Layout:
    def __init__(self, root):
        self.raw = read(root / "patch_base/pdn.sp")
        self.metal = Counter({k: v for k, v in self.raw.items() if m4(k)})
        with (root / "pg_shapes.tsv").open() as f:
            self.shapes = [r for r in csv.DictReader(f, delimiter="\t") if r["net"] == "VDD"]
        with (root / "selection.tsv").open() as f:
            self.sites = {
                r["id"]: r for r in csv.DictReader(f, delimiter="\t") if r["id"] != "base"
            }
        self.rules = {}
        defs = (root / "base.def").read_text().split("END VIAS")[0]
        self.faces = {}
        for r in self.shapes:
            if r["type"] != "via" or r["layer"] not in ("metal3", "metal4"):
                continue
            layer = int(r["layer"][-1])
            x, y = map(int, r["center"].split())
            self.faces[layer, x, y] = r["name"]
            if r["name"] not in self.rules:
                line = re.search(r"(?m)^\s*- " + re.escape(r["name"]) + r" +(.*);", defs)[1]

                def pair(key):
                    return tuple(map(int, re.search(key + r"\s+(\d+)\s+(\d+)", line).groups()))

                self.rules[r["name"]] = (pair("CUTSIZE"), pair("CUTSPACING"), pair("ROWCOL"))
        data = json.loads((root / "template_deltas.json").read_text())
        self.changes = {s: (decode(d["add"]), decode(d["remove"])) for s, d in data.items()}
        if list(self.sites) != list(self.changes):
            raise ValueError("Inconsistent site catalog")
        self.tech = layers(root / "tech.lef")

    def cuts(self, layout, port):
        layer, x, y = point(port)
        bottom = min(layer, 4)
        master = layout.get((bottom, x, y))
        if master is None:
            raise ValueError(f"Missing original via {bottom} {x} {y}")
        (cw, ch), (gx, gy), (nr, nc) = self.rules[master]
        boxes = []
        for row in range(nr):
            for col in range(nc):
                cx = x + (col - (nc - 1) / 2) * (cw + gx)
                cy = y + (row - (nr - 1) / 2) * (ch + gy)
                boxes.append((cx - cw / 2, cy - ch / 2, cx + cw / 2, cy + ch / 2))
        return boxes, self.tech[f"via{bottom}"]

    def components(self, site):
        choice = self.sites[site]
        x, y, nx = (int(choice[k]) for k in ("old_x", "old_y", "new_x"))
        plus, minus = self.changes[site]
        new = self.metal.copy()
        new.subtract({k: v for k, v in minus.items() if m4(k)})
        new.update({k: v for k, v in plus.items() if m4(k)})
        new = +new
        lo_x, hi_x = sorted((x, nx))
        rails = [
            rectangle(r)
            for r in self.shapes
            if r["type"] == "metal"
            and r["layer"] == "metal4"
            and int(r["xl"]) < x < int(r["xh"])
            and int(r["yl"]) <= y <= int(r["yh"])
        ]
        assert len(rails) == 1
        rail = rails[0]
        stub = (lo_x - 480, y - 1400, hi_x + 480, y + 1400)
        layout = self.faces.copy()
        layout[4, nx, y] = choice["name4"]
        via_boxes = []
        for l, xx, yy in layout:
            if xx in (x, nx) and abs(yy - y) < 40000:
                via_boxes.extend(
                    self.cuts(layout, f"Node_metal{3 if l == 3 else 5}_{xx}_{yy}".encode())[0]
                )
        candidates = []
        for k in self.metal.keys() & new.keys():
            if not (k[1].startswith(b"Node_metal4_") and k[2].startswith(b"Node_metal4_")):
                continue
            _, a, b = point(k[1])
            _, s, t = point(k[2])
            if a != x or s != x:
                continue
            cut = (b + t) // 2
            if abs(cut - y) < 4000:
                continue
            if any(r[1] - 500 <= cut <= r[3] + 500 for r in via_boxes):
                continue
            candidates.append((cut, k))

        def choose(direction):
            possible = [v for v in candidates if (v[0] - y) * direction > 0]
            if not possible:
                return (rail[1] if direction == -1 else rail[3]), None
            return min(possible, key=lambda v: abs(v[0] - y))

        (low, e0), (high, e1) = choose(-1), choose(1)
        assert rail[1] <= low < stub[1] < stub[3] < high <= rail[3]
        bounds = (rail[0], low, rail[2], high)
        ends = [m4node(x, low), m4node(x, high)]

        def capture(network):
            drop = Counter()
            clips = Counter()
            contacts = set()
            for k, v in network.items():
                _, a, b, res = k
                if k in (e0, e1):
                    h = low if k == e0 else high
                    outer = (
                        min((a, b), key=lambda n: point(n)[2])
                        if k == e0
                        else max((a, b), key=lambda n: point(n)[2])
                    )
                    span = abs(point(a)[2] - point(b)[2])
                    add_res(
                        clips, outer, m4node(x, h), float(res[2:]) * abs(point(outer)[2] - h) / span
                    )
                    drop[k] = v
                    continue
                ap, bp = point(a), point(b)

                def contained(p):
                    return p[0] == 4 and lo_x - 480 <= p[1] <= hi_x + 480 and low <= p[2] <= high

                ai, bi = contained(ap), contained(bp)
                if not (ai or bi):
                    continue
                drop[k] = v
                if ap[0] == bp[0] == 4:
                    assert ai and bi, (site, k)
                else:
                    p = b if ai else a
                    assert point(p)[0] in (3, 5)
                    contacts.add(p)
            ports = ends + sorted(contacts)
            pads = [self.cuts(layout, n) for n in ports[2:]]
            return drop, clips, ports, pads

        before = capture(self.metal)
        after = capture(new)
        assert before[1] == after[1] and set(before[2]) < set(after[2])
        assert len(after[2]) - len(before[2]) == 1
        top_changes = Counter({k: v for k, v in plus.items() if not m4(k)})
        top_changes.subtract({k: v for k, v in minus.items() if not m4(k)})
        return bounds, stub, before, after, top_changes


# Match conductor modes at the edges of the M4 spur and integrate the via footprints.
def contact_integrals(x0, x1, width, indices):
    k = np.asarray(indices) * np.pi / width
    norm = np.where(k == 0, 1.0, np.sqrt(2.0)) / np.sqrt(width)

    def cosine_integral(k):
        return (x1 - x0) * np.cos(0.5 * (x1 + x0) * k) * np.sinc(0.5 * (x1 - x0) * k / np.pi)

    single = norm * cosine_integral(k)
    both = (
        0.5
        * norm[:, None]
        * norm[None, :]
        * (cosine_integral(k[:, None] - k) + cosine_integral(k[:, None] + k))
    )
    return single, both


def modal(bounds, pads, sheet, order):
    xl, yl, xh, yh = bounds
    width = xh - xl
    # All input coordinates share one length unit, which cancels in a DC sheet.
    # When every contact is mirror symmetric, odd transverse modes have zero forcing.
    reflected = all(
        sorted(rects) == sorted([(xl + xh - c, b, xl + xh - a, d) for a, b, c, d in rects])
        for rects, _ in pads
    )
    indices = np.arange(order) * (2 if reflected else 1)
    levels = sorted({yl, yh} | {v for rects, _ in pads for _, b, _, d in rects for v in (b, d)})
    params = []
    for j, (rects, res) in enumerate(pads):
        for a, b, c, d in rects:
            single, both = contact_integrals(a - xl, c - xl, width, indices)
            kappa = 1.0 / (res * (c - a) * (d - b))
            params.append((j, b, d, kappa * (c - a), sheet * kappa * single, sheet * kappa * both))
    node_count = len(levels) * order
    n = len(pads)
    total = node_count + n
    K = np.zeros((total, total))
    electrodes = np.arange(node_count, total)
    cache = {}
    for i, (lo, hi) in enumerate(zip(levels, levels[1:])):
        length = hi - lo
        active = tuple(q for q, p in enumerate(params) if p[1] <= lo and hi <= p[2])
        signature = (length, active)
        if signature not in cache:
            mass = np.diag((indices * np.pi / width) ** 2)
            B = np.zeros((order, n))
            g = np.zeros(n)
            for q in active:
                j, _, _, w, source, term = params[q]
                mass += term
                B[:, j] += source
                g[j] += w
            lam, U = eigh(mass)
            assert min(lam) >= -1.0e-12
            k = np.sqrt(np.maximum(lam, 0))
            positive = k * length > 1.0e-5
            z = k[positive] * length
            e = np.exp(-z)
            diag = np.full(order, 1.0 / length)
            off = -diag.copy()
            J = np.full(order, length / 2)
            C = np.full(order, length**3 / 12)
            diag[positive] = k[positive] / np.tanh(z)
            off[positive] = -2 * k[positive] * e / (-np.expm1(-2 * z))
            J[positive] = np.tanh(z / 2) / k[positive]
            C[positive] = (length - 2 * J[positive]) / lam[positive]

            def spectral(v):
                return (U * v) @ U.T

            side = spectral(diag) / sheet
            other = spectral(off) / sheet
            couple = -(spectral(J) @ B) / sheet
            ee = np.diag(g * length) - B.T @ spectral(C) @ B / sheet
            cache[signature] = side, other, couple, ee
        side, other, couple, ee = cache[signature]
        a = np.arange(i * order, (i + 1) * order)
        b = a + order
        for s in (a, b):
            K[np.ix_(s, s)] += side
            K[np.ix_(s, electrodes)] += couple
            K[np.ix_(electrodes, s)] += couple.T
        K[np.ix_(a, b)] += other
        K[np.ix_(b, a)] += other.T
        K[np.ix_(electrodes, electrodes)] += ee
    ports = np.r_[0, node_count - order, electrodes]
    inside = np.arange(order, node_count - order)
    A = K[np.ix_(ports, ports)]
    if len(inside):
        ab = K[np.ix_(ports, inside)]
        A -= ab @ np.linalg.solve(K[np.ix_(inside, inside)], ab.T)
    scale = np.r_[np.sqrt(width), np.sqrt(width), np.ones(n)]
    result = A * scale[:, None] * scale[None, :]
    assert abs(result.sum(axis=1)).max() < 1e-8 and abs(result - result.T).max() < 1e-9
    return 0.5 * (result + result.T)


def trace(small, wide, m, n):
    if small == wide and m == n:
        return np.eye(m)
    a0, a1 = small
    b0, b1 = wide
    w = a1 - a0
    W = b1 - b0
    assert b0 <= a0 and a1 <= b1
    a = np.arange(m)[:, None] * np.pi / w
    b = np.arange(n)[None, :] * np.pi / W
    plus = a + b
    minus = a - b
    phase = b * (a0 - b0)

    def integral(k, phi):
        return np.cos(k * w / 2 + phi) * np.sinc(k * w / (2 * np.pi))

    norm_s = np.where(a == 0.0, 1.0, np.sqrt(2.0)) / np.sqrt(w)
    norm_w = np.where(b == 0.0, 1.0, np.sqrt(2.0)) / np.sqrt(W)
    return 0.5 * w * norm_s * norm_w * (integral(minus, -phase) + integral(plus, phase))


def segment(span, length, contacts, sheet, order, n):
    origin, right = span
    w = right - origin
    idx = np.arange(order)
    M = np.diag((idx * np.pi / w) ** 2)
    B = np.zeros((order, n))
    g = np.zeros(n)
    for j, a, c, kappa in contacts:
        single, both = contact_integrals(a - origin, c - origin, w, idx)
        M += sheet * kappa * both
        B[:, j] += sheet * kappa * single
        g[j] += kappa * (c - a)
    lam, U = eigh(M)
    assert lam.min() >= -1e-12
    k = np.sqrt(np.maximum(lam, 0))
    ok = k * length > 1e-5
    z = k[ok] * length
    e = np.exp(-z)
    diag = np.full(order, 1.0 / length)
    off = -diag.copy()
    J = np.full(order, length / 2)
    C = np.full(order, length**3 / 12)
    diag[ok] = k[ok] / np.tanh(z)
    off[ok] = -2 * k[ok] * e / (-np.expm1(-2 * z))
    J[ok] = np.tanh(z / 2) / k[ok]
    C[ok] = (length - 2 * J[ok]) / lam[ok]
    UB = U.T @ B
    return (
        (U * diag) @ U.T / sheet,
        (U * off) @ U.T / sheet,
        -U @ (J[:, None] * UB) / sheet,
        np.diag(g * length) - UB.T @ (C[:, None] * UB) / sheet,
    )


def junction_modal(bounds, stub, pads, sheet, order=6, width_factor=3):
    if stub is None:
        return modal(bounds, pads, sheet, order)
    xl, yl, xh, yh = bounds
    sx, sy, ex, ey = stub
    narrow = (xl, xh)
    wide = (min(xl, sx), max(xh, ex))
    n = len(pads)
    assert max(xl, sx) < min(xh, ex) and yl < sy < ey < yh
    levels = sorted(
        {yl, yh, sy, ey} | {v for rects, _ in pads for _, b, _, d in rects for v in (b, d)}
    )
    intervals = list(zip(levels, levels[1:]))
    regions = [wide if sy <= lo < ey else narrow for lo, hi in intervals]
    meet = [
        regions[0],
        *[wide if wide in (a, b) else narrow for a, b in zip(regions, regions[1:])],
        regions[-1],
    ]

    def count(w):
        return order * (width_factor if w == wide else 1)

    fixed = {0: 0, len(levels) - 1: 1}
    block = {i: np.zeros((count(w), count(w))) for i, w in enumerate(meet) if i not in fixed}
    coupling = {i: np.zeros((v.shape[0], n + 2)) for i, v in block.items()}
    joint = {}
    outer = np.zeros((n + 2, n + 2))
    memo = {}
    vectors = {}
    for i, ((lo, hi), w) in enumerate(zip(intervals, regions)):
        active = tuple(
            (j, a, c, 1 / ((c - a) * (d - b) * res))
            for j, (rr, res) in enumerate(pads)
            for a, b, c, d in rr
            if b <= lo and hi <= d
        )
        sig = (w, hi - lo, active)
        if sig not in memo:
            memo[sig] = segment(w, hi - lo, active, sheet, count(w), n)
        side, other, bc, ee = memo[sig]
        outer[2:, 2:] += ee
        maps = []
        for level in (i, i + 1):
            if level in fixed:
                u = np.zeros((count(w), 1))
                u[0, 0] = np.sqrt(w[1] - w[0])
                p = fixed[level]
                outer[p, p] += (u.T @ side @ u).item()
                v = (u.T @ bc).ravel()
                outer[p, 2:] += v
                outer[2:, p] += v
            else:
                key = (w, meet[level])
                if key not in vectors:
                    vectors[key] = trace(w, meet[level], count(w), count(meet[level]))
                u = vectors[key]
                block[level] += u.T @ side @ u
                coupling[level][:, 2:] += u.T @ bc
            maps.append(u)
        ab = maps[0].T @ other @ maps[1]
        if i in fixed:
            coupling[i + 1][:, fixed[i]] += ab.ravel()
        elif i + 1 in fixed:
            coupling[i][:, fixed[i + 1]] += ab.ravel()
        else:
            joint[i] = ab
    for i in range(1, len(levels) - 1):
        fac = cho_factor(block[i], check_finite=False)
        response = cho_solve(fac, coupling[i], check_finite=False)
        outer -= coupling[i].T @ response
        if i in joint:
            e = joint[i]
            block[i + 1] -= e.T @ cho_solve(fac, e, check_finite=False)
            coupling[i + 1] -= e.T @ response
    assert abs(outer.sum(axis=1)).max() < 1e-8 and abs(outer - outer.T).max() < 1e-8
    return 0.5 * (outer + outer.T)


def geometry_key(bounds, stub, pads):
    xl, yl, xh, yh = bounds
    w = xh - xl
    h = yh - yl
    keys = []
    for rx in (False, True):
        for ry in (False, True):

            def rect(r):
                a, b, c, d = r
                return (
                    xh - c if rx else a - xl,
                    yh - d if ry else b - yl,
                    xh - a if rx else c - xl,
                    yh - b if ry else d - yl,
                )

            packed = sorted(
                (tuple(sorted(rect(r) for r in rr)), res, i) for i, (rr, res) in enumerate(pads)
            )
            form = (
                (0, 0, w, h),
                () if stub is None else rect(stub),
                tuple((rr, res) for rr, res, _ in packed),
            )
            ids = [1, 0] if ry else [0, 1]
            keys.append((form, ids + [i + 2 for _, _, i in packed]))
    return min(keys)


def admittance(layout, cache, bounds, stub, pads):
    key, ix = geometry_key(bounds, stub, pads)
    if key not in cache:
        box, ext, contacts = key
        ext = ext or None
        # The 270-degree corner contributes a leading r^(2/3) field term.
        p = 4 / 3 if ext is not None else 2
        fine = junction_modal(box, ext, contacts, layout.tech["metal4"], 32)
        coarse = junction_modal(box, ext, contacts, layout.tech["metal4"], 16)
        cache[key] = fine + (fine - coarse) / (2**p - 1)
    perm = np.argsort(ix)
    return cache[key][np.ix_(perm, perm)]


def stamps(layout, site, cache):
    """Eliminate the new terminal: its series resistance R enters as h h^T/(R+rc)."""
    bounds, stub, old, new, top = layout.components(site)
    before = admittance(layout, cache, bounds, None, old[3])
    after = admittance(layout, cache, bounds, stub, new[3])
    pp = new[2]
    (extra,) = set(pp) - set(old[2])
    k = pp.index(extra)
    ix = [pp.index(x) for x in old[2]]
    series = 0.0
    last = extra
    for layer in [6, 7]:
        [(edge, mul)] = [
            (e, v)
            for e, v in top.items()
            if v > 0
            and e[0] == b"R"
            and last in e[1:3]
            and any(point(z)[0] == layer for z in e[1:3])
        ]
        assert mul == 1
        series += float(edge[-1][2:])
        last = next(z for z in edge[1:3] if z != last)
    assert any(e[0] == b"V" and e[1] == last and v > 0 for e, v in top.items())
    coupling = after[ix, k]
    y = after[k, k]
    return (
        before,
        after[np.ix_(ix, ix)] - np.outer(coupling, coupling) / y,
        -coupling / y,
        1.0 / y,
        series,
        old[2],
    )


class Cholesky:
    def __init__(self, A):
        from cvxopt import cholmod, spmatrix

        lower = tril(A, format="coo")
        c = spmatrix(
            lower.data, lower.row.astype(np.int64), lower.col.astype(np.int64), size=A.shape
        )
        self.factor = cholmod.symbolic(c)
        cholmod.numeric(c, self.factor)

    def solve(self, b):
        from cvxopt import cholmod, matrix

        cv = matrix(b)
        cholmod.solve(self.factor, cv)
        result = np.asarray(cv)
        return result[:, 0] if b.ndim == 1 else result


def is_upper(k):
    return k[0] == b"V" or k[0] == b"R" and not (b"_metal1_" in k[1] and b"_metal1_" in k[2])


def lap(n, u, v, g):
    return sparse.coo_matrix(
        (np.r_[g, g, -g, -g], (np.r_[u, v, u, v], np.r_[u, v, v, u])), shape=(n, n)
    ).tocsc()


class Lower:
    """Schur complement and harmonic weights of unchanged M1 components."""

    def __init__(self, base):
        self.upper = Counter()
        ports = set()
        ids = {}
        u = []
        v = []
        gs = []
        loads = []

        def index(name):
            return ids.setdefault(name, len(ids))

        for k, mul in base.items():
            kind, a, b, val = k
            if is_upper(k):
                self.upper[k] = mul
                if b"_metal1_" in a:
                    ports.add(a)
                if b"_metal1_" in b:
                    ports.add(b)
            elif kind == b"R":
                u.append(index(a))
                v.append(index(b))
                gs.append(mul / float(val[2:]))
            elif kind == b"I":
                assert b"_metal1_" in a, "shared lower model requires loads on M1"
                loads.append((index(a), float(val) * mul))
        names = sorted(ports)
        self.pnames = names
        self.P = np.array([index(p) for p in names])
        n = len(ids)
        b = np.zeros(n)
        ix, val = zip(*loads)
        np.add.at(b, np.asarray(ix), val)
        A = lap(n, np.array(u), np.array(v), np.array(gs))
        P = self.P
        _, full_label = connected_components(A, directed=False)
        self.row = full_label[P]
        self.load_row = np.unique(full_label[b > 0])
        assert set(self.load_row) <= set(self.row)
        inner = np.ones(n, bool)
        inner[P] = False
        I = np.flatnonzero(inner)
        inside = A[I, :][:, I].tocsc()
        con = A[I, :][:, P].tocoo()
        ng, grp = connected_components(inside, directed=False)
        touch = sparse.coo_matrix(
            (np.ones(con.nnz), (grp[con.row], con.col)), shape=(ng, len(P))
        ).tocsr()
        self.deg = np.diff(touch.indptr).astype(np.int32)
        k = max(self.deg)
        keys = np.full((ng, k), len(P), np.int32)
        for i in range(ng):
            keys[i, : self.deg[i]] = touch.indices[touch.indptr[i] : touch.indptr[i + 1]]
        rhs = np.zeros((len(I), k + 1))
        rhs[:, -1] = b[I]
        for j in range(k):
            matched = keys[grp[con.row], j] == con.col
            np.add.at(rhs[:, j], con.row[matched], -con.data[matched])
        sol = Cholesky(inside).solve(rhs)
        h = sol[:, :k]
        offset = sol[:, -1]
        assert h.min() > -1e-8
        real = keys[grp] < len(P)
        H = sparse.coo_matrix(
            (
                h[real],
                (np.broadcast_to(np.arange(len(I))[:, None], real.shape)[real], keys[grp][real]),
            ),
            shape=(len(I), len(P)),
        ).tocsr()
        self.S = (A[P, :][:, P] + con.T @ H).tocoo()
        self.rhs = b[P] - con.T @ offset
        used = b[I] > 0
        self.grp = grp[used]
        self.h = h[used]
        self.offset = offset[used]
        self.keys = keys
        self.ptr = np.r_[0, np.cumsum(np.bincount(self.grp, minlength=ng))].astype(np.int32)
        node_names = list(ids)
        self.probe_names = [node_names[j] for j in I[used]]
        self.probe_currents = b[I][used]
        # A macro ITerm can connect directly to several M4 pins. Its current
        # belongs at this actual Schur boundary and its monitor has no internal
        # voltage offset. Preserve the original name, cap and every upper link.
        loaded_ports = np.flatnonzero(b[P] > 0)
        if len(loaded_ports):
            count = len(loaded_ports)
            direct = np.zeros((count, k))
            direct[:, 0] = 1.0
            anchors = np.full((count, k), len(P), dtype=np.int32)
            anchors[:, 0] = loaded_ports
            self.h = np.vstack((self.h, direct))
            self.keys = np.vstack((self.keys, anchors))
            self.deg = np.r_[self.deg, np.ones(count, dtype=np.int32)]
            self.offset = np.r_[self.offset, np.zeros(count)]
            self.grp = np.r_[self.grp, np.arange(ng, ng + count, dtype=self.grp.dtype)]
            self.ptr = np.r_[0, np.cumsum(np.bincount(self.grp, minlength=ng + count))].astype(
                np.int32
            )
            self.probe_names.extend(names[i] for i in loaded_ports)
            self.probe_currents = np.r_[self.probe_currents, b[P][loaded_ports]]


def support(lower):
    chosen = []
    for grp in np.unique(lower.grp):
        ids = np.flatnonzero(lower.grp == grp)
        dim = lower.deg[grp]
        bary = lower.h[ids, :dim]
        assert np.max(abs(bary.sum(axis=1) - 1)) < 1e-7 and bary.min() > -1e-12
        bary = bary / bary.sum(axis=1)[:, None]
        if dim == 1:
            chosen.append(ids[0])
        elif dim == 2:
            chosen.extend(ids[[np.argmin(bary[:, 0]), np.argmax(bary[:, 0])]])
        elif len(ids) <= dim:
            chosen.extend(ids)
        else:
            try:
                chosen.extend(ids[ConvexHull(bary[:, :-1]).vertices])
            except QhullError:
                chosen.extend(ids)
    return np.unique(chosen)


def response(lower, old, k, names, island_records):
    """Factor once per candidate and map all original single opens to the edit ports."""
    remove, clips, _, _ = old
    edges = lower.upper.copy()
    edges.subtract(remove)
    edges.update(clips)
    assert min(edges.values()) >= 0
    fixed = {a for (kind, a, b, v), m in edges.items() if kind == b"V" and m}
    ids = {a: i for i, a in enumerate(lower.pnames)}

    def index(a):
        return -1 if a in fixed else ids.setdefault(a, len(ids))

    p = np.array([index(n) for n in names])
    assert min(p) >= 0
    ii = []
    jj = []
    vv = []
    ground_neighbors = set()
    diag = Counter()
    faults = []
    for (kind, a, b, res), m in edges.items():
        if kind != b"R" or not m:
            continue
        i, j = index(a), index(b)
        g = m / float(res[2:])
        if (a.startswith(b"Node_metal2_") and b.startswith(b"Node_metal3_")) or (
            a.startswith(b"Node_metal5_") and b.startswith(b"Node_metal6_")
        ):
            layer, xx, yy = a.split(b"_")[1:]
            assert m == 1 and min(i, j) >= 0
            key = (int(layer.removeprefix(b"metal")), int(xx), int(yy))
            if a.split(b"_")[-2:] != b.split(b"_")[-2:]:
                key += tuple(map(int, b.split(b"_")[-2:]))
            faults.append((key, i, j, 1 / g))
        if i >= 0:
            diag[i] += g
        if j >= 0:
            diag[j] += g
        if min(i, j) >= 0:
            ii.extend((i, j))
            jj.extend((j, i))
            vv.extend((-g, -g))
        elif max(i, j) >= 0:
            ground_neighbors.add(max(i, j))
    pi, pj = np.meshgrid(p, p, indexing="ij")
    size = len(ids)
    si = lower.S
    graph = sparse.coo_matrix(
        (
            np.r_[vv, list(diag.values()), k.ravel(), si.data],
            (np.r_[ii, list(diag), pi.ravel(), si.row], np.r_[jj, list(diag), pj.ravel(), si.col]),
        ),
        shape=(size, size),
    ).tocsc()
    unit = np.zeros((size, len(p)))
    unit[p, np.arange(len(p))] = 1
    factor = splu(graph, permc_spec="MMD_AT_PLUS_A")
    v = factor.solve(unit)
    W = v[p]
    assert np.max(abs(W - W.T)) < 1e-8
    initial = (W + W.T) / 2, np.vstack((v[: len(lower.pnames)], np.zeros(len(p))))
    faults.sort()
    ind = np.arange(len(faults))
    left = np.array([f[1] for f in faults])
    right = np.array([f[2] for f in faults])
    exc = np.zeros((size, len(faults)))
    exc[left, ind] = 1
    exc[right, ind] = -1
    change = factor.solve(exc)
    denom = np.array([f[3] for f in faults]) - (change[left, ind] - change[right, ind])
    for i in np.flatnonzero(denom <= 1.0e-9):
        # An open can disconnect unused rail fragments under SRAM halos.
        # Establish topology and zero excitation before reusing the intact
        # response at every active terminal, including the local edited ports.
        key, l, r, res = faults[i]
        g = 1 / res
        assert abs(graph[l, r] + g) < 1.0e-12 * max(1.0, g), ("unexpected parallel link", key)
        topology = graph.tolil()
        topology[l, r] = 0.0
        topology[r, l] = 0.0
        _, components = connected_components(topology.tocsr(), directed=False)
        live = np.isin(components, components[list(ground_neighbors)])
        assert live[l] != live[r], ("near-singular connected circuit", key)
        off_port = ~np.r_[live[: len(lower.pnames)], True]
        off_load = np.any(off_port[lower.keys[lower.grp]] & (lower.h != 0), axis=1)
        assert not np.any(~live[p]), ("opens edited junction island", key)
        island_records.append(
            dict(fault="/".join(map(str, key)), lost_pin_count=int(sum(off_load)))
        )
        change[:, i] = 0.0
        denom[i] = 1.0
    taps = np.vstack((change[: len(lower.pnames)], np.zeros(len(faults))))
    return initial, faults, change[p].T, taps, denom, graph, unit


def states(bundle, h, C, rc, selected):
    (w0, v), faults, qq, taps, den, graph, unit = bundle
    nominal = v[:-1] @ h
    for i in range(-1, len(faults)) if selected is None else selected:
        if i < 0:
            W = w0
            V = v
            name = "intact"
        else:
            key, l, r, res = faults[i]
            q = qq[i]
            name = "/".join(map(str, key))
            W = w0 + np.outer(q, q) / den[i]
            V = v + np.outer(taps[:, i] / den[i], q)
            if np.any((nominal > 0) & (V[:-1] @ h < nominal * 1e-7)):
                g = 1 / res
                cut = sparse.coo_matrix(
                    ([-g, g, g, -g], ([l, l, r, r], [l, r, l, r])), shape=graph.shape
                )
                exact = splu((graph + cut).tocsc(), permc_spec="MMD_AT_PLUS_A").solve(unit)
                W = exact[np.argmax(unit, axis=0)]
                V = np.vstack((exact[: len(v) - 1], np.zeros(len(h))))
        # Woodbury port correction, written without forming the inverse of C.
        A = np.linalg.solve(np.eye(len(C)) + C @ W, C)
        yield name, V, (A + A.T) * 0.5, float(rc + h @ W @ h)
