"""Single-fault series resistance margins with independent and paired solvers."""

import csv
import ctypes as ct
from dataclasses import dataclass
import hashlib
import os
import struct
from time import perf_counter

import numpy as np
from scipy.sparse import csr_matrix
from pdn import Layout, Lower, support, stamps, response, states

HARD = 1.0e-5


def tolerance(r):
    return max(0.1, 0.0001 * abs(r))


def load_native(path):
    global _lib
    _lib = ct.CDLL(str(path))
    P = ct.c_void_p
    I = ct.c_int
    D = ct.c_double
    _lib.box_candidates.argtypes = [I, I, I, I, I, P, P, P, P, P, P, P, P, P, P, D, P, P, P]
    _lib.box_pack.argtypes = [I, I, P, P, P, P, P, P, P, P, P]
    _lib.stream_root.argtypes = [I, I, P, P, P, P, P, P, P, D, D, D, ct.POINTER(D)]
    _lib.guard_root.argtypes = [P, P, P, I, D, D, D, ct.POINTER(D), ct.POINTER(I)]


class Regions:
    def __init__(self, low):
        self.low = low
        self.mon = support(low)
        self.nb = len(low.pnames) + 1
        self.keys = np.ascontiguousarray(low.keys, dtype="int32")
        self.h = np.ascontiguousarray(low.h)
        self.dim = self.h.shape[1]
        self.order = np.argsort(low.grp, kind="stable")
        self.original = self.order.astype("int32")
        self.bary = np.ascontiguousarray(self.h[self.order])
        self.cap = np.ascontiguousarray(low.probe_currents[self.order])
        self.ptr = np.r_[0, np.cumsum(np.bincount(low.grp, minlength=len(low.keys)))].astype(
            "int32"
        )
        tot = np.zeros_like(low.keys, dtype=float)
        np.add.at(tot, low.grp, self.h * low.probe_currents[:, None])
        self.tot = tot
        self.charge = np.bincount(self.keys.ravel(), weights=tot.ravel(), minlength=self.nb)
        self.probes = self.keys[low.grp[self.mon]]
        self.weights = self.h[self.mon]
        self.cap_groups = csr_matrix(
            (tot.ravel(), (np.repeat(np.arange(len(tot)), self.dim), self.keys.ravel())),
            shape=(len(tot), self.nb),
        )
        assert self.bary.min() > -1.0e-13

    def pack(self, coeff):
        mask = np.zeros((len(self.cap) + 7) // 8, dtype=np.uint8)
        val = np.zeros(1)
        amps = np.zeros(1)
        args = [self.keys, self.ptr, self.original, self.bary, self.cap, coeff, mask, val, amps]
        n = _lib.box_pack(len(self.keys), self.dim, *[x.ctypes.data for x in args])
        assert n >= 0
        return val[0], amps[0], n, mask

    def query(self, V, S):
        monitors = np.einsum("ij,ijk->ik", self.weights, V[self.probes])
        electrical = monitors @ S
        c = np.ascontiguousarray(electrical @ V.T)
        upper = np.maximum(c, 0.0) @ self.charge
        # Jensen lower bound: force all loads in one M1 component to switch together.
        groups = self.cap_groups @ V
        lower = np.maximum(electrical @ groups.T, 0.0).sum(axis=1)
        scale = np.abs(electrical) @ (np.abs(V).T @ self.charge)
        pad = 2.0e-13 + 2.0e-11 * float(scale.max())
        best0 = lower.max()
        eligible = np.flatnonzero(upper + pad >= best0)
        eligible = eligible[np.argsort(upper[eligible])[::-1]].astype("int32")
        best = np.zeros(1)
        idx = np.zeros(1, dtype="int32")
        stats = np.zeros(3, dtype="int64")
        args = [
            self.keys,
            self.ptr,
            self.bary,
            self.cap,
            self.tot,
            c,
            upper,
            eligible,
            lower,
            scale,
        ]
        code = _lib.box_candidates(
            len(eligible),
            len(self.keys),
            self.dim,
            self.nb,
            len(c),
            *[x.ctypes.data for x in args],
            pad,
            best.ctypes.data,
            idx.ctypes.data,
            stats.ctypes.data,
        )
        if code:
            raise ArithmeticError(code)
        return best[0], self.mon[idx[0]], (len(eligible), *stats)


def sparse_lift(ids, weights, n):
    ptr = np.arange(len(ids) + 1, dtype=np.int32) * ids.shape[1]
    lift = csr_matrix((weights.ravel(), ids.ravel(), ptr), shape=(len(ids), n), copy=True)
    lift.eliminate_zeros()
    return lift


class GuardStream:
    def __init__(self, geo, bundle, a, k, h, rc, block=32, row="component"):
        self.geo = geo
        self.block = block
        if row not in ("component", "pin") or block <= 0:
            raise ValueError("Unknown configuration")
        self.row = row
        (W, V), _, self.q, self.taps, self.d, _, _ = bundle
        self.V = V
        self.h = h
        if not hasattr(geo, "_stream_lifts"):
            geo._stream_lifts = (
                sparse_lift(geo.probes, geo.weights, geo.nb),
                sparse_lift(geo.keys[geo.low.grp], geo.low.h, geo.nb),
            )
        self.monmap, self.lift = geo._stream_lifts
        if self.lift.data.min(initial=0) < 0 or geo.low.probe_currents.min() < 0:
            raise ValueError(
                "Exact component sign reasoning requires nonnegative loads and weights"
            )
        Hm = self.monmap @ V
        raw = a - k
        # Woodbury update at the edit ports for the open reinforcement.
        old = np.linalg.solve(np.eye(len(raw)) + raw @ W, raw)
        old = (old + old.T) * 0.5
        self.oldv = V @ old
        self.oldm = Hm @ old
        self.open_coeff = np.ascontiguousarray(self.oldm @ V.T)
        self.open_bound = self.nominal_bound(self.open_coeff)
        self.old_d = self.d + np.einsum("ij,ij->i", self.q @ old, self.q)
        if self.d.min() <= 0 or self.old_d.min() <= 0:
            raise ValueError("Nonpositive outage denominator")
        self.across = self.q @ h
        self.c0 = float(rc + h @ W @ h)
        self.cf = self.c0 + self.across**2 / self.d
        self.w0 = V @ h
        self.wm0 = Hm @ h
        if self.w0.min() < -1e-11:
            raise ValueError("Negative nominal supply transfer")
        self.empty = (0.0, 0, np.zeros((len(geo.low.h) + 7) // 8, dtype=np.uint8))
        self.active_ptr = [
            arr.ctypes.data for arr in (geo.keys, geo.ptr, geo.bary, geo.cap, geo.tot)
        ]
        self.row_oracle = _lib.stream_root
        self.nominal = self.refine(
            self.open_coeff, self.w0, self.wm0, self.c0, np.arange(len(geo.mon)), 0.0, self.empty, 0
        )
        R, _, self.j, packet, _ = self.nominal
        self.Ranchor = max(0.0, R - 0.8 * tolerance(R)) if np.isfinite(R) else np.inf
        self.den_anchor = self.Ranchor + self.c0
        if np.isfinite(R):
            anchor_coeff = self.open_coeff - np.outer(self.wm0, self.w0) / self.den_anchor
            self.anchor_bound = self.nominal_bound(anchor_coeff)
            witness = np.unpackbits(packet[2], bitorder="little", count=len(geo.low.h))
            self.load = self.lift.T @ (geo.low.probe_currents * witness)
            self.open_at = float(self.open_coeff[self.j] @ self.load)
        else:
            self.load = None
        self.start = -self.block

    def nominal_bound(self, coeff):
        bound = np.maximum(coeff, 0.0) @ self.geo.charge
        peak = -np.inf
        for j in np.argsort(-bound):
            if bound[j] + 1e-12 < peak:
                break
            bound[j] = self.geo.pack(coeff[j])[0]
            peak = max(peak, bound[j])
        return bound

    def upper(self, pos, neg, pm, dm, nom):
        charge = self.geo.charge

        def term(coeff, other):
            high = np.maximum(other, 0.0) @ charge
            low = np.minimum(other, 0.0) @ charge
            return coeff * np.where(coeff >= 0.0, high[:, None], low[:, None])

        return nom + 0.5 * (term(pm, neg) + term(dm, pos))

    def prepare(self, i):
        start = (i // self.block) * self.block
        idx = slice(start, start + self.block)
        q = self.q[idx]
        across = self.across[idx]
        raw_d = self.d[idx]
        tap = np.ascontiguousarray(self.taps[:, idx].T)
        tapm = (self.monmap @ tap.T).T
        oldscale = 1.0 / np.sqrt(self.old_d[idx])[:, None]
        old = (tap - q @ self.oldv.T) * oldscale
        om = (tapm - q @ self.oldm.T) * oldscale
        scale = 1.0 / np.sqrt(raw_d)[:, None]
        p = tap * scale
        m = tapm * scale
        # Paired rank-one difference p p^T - q q^T via (p+q) and (p-q).
        self.plus = p + old
        self.minus = p - old
        self.pm = m + om
        self.dm = m - om
        outer = self.upper(self.plus, self.minus, self.pm, self.dm, self.open_bound)
        self.w = self.w0 + (across / raw_d)[:, None] * tap
        self.wm = self.wm0 + (across / raw_d)[:, None] * tapm
        if self.w.min() < -1e-10:
            raise ValueError("Negative faulted supply transfer")
        np.maximum(self.w, 0.0, out=self.w)
        np.maximum(self.wm, 0.0, out=self.wm)
        if self.load is None:
            self.t = np.zeros(len(q))
            self.low = np.full(len(q), np.inf)
            self.R = self.low
            limit = outer
        else:
            j = self.j
            num = (
                self.open_at
                + 0.5
                * (
                    self.dm[:, j] * (self.plus @ self.load)
                    + self.pm[:, j] * (self.minus @ self.load)
                )
                - HARD
            )
            slope = self.wm[:, j] * (self.w @ self.load)
            self.t = np.divide(num, slope, out=np.zeros_like(num), where=slope > 0.0)
            if np.any((slope == 0.0) & (num > 0.0)):
                raise ArithmeticError("A fixed harmful load has no nonnegative resistance solution")
            valid = self.t > 0.0
            self.R = np.divide(1.0, self.t, out=np.full(len(q), np.inf), where=valid) - self.cf[idx]
            self.low = np.full(len(q), np.inf)
            r = self.R[valid]
            self.low[valid] = np.maximum(
                r - 0.95 * np.maximum(0.1, 0.0001 * r), np.where(r > 105.0, 105.0, 0.0)
            )
            if not np.all(r >= 0.0):
                raise ArithmeticError("A fault has no nonnegative resistance solution")
            if valid.any():
                fac = across / self.den_anchor
                norm = 1.0 / np.sqrt(raw_d + across * fac)[:, None]
                new = (tap - fac[:, None] * self.w0) * norm
                nm = (tapm - fac[:, None] * self.wm0) * norm
                anchored = self.upper(new + old, new - old, nm + om, nm - om, self.anchor_bound)
                t_anc = 1.0 / (self.Ranchor + self.cf[idx])
                t_low = 1.0 / (self.low + self.cf[idx])
                correction = np.maximum(0.0, t_anc - t_low) * (self.w @ self.geo.charge)
                limit = np.where(
                    valid[:, None],
                    np.minimum(outer, anchored + correction[:, None] * self.wm),
                    outer,
                )
            else:
                limit = outer
        self.pad = 1.01e-12 + 2.0e-11 * np.max(abs(outer))
        # A feasible load fixes the upper endpoint. Certify the lower
        # endpoint jointly, expanding only monitors whose bounds still cross.
        self.active = limit + self.pad >= HARD
        self.solved = ~self.active.any(axis=1)
        self.start = start

    def refine(self, coeff, w, wm, c, indices, initial, packet, winner):
        best = initial
        ceiling = np.maximum(coeff - (best * wm)[:, None] * w, 0.0) @ self.geo.charge
        pad = getattr(self, "pad", 1.01e-12)
        tested = 0
        source = None
        pins = None
        for pos in np.argsort(-ceiling):
            if ceiling[pos] + pad < HARD:
                break
            j = indices[pos]
            co = coeff[pos]
            if (
                best > initial
                and np.maximum(co - (best * wm[pos]) * w, 0.0) @ self.geo.charge + pad < HARD
            ):
                continue
            if self.row == "component":
                result = ct.c_double()
                steps = self.row_oracle(
                    len(self.geo.keys),
                    self.geo.dim,
                    *self.active_ptr,
                    co.ctypes.data,
                    w.ctypes.data,
                    wm[pos],
                    HARD,
                    best,
                    ct.byref(result),
                )
                if steps < 0:
                    raise ArithmeticError("Fractional monitor oracle failed to converge")
                t = result.value
            else:
                if pins is None:
                    pins = self.lift @ w
                t, _ = _row(self.lift @ co, pins, self.geo.low.probe_currents, wm[pos], HARD, best)
            tested += 1
            if t > best:
                best = t
                winner = j
                source = pos
        if source is not None:
            _, amps, count, bits = self.geo.pack(
                np.ascontiguousarray(coeff[source] - best * wm[source] * w)
            )
            packet = (amps, count, bits)
        R = 1.0 / best - c if best > 0 else np.inf
        return R, R, winner, packet, tested

    def query(self, i):
        if i < 0:
            return self.nominal
        if not self.start <= i < self.start + self.block:
            self.prepare(i)
        n = i - self.start
        t = max(0.0, self.t[n])
        seed = self.nominal[3] if t > 0.0 else self.empty
        j = self.j if t > 0.0 else 0
        if self.solved[n]:
            return self.R[n], self.low[n], j, seed, 0
        idx = np.flatnonzero(self.active[n])
        coeff = self.open_coeff[idx] + 0.5 * (
            self.dm[n, idx, None] * self.plus[n] + self.pm[n, idx, None] * self.minus[n]
        )
        w = self.w[n]
        wm = self.wm[n, idx]
        c = self.cf[i]
        if t > 0.0:
            safe = self.low[n]
            ub = np.maximum(coeff - (wm / (safe + c))[:, None] * w, 0.0) @ self.geo.charge
            possible = ub + self.pad >= HARD
            if not possible.any():
                return self.R[n], safe, j, seed, 0
            if not possible.all():
                idx = idx[possible]
                wm = wm[possible]
                coeff = coeff[possible]
        R, _, winner, packet, tested = self.refine(coeff, w, wm, c, idx, t, seed, j)
        return R, min(self.low[n], R), winner, packet, tested


def _row(a, w, cap, wm, delta, t):
    out = ct.c_double()
    steps = ct.c_int()
    code = _lib.guard_root(
        a.ctypes.data,
        w.ctypes.data,
        cap.ctypes.data,
        len(a),
        wm,
        delta,
        t,
        ct.byref(out),
        ct.byref(steps),
    )
    if code < 0:
        raise ArithmeticError("Row iteration exhausted the number of source breakpoints")
    return out.value, steps.value


@dataclass
class Guard:
    status: str
    resistance: float
    t: float
    monitor: int
    mask: np.ndarray
    voltage: float
    row_scans: int
    iterations: int


class GuardReference:
    def __init__(self, geo, delta_v=1e-5, grouped=False):
        self.geo = geo
        self.delta = float(delta_v)
        if self.delta <= 0:
            raise ValueError("Positive voltage tolerance required")
        low = geo.low
        weights = low.h
        keys = low.keys[low.grp]
        if grouped and hasattr(geo, "_reference_lifts"):
            self.B, self.bm = geo._reference_lifts
        else:
            self.B = csr_matrix(
                (
                    weights.ravel(),
                    keys.ravel(),
                    np.arange(len(keys) + 1, dtype=np.int32) * keys.shape[1],
                ),
                shape=(len(keys), geo.nb),
                copy=True,
            )
            self.B.eliminate_zeros()
            self.bm = self.B[geo.mon]
            if grouped:
                geo._reference_lifts = self.B, self.bm
        self.I = np.ascontiguousarray(low.probe_currents, dtype=np.float64)
        if self.B.data.min(initial=0) < 0 or self.I.min() < 0:
            raise ValueError("Nonnegative harmonic weights and caps required")
        self.charge = self.B.T @ self.I
        self.prev = 0
        self.load = None
        self.bits = None
        self.grouped = grouped
        if grouped:
            self.group_root = _lib.stream_root
            self.group_args = [
                x.ctypes.data for x in (geo.keys, geo.ptr, geo.bary, geo.cap, geo.tot)
            ]

    def regional_root(self, coeff, w, wm, delta, start):
        value = ct.c_double()
        iterations = self.group_root(
            len(self.geo.keys),
            self.geo.dim,
            *self.group_args,
            coeff.ctypes.data,
            w.ctypes.data,
            wm,
            delta,
            start,
            ct.byref(value),
        )
        if iterations < 0:
            raise ArithmeticError("Grouped reference row did not converge")
        return value.value, iterations

    def solve(self, V, A, h, c):
        """V includes the zero sentinel. A represents the opened reinforcement, c=rc+h'Wh."""
        V = np.asarray(V)
        A = np.asarray(A)
        h = np.asarray(h)
        if c <= 0 or not np.allclose(A, A.T, rtol=1e-11, atol=1e-14):
            raise ValueError("Invalid physical port model")
        w0 = V @ h
        if self.grouped:
            wm = self.bm @ w0
        else:
            w = np.ascontiguousarray(self.B @ w0)
            wm = w[self.geo.mon]
        if np.min(w0) < 0:
            raise ValueError(
                "A signed reinforcement transfer needs a separate monotonicity analysis"
            )
        Hm = self.bm @ V
        nominal = Hm @ A
        scale = abs(Hm) @ abs(A) @ (abs(V).T @ self.charge)
        # Second moments bound each monitor before the Norton support test.
        length = np.sum(abs(V), axis=1)
        positive = (length > 0) & (self.charge > 0)
        mass = self.charge[positive] * length[positive]
        rays = V[positive] / length[positive, None]
        total = mass.sum()
        mean = mass @ rays / total
        centered = rays - mean
        cov = centered.T @ (mass[:, None] * centered) / total
        abs_cov = abs(cov)
        t = 0.0
        winner = self.prev
        bits = None
        scans = 0
        iterations = 0
        # A previous actual box-current vector remains feasible. Re-evaluate
        # its ratio against ALL monitor rows on this fault's physical network.
        if self.load is not None:
            q = V.T @ self.load
            num = nominal @ q - self.delta
            den = wm * float(h @ q)
            rr = np.full(len(wm), -np.inf)
            np.divide(num, den, out=rr, where=den > 0)
            rr[(den == 0) & (num > 0)] = np.inf
            j = int(rr.argmax())
            if rr[j] > 0:
                t = float(rr[j])
                winner = j
                bits = self.bits

        def actual(j):
            nonlocal t, winner, bits, scans, iterations
            if self.grouped:
                coeff = np.ascontiguousarray(V @ nominal[j])
                candidate, count = self.regional_root(coeff, w0, wm[j], self.delta, t)
                scans += 1
                iterations += count
                if candidate > t:
                    if not np.isfinite(candidate):
                        raise ArithmeticError("Unbounded admittance")
                    winner = j
                    t = candidate
                    _, _, _, bits = self.geo.pack(np.ascontiguousarray(coeff - t * wm[j] * w0))
                return
            a = np.ascontiguousarray(self.B @ (V @ nominal[j]))
            candidate, count = _row(a, w, self.I, wm[j], self.delta, t)
            scans += 1
            iterations += count
            if candidate > t:
                taken = (
                    (a > candidate * (wm[j] * w))
                    if np.isfinite(candidate)
                    else ((a > 0) & (wm[j] * w == 0))
                )
                winner = j
                t = candidate
                bits = np.packbits(taken, bitorder="little")

        if np.isfinite(t):
            actual(self.prev)
        seen = np.zeros(len(wm), dtype=bool)
        seen[self.prev] = True
        while np.isfinite(t):
            ids = np.flatnonzero(~seen)
            if not len(ids):
                break
            at = t
            # The Norton source lift relaxes independent real loads. Its
            # support is an upper bound at this attained candidate ratio.
            proj = nominal[ids] - at * wm[ids, None] * h
            guard = 2e-15 + 128 * (V.shape[1] + len(self.charge)) * np.finfo(float).eps * (
                scale[ids] + at * wm[ids] * (w0 @ self.charge)
            )
            expected = proj @ mean
            variance = np.einsum("ij,ij->i", proj @ cov, proj)
            vp = np.abs(proj)
            vpad = 256 * V.shape[1] * np.finfo(float).eps * np.einsum("ij,ij->i", vp @ abs_cov, vp)
            screen = (
                0.5 * total * (expected + np.sqrt(expected**2 + np.maximum(0.0, variance + vpad)))
            )
            possible = screen + guard >= self.delta
            ids = ids[possible]
            proj = proj[possible]
            guard = guard[possible]
            if not len(ids):
                break
            matrix = proj @ V.T
            np.maximum(matrix, 0.0, out=matrix)
            upper = matrix @ self.charge
            allowed = np.flatnonzero(upper + guard >= self.delta)
            if not len(allowed):
                break
            ids = ids[allowed[np.argsort(-upper[allowed], kind="stable")]]
            for j in ids:
                actual(j)
                seen[j] = True
                if not np.isfinite(t) or (t > at and len(ids) > 12):
                    break
            else:
                break
        if t == 0:
            # Certify and return an attained worst actual load even when there
            # is no finite resistance cap.
            score, monitor, _ = self.geo.query(V, A)
            winner = int(np.flatnonzero(self.geo.mon == monitor)[0])
            _, _, _, bits = self.geo.pack(np.ascontiguousarray(V @ nominal[winner]))
            status = "open_safe"
            resistance = np.inf
            if score > self.delta + 2e-13:
                raise ArithmeticError("Open-safe certificate inconsistent with direct support")
        else:
            raw = (1.0 / t if np.isfinite(t) else 0.0) - c
            status = "finite" if raw >= 0 else "unsafe_at_zero"
            resistance = raw if status == "finite" else np.nan
        if bits is None:
            raise ArithmeticError("Missing attained witness")
        mask = np.unpackbits(bits, bitorder="little", count=len(self.I)).astype(bool)
        self.load = self.B.T @ (self.I * mask)
        self.bits = bits
        self.prev = winner
        q = V.T @ self.load
        eval_t = 0.0 if status == "open_safe" else (t if status == "finite" else 1.0 / c)
        measured = float(nominal[winner] @ q - eval_t * wm[winner] * (h @ q))
        return Guard(
            status, resistance, t, int(self.geo.mon[winner]), bits, measured, scans, iterations
        )


class GuardReferenceAdapter:
    """Tolerance-aware same-task control for the same margin interval; solve positive-part feasibility at a trial R."""

    def __init__(self, geo, bundle, a, k, h, rc, *, grouped=False):
        self.geo = geo
        self.bundle = bundle
        self.C = a - k
        self.h = h
        self.rc = rc
        self.core = GuardReference(geo, grouped=grouped)
        self.anchor = None
        self.prev = None
        self.empty = (0.0, 0, np.zeros((len(self.core.I) + 7) // 8, dtype=np.uint8))
        self.idx = {int(n): i for i, n in enumerate(geo.mon)}
        # A previous or nominal witness is an electrical port injection, so
        # its current is feasible on every state. Neither witness receives an
        # oracle monitor: evaluate it at all current physical monitor rows.

    def query(self, i):
        _, V, A, c = next(states(self.bundle, self.h, self.C, self.rc, [i]))
        Hm = self.core.bm @ V
        nom = Hm @ A
        wm = Hm @ self.h
        w = V @ self.h
        if w.min() < 0:
            raise ValueError("Negative supply transfer precludes monotone root bracketing")
        seeds = []
        if self.anchor is not None:
            seeds.append(self.anchor)
        if self.prev is not None and self.prev is not self.anchor:
            seeds.append(self.prev)
        best = 0.0
        winner = 0
        seed = None
        for entry in seeds:
            q = V.T @ entry[0]
            slope = wm * (self.h @ q)
            num = nom @ q - self.core.delta
            ratio = np.divide(num, slope, out=np.zeros_like(num), where=slope > 0)
            ratio[(slope == 0) & (num > 0)] = np.inf
            j = int(ratio.argmax())
            if ratio[j] > best:
                best = float(ratio[j])
                winner = j
                seed = entry
        # Relative positive-part moment bounds computed on normalized actual
        # boundary vectors. Centered covariance avoids directional cancellation.
        length = np.sum(abs(V), axis=1)
        live = (length > 0) & (self.core.charge > 0)
        mass = self.core.charge[live] * length[live]
        rays = V[live] / length[live, None]
        total = mass.sum()
        mu = mass @ rays / total
        center = rays - mu
        cov = (center.T @ (mass[:, None] * center)) / total
        amax = abs(V).T @ self.core.charge
        nominal_scale = (abs(Hm) @ abs(A)) @ amax
        slope_scale = wm * (abs(self.h) @ amax)

        def prove(r):
            t = 0.0 if np.isinf(r) else 1.0 / (c + r)
            proj = nom - t * wm[:, None] * self.h
            expected = proj @ mu
            vproj = proj @ cov
            variance = np.einsum("ij,ij->i", vproj, proj)
            magnitude = abs(proj)
            err = (
                256
                * len(self.h)
                * np.finfo(float).eps
                * np.einsum("ij,ij->i", magnitude @ abs(cov), magnitude)
            )
            upper = (
                0.5
                * total
                * (expected + np.sqrt(expected * expected + np.maximum(0.0, variance + err)))
            )
            pad = 3e-15 + 1e-11 * (nominal_scale + t * slope_scale)
            ids = np.flatnonzero(upper + pad >= self.core.delta)
            if not len(ids):
                return True
            cost = proj[ids] @ V.T
            cap = np.maximum(cost, 0.0) @ self.core.charge
            order = np.flatnonzero(cap + pad[ids] >= self.core.delta)
            for pos in order[np.argsort(-cap[order], kind="stable")]:
                if self.core.grouped:
                    # Cost includes the series term at this trial admittance.
                    # Evaluate the physical source support in its native grouping.
                    actual = self.geo.pack(np.ascontiguousarray(cost[pos]))[0]
                    if actual + pad[ids[pos]] >= self.core.delta:
                        return False
                    continue
                actual = float(np.maximum(self.core.B @ cost[pos], 0.0) @ self.core.I)
                if actual + pad[ids[pos]] >= self.core.delta:
                    return False
            return True

        def lower(upper):
            r = max(0.0, upper - 0.95 * max(0.1, abs(upper) * 1e-4))
            return max(r, 105.0) if upper > 105.0 else r

        if best > 0 and np.isfinite(best):
            r = 1.0 / best - c
            if r >= 0.0 and prove(lower(r)):
                self.prev = seed
                return r, lower(r), winner, seed[1], 0
        elif i >= 0 and seeds and prove(np.inf):
            return np.inf, np.inf, 0, self.empty, 0
        if seed is not None:
            self.core.prev = winner
            self.core.load = seed[0]
            self.core.bits = seed[1][2]
        exact = self.core.solve(V, A, self.h, c)
        mask = np.unpackbits(exact.mask, bitorder="little", count=len(self.core.I)).astype(bool)
        packet = (float(np.sum(self.core.I, where=mask)), int(mask.sum()), exact.mask)
        self.prev = (self.core.load, packet)
        if i < 0:
            self.anchor = self.prev
        if exact.status == "open_safe":
            return np.inf, np.inf, 0, self.empty, exact.row_scans
        if exact.status != "finite":
            raise ArithmeticError("No feasible nonnegative series resistance at this fault")
        r = exact.resistance
        safe = lower(r)
        if not prove(safe):
            raise ArithmeticError(
                f"Could not certify the safe endpoint {safe} for attained root {r}"
            )
        return r, safe, self.idx[exact.monitor], packet, exact.row_scans


class CatalogMasks:
    def __init__(self, path, width):
        self.path = path
        self.width = width
        self.seen = {}
        self.rows = 0
        self.previous = None
        self.previous_index = 0
        self.index_format = struct.Struct("<I")

    def __enter__(self):
        self.data = self.path.open("wb")
        self.index = self.path.with_suffix(".bitindex").open("wb")
        return self

    def write(self, packet):
        bits = bytes(packet)
        if len(bits) != self.width:
            raise ValueError("Incorrect physical pin bitmap width")
        if bits != self.previous:
            digest = hashlib.sha256(bits).digest()
            i = self.seen.get(digest)
            if i is None:
                i = len(self.seen)
                self.seen[digest] = i
                self.data.write(bits)
            self.previous_index = i
            self.previous = bits
        self.index.write(self.index_format.pack(self.previous_index))
        self.rows += 1

    def flush(self):
        self.index.flush()
        os.fsync(self.index.fileno())
        self.data.flush()

    def fileno(self):
        return self.data.fileno()

    def __exit__(self, kind, value, trace):
        self.index.close()
        self.data.close()
        if kind is None:
            assert self.path.stat().st_size == self.width * len(self.seen)
            assert self.path.with_suffix(".bitindex").stat().st_size == 4 * self.rows


def network(layout, low, cache, site):
    a, k, h, rc, _, names = stamps(layout, site, cache)
    islands = []
    bundle = response(low, layout.components(site)[2], k, names, islands)
    failed = {r["fault"] for r in islands if r["lost_pin_count"]}
    return bundle, a, k, h, rc, failed


def run(source, mode, out):
    """Solve the entire site-by-fault catalog and persist one witness index per case."""
    start = perf_counter()
    layout = Layout(source)
    low = Lower(layout.raw)
    geo = Regions(low)
    cache = {}
    width = (len(low.h) + 7) // 8
    rows = []
    with CatalogMasks(out / (mode + ".bits"), width) as masks:
        for site in layout.changes:
            bundle, a, k, h, rc, failed = network(layout, low, cache, site)
            if mode in ("batch", "batch_pin"):
                solver = GuardStream(
                    geo, bundle, a, k, h, rc, row="component" if mode == "batch" else "pin"
                )
            elif mode in ("independent", "independent_pin"):
                solver = GuardReferenceAdapter(
                    geo, bundle, a, k, h, rc, grouped=mode == "independent"
                )
            else:
                raise ValueError(mode)
            for i in range(-1, len(bundle[1])):
                key = "intact" if i < 0 else "/".join(map(str, bundle[1][i][0]))
                if key in failed:
                    r = lower = np.nan
                    monitor = "UNPOWERED"
                    amps = n = 0
                    bits = bytes(width)
                    tested = -1
                    status = "unpowered"
                else:
                    r, lower, j, (amps, n, bits), tested = solver.query(i)
                    assert lower <= r and (
                        np.isinf(r) or r >= 0 and r - lower <= tolerance(r) * 1.00001
                    )
                    status = "unbounded" if np.isinf(r) else "finite"
                    monitor = "" if np.isinf(r) else low.probe_names[geo.mon[j]].decode()
                row = dict(
                    site=site,
                    fault=key,
                    status=status,
                    upper_R_ohm=r,
                    safe_R_ohm=lower,
                    monitor=monitor,
                    current_A=amps,
                    active_pins=n,
                    evaluated_monitors=tested,
                    witness_R_ohm=r,
                    passes_105="" if status == "unpowered" else lower >= 105.0,
                )
                if status == "finite":
                    # Reserve a fraction of the requested tolerance for roundoff.
                    pad = tolerance(r) / 256.0
                    row["upper_R_ohm"] = r + pad
                    row["safe_R_ohm"] = max(0.0, lower - pad)
                    assert row["upper_R_ohm"] - row["safe_R_ohm"] <= tolerance(r)
                rows.append(row)
                masks.write(bits)
            del solver, bundle
        masks.flush()
        os.fsync(masks.fileno())
    with (out / (mode + ".csv")).open("w", newline="") as f:
        writer = csv.DictWriter(f, rows[0])
        writer.writeheader()
        writer.writerows(rows)
        f.flush()
        os.fsync(f.fileno())
    return len(rows), perf_counter() - start


def rank_sites(source, table, exact=False):
    """Recompute the intact and limiting roots independently, outside timed runs."""
    from itertools import groupby

    layout = Layout(source)
    low = Lower(layout.raw)
    geo = Regions(low)
    cache = {}
    sites = []
    with table.open() as f:
        for site, group in groupby(csv.DictReader(f), key=lambda row: row["site"]):
            rows = list(group)
            bundle, a, k, h, rc, failed = network(layout, low, cache, site)
            keys = ["intact"] + ["/".join(map(str, f[0])) for f in bundle[1]]
            assert keys == [r["fault"] for r in rows]
            assert failed == {r["fault"] for r in rows if r["status"] == "unpowered"}
            active = [i for i, row in enumerate(rows) if row["status"] != "unpowered"]
            # A site minimum can only occur where the interval starts below
            # the smallest upper endpoint. Keep ties and the intact state.
            cap = min(float(rows[i]["upper_R_ohm"]) for i in active)
            indices = [
                i - 1
                for i in active
                if exact or i == 0 or (np.isfinite(cap) and float(rows[i]["safe_R_ohm"]) <= cap)
            ]
            roots = {}
            solver = GuardReference(geo)
            for i, (fault, V, A, c) in zip(
                indices, states(bundle, h, a - k, rc, indices), strict=True
            ):
                root = solver.solve(V, A, h, c)
                row = rows[i + 1]
                assert fault == row["fault"]
                assert root.status == ("open_safe" if row["status"] == "unbounded" else "finite")
                assert float(row["safe_R_ohm"]) <= root.resistance <= float(row["upper_R_ohm"])
                roots[fault] = root.resistance
            limiting = min(roots, key=roots.get)
            sites.append(
                dict(
                    design=source.name,
                    site=site,
                    states=len(rows),
                    unpowered=len(failed),
                    intact_R_ohm=roots["intact"],
                    all_powered_R_ohm=roots[limiting],
                    limiting_fault=limiting if np.isfinite(roots[limiting]) else "",
                )
            )
            del bundle
    assert [r["site"] for r in sites] == list(layout.changes)
    return sites
