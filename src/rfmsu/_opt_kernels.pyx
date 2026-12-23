# SPDX-License-Identifier: GPL-3.0-or-later
# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
"""Native numeric split kernels for RFMSUOPT. No NumPy C API required."""
import numpy as np
from libc.math cimport log, isnan, isfinite, fabs, INFINITY, NAN
from libc.stdint cimport int64_t
from cpython.float cimport PyFloat_AS_DOUBLE

cdef inline double xlogx(double x) noexcept nogil:
    return x * log(x) if x > 0.0 else 0.0

cdef double conditional_entropy(const double[:, ::1] dist,
                                double log2) noexcept nogil:
    cdef Py_ssize_t j
    cdef double left = 0.0, right = 0.0, cells = 0.0, total
    for j in range(dist.shape[1]):
        left += dist[0, j]
        cells += xlogx(dist[0, j])
    for j in range(dist.shape[1]):
        right += dist[1, j]
        cells += xlogx(dist[1, j])
    total = left + right
    if total == 0.0:
        return 0.0
    return (-cells + (xlogx(left) + xlogx(right))) / (total * log2)

cdef tuple scan(const double[::1] col, const int64_t[::1] labels,
                const double[::1] weights, Py_ssize_t n_valid,
                Py_ssize_t n_classes, object prior_fn, object gain_fn,
                bint fast, double log2):
    cdef object cur_arr = np.zeros((2, n_classes), dtype=np.float64)
    cdef object best_arr = np.zeros((2, n_classes), dtype=np.float64)
    cdef double[:, ::1] cur = cur_arr, dist = best_arr
    cdef Py_ssize_t i, j, cls
    cdef double prior, val, split, threshold = NAN, score
    cdef double best = -INFINITY, runner_up = -INFINITY, w
    cdef bint retry = False

    for i in range(n_valid):
        cur[1, labels[i]] += weights[i]

    # Keep the original prior entropy in both modes.
    prior = prior_fn(cur_arr)
    for j in range(n_classes):
        dist[1, j] = cur[1, j]

    split = col[0] if n_valid > 0 else NAN
    for i in range(n_valid):
        val = col[i]
        if val > split:
            if fast:
                score = prior - conditional_entropy(cur, log2)
                if not isfinite(score):
                    retry = True
                    break
            else:
                score = gain_fn(cur_arr, prior)
            if score > best:
                runner_up = best
                best = score
                threshold = (val + split) / 2.0
                if threshold <= split:
                    threshold = val
                for j in range(n_classes):
                    dist[0, j] = cur[0, j]
                    dist[1, j] = cur[1, j]
            elif score > runner_up:
                runner_up = score
            split = val
        cls = labels[i]
        w = weights[i]
        cur[0, cls] += w
        cur[1, cls] -= w

    # Guard for practically tied cuts. This is a conservative heuristic, not
    # a proof of equivalence for all floating-point inputs.
    if fast and (retry or
                 (isfinite(runner_up) and
                  best - runner_up <= 1e-12 * (1.0 + fabs(best)))):
        return scan(col, labels, weights, n_valid, n_classes,
                    prior_fn, gain_fn, False, log2)
    return threshold, best_arr

def scan_numeric(const double[::1] col, const int64_t[::1] labels,
                 const double[::1] weights, Py_ssize_t n_valid,
                 Py_ssize_t n_classes, prior_fn, gain_fn, bint fast=False):
    """Scan all distinct numeric cuts; strict mode calls RFMSU's Python gain."""
    cdef Py_ssize_t i, n = col.shape[0]
    if n_classes <= 0 or n_valid < 0 or n_valid > n or labels.shape[0] != n or weights.shape[0] != n:
        raise ValueError("Invalid split dimensions")
    for i in range(n):
        if labels[i] < 0 or labels[i] >= n_classes:
            raise ValueError("Invalid class code")
    return scan(col, labels, weights, n_valid, n_classes,
                prior_fn, gain_fn, fast, float(np.log(2.0)))

def add_missing(object[::1] values, const int64_t[::1] labels,
                const double[::1] weights, double[:, ::1] dist,
                const double[::1] props, missing_fn, bint builtin_missing):
    """Preserve the reference missing checks and weighted accumulation order."""
    cdef Py_ssize_t i, j, cls, n = values.shape[0]
    cdef object value
    cdef double w
    cdef bint missing
    if labels.shape[0] != n or weights.shape[0] != n or dist.shape[0] != props.shape[0]:
        raise ValueError("Invalid missing-distribution dimensions")
    for i in range(n):
        cls = labels[i]
        if cls < 0 or cls >= dist.shape[1]:
            raise ValueError("Invalid class code")
        value = values[i]
        if builtin_missing and type(value) is float:
            missing = isnan(PyFloat_AS_DOUBLE(value))
        elif builtin_missing and value is None:
            missing = True
        else:
            missing = missing_fn(value)
        if missing:
            w = weights[i]
            for j in range(dist.shape[0]):
                dist[j, cls] += w * props[j]


def count_sorted_rows(const int64_t[:, ::1] values, const Py_ssize_t[::1] order):
    """Count lexicographically sorted signed-integer rows in exactly that order."""
    cdef Py_ssize_t n = values.shape[0], k = values.shape[1]
    cdef Py_ssize_t i, j, prev = 0, cur, count = 0
    cdef object result = np.zeros(n, dtype=np.intp)
    cdef Py_ssize_t[::1] counts = result
    cdef bint same
    if order.shape[0] != n:
        raise ValueError("Invalid joint row order")
    for i in range(n):
        cur = order[i]
        if cur < 0 or cur >= n:
            raise ValueError("Invalid joint row index")
        same = i > 0
        if same:
            for j in range(k):
                if values[cur, j] != values[prev, j]:
                    same = False
                    break
        if not same:
            count += 1
        counts[count - 1] += 1
        prev = cur
    return result[:count]
