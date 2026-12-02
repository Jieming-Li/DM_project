"""Four models with normalized losses, deterministic neighbors and diagnostics."""
from __future__ import annotations

from . import common
import sys
import numpy as np
from scipy.spatial import cKDTree
from src.local_models import inverse_distance_weights, local_linear_intercept, numerical_checks as old_checks


def neighbors(tree, x, q, k):
    requested = min(k + 1, len(x))
    distances, indices = tree.query(q, k=requested, p=2, workers=1)
    if requested == 1:
        distances, indices = distances[:, None], indices[:, None]
    result_d, result_i = np.empty((len(q), k)), np.empty((len(q), k), dtype=np.int64)
    for row in range(len(q)):
        d, ix = distances[row], indices[row]
        if requested > k and d[k] == d[k - 1]:
            ix = np.array(tree.query_ball_point(q[row], np.nextafter(d[k], np.inf)), dtype=np.int64)
            d = np.linalg.norm(x[ix] - q[row], axis=1)
        order = np.lexsort((ix, d))[:k]
        result_d[row], result_i[row] = d[order], ix[order]
    return result_d, result_i


def weights_for(dist, weighting):
    w, exact = inverse_distance_weights(dist)
    if weighting == "uniform" and not exact:
        w = np.full(len(dist), 1. / len(dist))
    return w, exact


def solve_local(offsets, y, w, ridge, effective=False):
    design = np.column_stack((np.ones(len(offsets)), offsets))
    a = design * np.sqrt(w[:, None])
    rhs = y * np.sqrt(w[:, None])
    if ridge:
        penalty = np.zeros((4, 5))
        penalty[:, 1:] = np.sqrt(ridge) * np.eye(4)
        a = np.vstack((a, penalty))
        rhs = np.vstack((rhs, np.zeros((4, y.shape[1]))))
    coef, _, rank, singular = np.linalg.lstsq(a, rhs, rcond=None)
    condition = singular[0] / singular[-1] if rank == 5 else np.inf
    info = {"rank": int(rank), "condition": float(condition), "slope_norm": float(np.linalg.norm(coef[1:]))}
    if effective:
        # e0^T A^+ times sqrt(w), using one transposed least-squares solve.
        unit = np.array([1., 0., 0., 0., 0.])
        c = np.linalg.lstsq(a.T, unit, rcond=None)[0]
        linear_weights = c[:len(w)] * np.sqrt(w)
        info.update(effective_weights=linear_weights,
                    negative_weight_mass=float(-linear_weights[linear_weights < 0].sum()),
                    effective_weight_sum=float(linear_weights.sum()))
        np.testing.assert_allclose(linear_weights @ y, coef[0], rtol=1e-9, atol=1e-7)
        if ridge > 0:
            np.testing.assert_allclose(linear_weights.sum(), 1., rtol=0, atol=1e-9)
    return coef[0], info


class Model:
    def __init__(self, x, y, config):
        self.config = dict(config)
        self.method = config["model"]
        self.mean = x.mean(axis=0, dtype=np.float64)
        scale = x.std(axis=0, ddof=0, dtype=np.float64)
        self.zero_variance = np.flatnonzero(scale == 0).tolist()
        self.scale = np.where(scale == 0, 1., scale)
        assert x.shape[1] == 4 and y.ndim == 2 and np.isfinite(x).all() and np.isfinite(y).all()
        self.n = len(x)
        self.x = self.y = self.tree = None
        self.profile = self.coef = None
        if self.method == "M0":
            self.profile = y.mean(axis=0, dtype=np.float64)
        elif self.method == "M1":
            design = np.column_stack((np.ones(len(x)), (x - self.mean) / self.scale)) / np.sqrt(len(x))
            penalty = np.zeros((4, 5))
            penalty[:, 1:] = np.sqrt(config["alpha"]) * np.eye(4)
            self.coef = np.linalg.lstsq(np.vstack((design, penalty)),
                np.vstack((y / np.sqrt(len(x)), np.zeros((4, y.shape[1])))), rcond=None)[0]
        else:
            self.x = (x - self.mean) / self.scale
            self.y = np.array(y, dtype=np.float64, copy=True)
            self.tree = cKDTree(self.x)
            assert 1 <= config["k"] <= len(x)

    def lookup(self, raw_queries, k=None):
        q = (raw_queries - self.mean) / self.scale
        d, ix = neighbors(self.tree, self.x, q, k or self.config["k"])
        return q, d, ix

    def predict(self, raw_queries, prepared=None, diagnostics=False, effective=False):
        n = len(raw_queries)
        info = {}
        if self.method == "M0":
            prediction = np.broadcast_to(self.profile, (n, len(self.profile))).copy()
        elif self.method == "M1":
            prediction = np.column_stack((np.ones(n), (raw_queries - self.mean) / self.scale)) @ self.coef
        else:
            q, d, ix = self.lookup(raw_queries) if prepared is None else prepared
            k = self.config["k"]
            d, ix = d[:, :k], ix[:, :k]
            prediction = np.empty((n, self.y.shape[1]))
            collected = {name: [] for name in ("rank", "condition", "slope_norm", "negative_weight_mass", "effective_weight_sum")}
            envelopes_min, envelopes_max, eff = [], [], []
            for row in range(n):
                w, exact = weights_for(d[row], self.config.get("weighting", "inverse"))
                y = self.y[ix[row]]
                if self.method == "M2" or exact:
                    prediction[row] = w @ y
                    fit = {"rank": 1 if exact else 0, "condition": 1., "slope_norm": 0.,
                           "negative_weight_mass": 0., "effective_weight_sum": float(w.sum()), "effective_weights": w}
                else:
                    prediction[row], fit = solve_local(self.x[ix[row]] - q[row], y, w, self.config["lambda"], effective)
                if diagnostics:
                    for key in collected:
                        collected[key].append(fit.get(key, 0.))
                    envelopes_min.append(y.min(axis=0))
                    envelopes_max.append(y.max(axis=0))
                    if effective:
                        eff.append(fit["effective_weights"])
            if diagnostics:
                info = {key: np.asarray(val) for key, val in collected.items()}
                info.update(nearest_distance=d[:, 0], kth_distance=d[:, -1], neighbor_indices=ix,
                            neighbor_distances=d, envelope_min=np.array(envelopes_min), envelope_max=np.array(envelopes_max))
                if effective:
                    info["effective_weights"] = np.array(eff)
        if not np.isfinite(prediction).all():
            raise FloatingPointError("Nonfinite predictions; no queries are filtered")
        return prediction, info

    def retained_bytes(self):
        arrays = [self.mean, self.scale, self.profile, self.coef, self.x, self.y]
        amount = sum(a.nbytes for a in arrays if a is not None)
        if self.tree is not None:
            state = self.tree.__getstate__()
            amount += state[0].nbytes + self.tree.indices.nbytes + self.tree.maxes.nbytes + self.tree.mins.nbytes
        return int(amount)


def mathematical_checks():
    result = {"historical_checks": old_checks(), "checks": {}}
    rng = np.random.default_rng(918)
    offsets = rng.normal(size=(24, 4)) + .4
    y = rng.normal(size=(24, 202)) * 30 + 100
    d = np.linalg.norm(offsets, axis=1)
    w, _ = weights_for(d, "inverse")
    for ridge in (0., 1e-3, 1., 1e6):
        pred, info = solve_local(offsets, y, w, ridge, effective=True)
        np.testing.assert_allclose(pred, local_linear_intercept(offsets, y, w, ridge), rtol=1e-12, atol=1e-10)
    pred, _ = solve_local(offsets, y, w, 1e10)
    np.testing.assert_allclose(pred, w @ y, rtol=1e-8, atol=1e-7)
    result["checks"]["same_normalized_objective_as_stage1_and_large_ridge_limit"] = "passed"
    rank_def = np.tile(np.arange(4.), (24, 1))
    for ridge in (0., 1e-3):
        pred, inf = solve_local(rank_def, y, w, ridge)
        assert np.isfinite(pred).all()
    result["checks"]["rank_deficient_finite_outputs"] = "passed"
    x = rng.normal(size=(64, 4))
    for method in ("M1", "M3"):
        cfg = {"model": method, "alpha": 0., "lambda": 0., "k": 32}
        affine_y = np.array([3., 12.])[None, :] + x @ np.arange(8.).reshape(4, 2)
        model = Model(x, affine_y, cfg)
        queries = rng.normal(size=(6, 4))
        expected = np.array([3., 12.])[None, :] + queries @ np.arange(8.).reshape(4, 2)
        np.testing.assert_allclose(model.predict(queries)[0], expected, rtol=1e-11, atol=1e-10)
        constant = Model(x, np.full((64, 3), 27.), {**cfg, "alpha": 1e6, "lambda": 1e6})
        np.testing.assert_allclose(constant.predict(queries)[0], 27., rtol=1e-11, atol=1e-10)
    result["checks"]["global_and_local_affine_recovery_unpenalized_intercept"] = "passed"
    for weighting in ("inverse", "uniform"):
        model = Model(x, y[:1].repeat(64, axis=0) + np.arange(64)[:, None], {"model": "M2", "k": 8, "weighting": weighting})
        pred, info = model.predict(x[:7] + .1, diagnostics=True)
        assert np.all(pred >= info["envelope_min"] - 1e-10) and np.all(pred <= info["envelope_max"] + 1e-10)
    duplicates = np.vstack((np.zeros((3, 4)), x))
    duplicate_y = np.arange(len(duplicates) * 2.).reshape(-1, 2)
    for method in ("M2", "M3"):
        model = Model(duplicates, duplicate_y, {"model": method, "k": 8, "lambda": .001})
        np.testing.assert_allclose(model.predict(np.zeros((1, 4)))[0], duplicate_y[:3].mean(axis=0, keepdims=True))
    zero = Model(np.ones((10, 4)), np.ones((10, 2)), {"model": "M1", "alpha": .001})
    assert zero.zero_variance == [0, 1, 2, 3]
    np.testing.assert_allclose(zero.predict(np.ones((2, 4)))[0], 1.)
    result["checks"]["pointwise_knn_range_exact_matches_zero_variance"] = "passed"
    result["passed"] = True
    return result
