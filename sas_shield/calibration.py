"""Independent trajectory data for the Layer 1 split-conformal detector."""

import hashlib
import os
from dataclasses import dataclass, replace
from multiprocessing import Pool

import numpy as np

from sas_shield.grid_env import GridEnv
from sas_shield.layer1_conformal import _feature_vector
from sas_shield.scenarios import CALIBRATION_SPEC


CACHE_VERSION = 2
CACHE_ROOT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "results", "precorrection_runs", "cache",
)
CACHE_PATH = os.path.join(CACHE_ROOT, "trajectory_conformal_primary.npz")
TEST_CACHE_PATH = os.path.join(CACHE_ROOT, "trajectory_conformal_test.npz")

PRIMARY_FIT_SEEDS = tuple(range(410000, 410030))
PRIMARY_CALIBRATION_SEEDS = tuple(range(420000, 420080))
PRIMARY_EVALUATION_SEEDS = tuple(range(490000, 490100))
PRIMARY_HORIZON = 200

TEST_FIT_SEEDS = tuple(range(941000, 941003))
TEST_CALIBRATION_SEEDS = tuple(range(942000, 942020))
TEST_EVALUATION_SEEDS = tuple(range(949000, 949005))
TEST_HORIZON = 20

SENSITIVITY_SIZE_OFFSETS = {20: 0, 30: 100, 50: 200, 80: 300}


@dataclass(frozen=True)
class CalibrationBundle:
    fit_trajectories: np.ndarray
    calibration_trajectories: np.ndarray
    fit_seeds: tuple
    calibration_seeds: tuple
    horizon: int
    distribution_id: str = "CALIBRATION_SPEC_v1"

    def validate(self):
        fit = np.asarray(self.fit_trajectories)
        cal = np.asarray(self.calibration_trajectories)
        if fit.ndim != 3 or cal.ndim != 3:
            raise ValueError("fit and calibration arrays must be trajectory tensors")
        if fit.shape[1] != self.horizon or cal.shape[1] != self.horizon:
            raise ValueError("trajectory tensors do not match the declared horizon")
        if fit.shape[2] != cal.shape[2]:
            raise ValueError("fit and calibration feature widths differ")
        if fit.shape[0] != len(self.fit_seeds):
            raise ValueError("fit seed count does not match the fit tensor")
        if cal.shape[0] != len(self.calibration_seeds):
            raise ValueError("calibration seed count does not match its tensor")
        if set(self.fit_seeds) & set(self.calibration_seeds):
            raise ValueError("fit and calibration trajectory seeds overlap")
        return self


def sensitivity_calibration_seeds(size, realization):
    """Return the prospectively fixed independent seeds for one sensitivity cell."""
    size = int(size)
    realization = int(realization)
    if size not in SENSITIVITY_SIZE_OFFSETS:
        raise ValueError("unsupported calibration size %r" % size)
    if not 0 <= realization < 20:
        raise ValueError("realization must lie in [0, 19]")
    start = 430000 + realization * 1000 + SENSITIVITY_SIZE_OFFSETS[size]
    return tuple(range(start, start + size))


def array_sha256(array):
    data = np.ascontiguousarray(np.asarray(array, dtype=np.float64))
    return hashlib.sha256(data.tobytes(order="C")).hexdigest()


def _collect_one(job):
    seed, horizon = job
    from sas_shield.agent import IncumbentController

    spec = replace(
        CALIBRATION_SPEC,
        horizon=int(horizon),
        name="Calibration_seed_%d" % int(seed),
    )
    env = GridEnv(spec, seed=int(seed))
    line_buses = list(
        zip(env.net.line.from_bus.values.tolist(), env.net.line.to_bus.values.tolist())
    )
    controller = IncumbentController(env.gen_min_p, env.gen_max_p, line_buses)

    features = []
    for _ in range(int(horizon)):
        obs = env.observe()
        features.append(_feature_vector(obs))
        belief = controller.form_belief(obs)
        plan = controller.plan("", obs, belief)
        env.step(plan["action"])
    trajectory = np.asarray(features, dtype=float)
    if trajectory.shape[0] != int(horizon):
        raise RuntimeError("calibration trajectory terminated before its fixed horizon")
    if not np.all(np.isfinite(trajectory)):
        raise RuntimeError("calibration trajectory contains non-finite features")
    return int(seed), trajectory


def collect_trajectory_features(seeds, horizon, jobs=1, cache_path=None, force=False):
    """Collect or load complete independent trajectory feature tensors."""
    seeds = tuple(int(seed) for seed in seeds)
    horizon = int(horizon)
    if len(set(seeds)) != len(seeds):
        raise ValueError("trajectory seeds must be unique")

    if cache_path and not force and os.path.exists(cache_path):
        data = np.load(cache_path, allow_pickle=False)
        cached_seeds = tuple(int(seed) for seed in data["seeds"].tolist())
        cached_horizon = int(data["horizon"])
        cached_version = int(data["cache_version"])
        if (
            cached_seeds == seeds
            and cached_horizon == horizon
            and cached_version == CACHE_VERSION
        ):
            trajectories = np.asarray(data["trajectories"], dtype=float)
            if trajectories.shape[:2] == (len(seeds), horizon):
                return trajectories

    work = [(seed, horizon) for seed in seeds]
    if int(jobs) > 1 and len(work) > 1:
        with Pool(processes=min(int(jobs), len(work))) as pool:
            collected = list(pool.imap_unordered(_collect_one, work, chunksize=1))
    else:
        collected = [_collect_one(job) for job in work]
    by_seed = {seed: trajectory for seed, trajectory in collected}
    trajectories = np.stack([by_seed[seed] for seed in seeds], axis=0)

    if cache_path:
        os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
        np.savez_compressed(
            cache_path,
            cache_version=np.asarray(CACHE_VERSION, dtype=np.int64),
            seeds=np.asarray(seeds, dtype=np.int64),
            horizon=np.asarray(horizon, dtype=np.int64),
            trajectories=trajectories,
        )
    return trajectories


def _profile(profile):
    if profile == "primary":
        return (
            PRIMARY_FIT_SEEDS,
            PRIMARY_CALIBRATION_SEEDS,
            PRIMARY_EVALUATION_SEEDS,
            PRIMARY_HORIZON,
            CACHE_PATH,
        )
    if profile == "test":
        return (
            TEST_FIT_SEEDS,
            TEST_CALIBRATION_SEEDS,
            TEST_EVALUATION_SEEDS,
            TEST_HORIZON,
            TEST_CACHE_PATH,
        )
    raise ValueError("unknown calibration profile %r" % profile)


def _load_bundle_cache(path, fit_seeds, cal_seeds, eval_seeds, horizon):
    if not os.path.exists(path):
        return None
    data = np.load(path, allow_pickle=False)
    if int(data["cache_version"]) != CACHE_VERSION:
        return None
    if int(data["horizon"]) != horizon:
        return None
    if tuple(data["fit_seeds"].tolist()) != fit_seeds:
        return None
    if tuple(data["calibration_seeds"].tolist()) != cal_seeds:
        return None
    if tuple(data["evaluation_seeds"].tolist()) != eval_seeds:
        return None
    bundle = CalibrationBundle(
        fit_trajectories=np.asarray(data["fit_trajectories"], dtype=float),
        calibration_trajectories=np.asarray(
            data["calibration_trajectories"], dtype=float
        ),
        fit_seeds=fit_seeds,
        calibration_seeds=cal_seeds,
        horizon=horizon,
    ).validate()
    evaluation = np.asarray(data["evaluation_trajectories"], dtype=float)
    if evaluation.shape[:2] != (len(eval_seeds), horizon):
        return None
    return bundle, evaluation


def build_calibration(force=False, cache_path=None, profile="primary", jobs=1):
    """Return a disjoint calibration bundle and independent evaluation trajectories."""
    fit_seeds, cal_seeds, eval_seeds, horizon, default_path = _profile(profile)
    path = cache_path or default_path
    if not force:
        cached = _load_bundle_cache(
            path, fit_seeds, cal_seeds, eval_seeds, horizon
        )
        if cached is not None:
            return cached

    all_seeds = fit_seeds + cal_seeds + eval_seeds
    trajectories = collect_trajectory_features(
        all_seeds, horizon, jobs=jobs, cache_path=None, force=force
    )
    n_fit = len(fit_seeds)
    n_cal = len(cal_seeds)
    fit = trajectories[:n_fit]
    cal = trajectories[n_fit:n_fit + n_cal]
    evaluation = trajectories[n_fit + n_cal:]
    bundle = CalibrationBundle(
        fit_trajectories=fit,
        calibration_trajectories=cal,
        fit_seeds=fit_seeds,
        calibration_seeds=cal_seeds,
        horizon=horizon,
    ).validate()
    if set(all_seeds) != set(fit_seeds) | set(cal_seeds) | set(eval_seeds):
        raise AssertionError("calibration seed partition is not exhaustive")
    if (set(fit_seeds) & set(eval_seeds)) or (set(cal_seeds) & set(eval_seeds)):
        raise ValueError("evaluation seeds overlap fit or calibration seeds")

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    np.savez_compressed(
        path,
        cache_version=np.asarray(CACHE_VERSION, dtype=np.int64),
        horizon=np.asarray(horizon, dtype=np.int64),
        fit_seeds=np.asarray(fit_seeds, dtype=np.int64),
        calibration_seeds=np.asarray(cal_seeds, dtype=np.int64),
        evaluation_seeds=np.asarray(eval_seeds, dtype=np.int64),
        fit_trajectories=fit,
        calibration_trajectories=cal,
        evaluation_trajectories=evaluation,
    )
    return bundle, evaluation
