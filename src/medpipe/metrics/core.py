"""
Core metric functions module.

"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import scores.probability as scores_probability
import xarray as xr
from ordboost.distributions import (
    ContinuousPredictiveDistribution,
    PredictiveDistribution,
)
from pysplinecalib import SplineCalib
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    mean_absolute_error,
    precision_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)

from medpipe.metrics.registry import MetricRegistry, MetricSpec
from medpipe.utils.bootstrap import draw_bootstrap_indices, run_bootstraps

if TYPE_CHECKING:
    import numpy.typing as npt

# ------------------------------------------------------------------------------
# STANDALONE METRIC FUNCTIONS
# ------------------------------------------------------------------------------

# Grid resolution and tail coverage used to build the CDF threshold grid that
# `crps_score` integrates over for generic distribution objects. NGBoost's
# distribution objects implement `.ppf(q)`/`.cdf(x)` for a scalar argument,
# returning an (n_samples,) array, regardless of the distribution family - so
# this grid-based approach works without special-casing any specific
# distribution type. OrdBoost's `ContinuousPredictiveDistribution` bypasses
# the grid, since it already stores its piecewise-linear CDF.
_CRPS_THRESHOLD_GRID_SIZE = 200
_CRPS_EXTREME_QUANTILES = (0.001, 0.999)


@dataclass(frozen=True)
class PredictionBundle:
    """Pairs flat point predictions with an optional full predictive
    distribution, letting `compute_metrics`/`bootstrap_confidence_intervals`
    serve both point-based metrics (rmse, mae, accuracy, ...) and
    distribution-based metrics (crps) from a single call.

    A bare `numpy.ndarray` remains accepted everywhere a `PredictionBundle`
    is accepted, and is treated as `PredictionBundle(point=array, dist=None)`
    - existing point-array-only callers are unaffected.

    Attributes
    ----------
    point : npt.NDArray or None, default=None
        Flat point predictions (or probabilities/decision scores for
        classification), used by every metric except `predict_dist`-based
        ones.
    dist : PredictiveDistribution or None, default=None
        A full predictive distribution object (e.g. returned by
        `DistributionalPipeline.predict_dist`), used only by
        `predict_dist`-based metrics such as crps. Duck-typed objects exposing
        scipy-style `.ppf(q)` and `.cdf(x)` (e.g. NGBoost's) are also
        accepted at runtime by the crps metric.

    """

    point: npt.NDArray | None = None
    dist: PredictiveDistribution | None = None


def _check_dist_length(y: npt.NDArray, dist: PredictiveDistribution | None) -> None:
    """Raise a clear error if `dist` and `y` hold different numbers of samples.

    Duck-typed distributions without `__len__` (e.g. a frozen scipy
    distribution) cannot be checked and are let through.

    Parameters
    ----------
    y : npt.NDArray
        Ground truth target values of shape (n_samples,).
    dist : PredictiveDistribution or None
        Predictive distribution for the same samples, if any.

    Raises
    ------
    ValueError
        If `dist` reports a sample count different from `len(y)`.

    """
    if dist is None or not hasattr(dist, "__len__"):
        return
    if len(dist) != len(y):
        raise ValueError(
            f"Sample count mismatch: y has {len(y)} samples, but the predictive "
            f"distribution has {len(dist)}."
        )


def ici_score(y: npt.NDArray, y_pred: npt.NDArray, cv_splines: int = 3) -> float:
    """Computes the integrated calibration index using a spline-based curve.

    Parameters
    ----------
    y : npt.NDArray
        Ground truth binary target labels.
    y_pred : npt.NDArray
        Predicted probabilities of shape (n_samples,) or (n_samples, 2).
    cv_splines : int, default=3
        Number of internal cross-validation folds `SplineCalib` uses to
        select its regularization strength. Lower values fit faster (this
        runs once per bootstrap resample when `ici` is evaluated with a
        confidence interval) at the cost of a coarser regularization
        search; `SplineCalib`'s own default is 5.

    Returns
    -------
    float
        The integrated calibration index, the mean absolute difference
        between the predicted probabilities and their spline-smoothed
        values (lower is better).

    Raises
    ------
    ValueError
        If the spline calibration fails to produce predictions.

    """
    if y_pred.ndim == 2:
        y_pred = y_pred[:, 1]

    spline = SplineCalib(cv_spline=cv_splines, force_knot_endpts=False)
    spline.fit(y_pred, y)
    smoothed_outputs = spline.predict(y_pred)

    if smoothed_outputs is not None:
        return float(np.mean(np.abs(smoothed_outputs - y_pred)))
    else:
        raise ValueError("Error predicting probabilities with spline")


def _crps_values(y: npt.NDArray, dist: PredictiveDistribution) -> npt.NDArray:
    """Computes the per-sample Continuous Ranked Probability Score (CRPS)
    for a predictive distribution, via `scores.probability.crps_cdf`'s exact
    piecewise-linear integration over a shared CDF threshold grid.

    OrdBoost's `ContinuousPredictiveDistribution` is integrated exactly over
    its own stored CDF grid. Any other distribution object exposing
    scipy-style `.ppf(q)` and `.cdf(x)` methods for a scalar argument (e.g.
    NGBoost's) is integrated over a shared threshold grid instead.

    Parameters
    ----------
    y : npt.NDArray
        Ground truth continuous target values of shape (n_samples,).
    dist : PredictiveDistribution
        A predictive distribution object exposing `.ppf(q)` and `.cdf(x)`.

    Returns
    -------
    npt.NDArray
        Per-sample CRPS values of shape (n_samples,) (lower is better).

    """
    y_arr = np.asarray(y)

    if isinstance(dist, ContinuousPredictiveDistribution):
        fcst = xr.DataArray(
            dist.grid_cdf,
            dims=["sample", "threshold"],
            coords={"threshold": dist.grid_y},
        )
        obs = xr.DataArray(y_arr.astype(float), dims=["sample"])
        result = scores_probability.crps_cdf(
            fcst, obs, threshold_dim="threshold", preserve_dims=["sample"]
        )
        return np.asarray(result["total"].values)

    low_q, high_q = _CRPS_EXTREME_QUANTILES

    lower = float(min(np.min(dist.ppf(low_q)), np.min(y_arr)))
    upper = float(max(np.max(dist.ppf(high_q)), np.max(y_arr)))
    if upper <= lower:
        upper = lower + 1e-6

    thresholds = np.linspace(lower, upper, _CRPS_THRESHOLD_GRID_SIZE)
    forecast_cdf = np.stack([dist.cdf(x) for x in thresholds], axis=-1)

    fcst = xr.DataArray(
        forecast_cdf,
        dims=["sample", "threshold"],
        coords={"threshold": thresholds},
    )
    obs = xr.DataArray(y_arr, dims=["sample"])

    result = scores_probability.crps_cdf(
        fcst, obs, threshold_dim="threshold", preserve_dims=["sample"]
    )
    return np.asarray(result["total"].values)


def crps_score(y: npt.NDArray, dist: PredictiveDistribution) -> float:
    """Computes the mean Continuous Ranked Probability Score (CRPS) for a
    predictive distribution. See `_crps_values` for the per-sample
    computation.

    Parameters
    ----------
    y : npt.NDArray
        Ground truth continuous target values of shape (n_samples,).
    dist : PredictiveDistribution
        A predictive distribution object exposing `.ppf(q)` and `.cdf(x)`.

    Returns
    -------
    float
        The mean CRPS across samples (lower is better).

    """
    return float(np.mean(_crps_values(y, dist)))


# ------------------------------------------------------------------------------
# DEFAULT METRIC REGISTRATIONS
# ------------------------------------------------------------------------------

_DEFAULT_METRICS = [
    MetricSpec(
        "accuracy",
        accuracy_score,
        "predict",
        "Accuracy",
        "accuracy",
        needs_threshold=True,
    ),
    MetricSpec(
        "precision",
        precision_score,
        "predict",
        "Precision",
        "precision",
        needs_threshold=True,
    ),
    MetricSpec(
        "recall",
        recall_score,
        "predict",
        "Recall",
        "recall",
        needs_threshold=True,
    ),
    MetricSpec("f1", f1_score, "predict", "F1", "f1", needs_threshold=True),
    MetricSpec("log_loss", log_loss, "predict_proba", "Log loss", "neg_log_loss"),
    MetricSpec(
        "brier_score",
        brier_score_loss,
        "predict_proba",
        "Brier score",
        "neg_brier_score",
    ),
    MetricSpec(
        "roc_auc",
        roc_auc_score,
        ("decision_function", "predict_proba"),
        "AUROC",
        "roc_auc",
    ),
    MetricSpec(
        "auroc",
        roc_auc_score,
        ("decision_function", "predict_proba"),
        "AUROC",
        "roc_auc",
    ),
    MetricSpec(
        "ap",
        average_precision_score,
        ("decision_function", "predict_proba"),
        "AP",
        "average_precision",
    ),
    MetricSpec(
        "rmse",
        root_mean_squared_error,
        "predict",
        "RMSE",
        "neg_root_mean_squared_error",
    ),
    MetricSpec("mae", mean_absolute_error, "predict", "MAE", "neg_mean_absolute_error"),
    MetricSpec("ici", ici_score, "predict_proba", "ICI", display_scale=100),
    MetricSpec(
        "crps", crps_score, "predict_dist", "CRPS", per_sample_func=_crps_values
    ),
]

for _spec in _DEFAULT_METRICS:
    MetricRegistry.register_spec(_spec)

METRICS = MetricRegistry.list_registered()


def build_scorers(metrics: list[str] | npt.NDArray) -> dict[str, Callable]:
    """
    Build the dictionary of scorers for cross-validation.

    Parameters
    ----------
    metrics : list[str]
        List of metrics to use.

    Returns
    -------
    scorers : dict[str, Callable]
        Dictionary of scorers to pass to cross_validate.

    Raises
    ------
    TypeError
        If metrics is not a list of strings.
    ValueError
        If a metric is not a valid option.

    """
    if not isinstance(metrics, (list, np.ndarray)):
        raise TypeError("Input metrics should be a list of strings")
    if len(metrics) == 0 or not isinstance(metrics[0], str):
        raise TypeError("Input metrics should be a list of strings")

    scorers = {}
    for metric_name in metrics:
        spec = MetricRegistry.get(metric_name)
        scorers[metric_name] = spec.get_scorer()

    return scorers


def compute_metrics(
    metrics: list[str] | npt.NDArray,
    y: npt.NDArray,
    y_pred: npt.NDArray | PredictionBundle,
) -> npt.NDArray:
    """
    Computes metrics based on predicted data.

    Scores are located at the same index as in the metrics array.

    Parameters
    ----------
    metrics : list[str]
        List of metrics to use.
    y : npt.NDArray
        Ground truth labels.
    y_pred : npt.NDArray or PredictionBundle
        Predictions from the model, either a flat array of shape
        (n_samples,) or (n_samples, 2), or a `PredictionBundle` carrying
        both flat point predictions and a full predictive distribution
        (required for `predict_dist`-based metrics such as crps).

    Returns
    -------
    scores : npt.NDArray
        Score array of shape (n_metrics,).

    Raises
    ------
    TypeError
        If metrics is not a list of strings.
        If y is not a np.ndarray.
        If y_pred is not a np.ndarray or PredictionBundle.
    ValueError
        If there is only one class for AUROC and AP calculations.
        If a `predict_dist`-based metric is requested but no distribution
        is available.
        If the distribution and y have different numbers of samples.

    """
    if not isinstance(metrics, (list, np.ndarray)):
        raise TypeError("Input metrics should be a list of strings")
    if len(metrics) == 0 or not isinstance(metrics[0], str):
        raise TypeError("Input metrics should be a list of strings")

    if not isinstance(y_pred, (np.ndarray, PredictionBundle)):
        raise TypeError(f"Input y_pred should be a np.ndarray, but got {type(y_pred)}")

    if not isinstance(y, np.ndarray):
        raise TypeError(f"Input y should be a np.ndarray, but got {type(y)}")

    # Ensure y contains at least 2 classes for binary ranking/precision metrics
    if len(np.unique(y)) < 2:
        binary_metrics = {"roc_auc", "auroc", "ap"}
        if any(m in binary_metrics for m in metrics):
            raise ValueError(
                "Only one class present in y_true. "
                "AUROC and AP score are not defined in that case."
            )

    if isinstance(y_pred, PredictionBundle):
        bundle = y_pred
    else:
        point = y_pred[:, 1] if y_pred.ndim == 2 else y_pred
        bundle = PredictionBundle(point=point, dist=None)

    _check_dist_length(y, bundle.dist)

    scores = np.zeros(len(metrics))

    for i, metric_name in enumerate(metrics):
        spec = MetricRegistry.get(metric_name)

        if spec.response_method == "predict_dist":
            if bundle.dist is None:
                raise ValueError(
                    f"'{metric_name}' requires a full predictive distribution "
                    "and cannot be computed from a flat prediction array via "
                    "compute_metrics(); pass a PredictionBundle with `dist` set."
                )
            scores[i] = float(spec.func(y, bundle.dist))
        elif bundle.point is None:
            raise ValueError(
                f"'{metric_name}' requires point predictions, but the "
                "PredictionBundle has `point=None`."
            )
        elif spec.needs_threshold:
            scores[i] = float(spec.func(y, np.round(bundle.point)))
        else:
            scores[i] = float(spec.func(y, bundle.point))

    return scores


def _flat_metric_bootstrap_iteration(
    boot_idx: npt.NDArray,
    metrics: list[str],
    y_true_arr: npt.NDArray,
    y_pred_arr: npt.NDArray,
) -> npt.NDArray | None:
    """Compute all requested flat metrics for one bootstrap resample.

    Isolated to a module-level function so each resample's (potentially
    expensive, e.g. `ici`'s `SplineCalib`-fitting) computation can be
    dispatched to a `joblib.Parallel` worker independently of the others.

    Parameters
    ----------
    boot_idx : npt.NDArray
        Bootstrap resample indices (with replacement) into `y_true_arr`/
        `y_pred_arr`.
    metrics : list[str]
        Metric identifier keys registered in `MetricRegistry`.
    y_true_arr : npt.NDArray
        Full ground truth binary target labels.
    y_pred_arr : npt.NDArray
        Full predicted probabilities or decision values.

    Returns
    -------
    npt.NDArray or None
        Score array of shape (n_metrics,) for this resample, or `None` if
        the resample lacked class diversity (e.g., single-class draws) or
        metric computation failed (e.g., divide-by-zero or numerical
        errors in spline fits).

    """
    y_boot = y_true_arr[boot_idx]
    p_boot = y_pred_arr[boot_idx]

    # Ensure resample contains at least two classes for binary metrics
    # (e.g., ROC AUC / log loss)
    if len(np.unique(y_boot)) < 2:
        return None

    try:
        return compute_metrics(metrics, y_boot, p_boot)
    except Exception:
        return None


def _bootstrap_flat_metrics(
    metrics: list[str],
    y_true_arr: npt.NDArray,
    y_pred_arr: npt.NDArray,
    n_bootstraps: int,
    lower_percentile: float,
    upper_percentile: float,
    rng: np.random.Generator,
    n_jobs: int | None = 1,
) -> dict[str, dict[str, float]]:
    """Bootstrap confidence intervals for flat-array metrics.

    Resamples (y, y_pred) pairs with replacement and recomputes each metric
    per resample. See `bootstrap_confidence_intervals`.

    Parameters
    ----------
    metrics : list[str]
        Metric identifier keys registered in `MetricRegistry`.
    y_true_arr : npt.NDArray
        Ground truth binary target labels of shape (n_samples,).
    y_pred_arr : npt.NDArray
        Predicted probabilities or decision values of shape (n_samples,).
    n_bootstraps : int
        Number of bootstrap resampling iterations.
    lower_percentile : float
        Lower percentile (in [0, 100]) of the bootstrap distribution used as
        the lower confidence bound.
    upper_percentile : float
        Upper percentile (in [0, 100]) of the bootstrap distribution used as
        the upper confidence bound.
    rng : np.random.Generator
        Random generator used to draw the resample indices.
    n_jobs : int or None, default=1
        Number of parallel jobs used to compute the per-resample metrics.

    Returns
    -------
    dict[str, dict[str, float]]
        Dictionary mapping each metric key to a dictionary with the keys
        ``"point_estimate"``, ``"ci_lower"`` and ``"ci_upper"``.

    Raises
    ------
    ValueError
        If all bootstrap iterations fail to compute valid metrics.

    """
    n_samples = len(y_true_arr)

    point_estimates = compute_metrics(metrics, y_true_arr, y_pred_arr)

    # Draw all resample indices up front, sequentially, so the random draw
    # sequence (and thus reproducibility for a given rng state) is
    # unaffected by dispatching the per-resample metric computation below
    # to parallel workers.
    boot_indices = draw_bootstrap_indices(rng, n_samples, n_bootstraps)

    # Process-based (the joblib default): metrics like `ici` fit a fresh
    # SplineCalib per resample via scipy's L-BFGS-B, which spends its time
    # in a Python-level optimizer loop holding the GIL, so a threading
    # backend would add contention instead of speedup here.
    bootstrapped_scores = run_bootstraps(
        _flat_metric_bootstrap_iteration,
        boot_indices,
        metrics,
        y_true_arr,
        y_pred_arr,
        n_jobs=n_jobs,
        backend="loky",
    )

    if not bootstrapped_scores:
        raise ValueError(
            "All bootstrap iterations failed to compute valid metrics. "
            "Check dataset sample size or severe class imbalance."
        )

    scores_matrix = np.array(bootstrapped_scores)
    lower_bounds = np.percentile(scores_matrix, lower_percentile, axis=0)
    upper_bounds = np.percentile(scores_matrix, upper_percentile, axis=0)

    return {
        metric_name: {
            "point_estimate": float(point_estimates[idx]),
            "ci_lower": float(lower_bounds[idx]),
            "ci_upper": float(upper_bounds[idx]),
        }
        for idx, metric_name in enumerate(metrics)
    }


def _dist_metric_bootstrap_iteration(
    boot_idx: npt.NDArray,
    funcs: list[Callable],
    y_true_arr: npt.NDArray,
    dist: PredictiveDistribution,
) -> npt.NDArray:
    """Compute predict_dist-based metrics for one resampled (y, dist) pair set.

    Isolated to a module-level function so each resample can be dispatched to
    a `joblib.Parallel` worker independently of the others.

    Parameters
    ----------
    boot_idx : npt.NDArray
        Bootstrap resample indices (with replacement) into `y_true_arr` and
        the rows of `dist`.
    funcs : list of Callable
        Metric functions `(y, dist) -> float`. Passed directly rather than
        looked up by name, since a worker process may not have the parent's
        custom registrations.
    y_true_arr : npt.NDArray
        Full ground truth target values.
    dist : PredictiveDistribution
        Full predictive distribution, row-indexed by `boot_idx`.

    Returns
    -------
    npt.NDArray
        Score array of shape (n_funcs,) for this resample.

    """
    y_boot = y_true_arr[boot_idx]
    dist_boot = dist[boot_idx]
    return np.array([float(func(y_boot, dist_boot)) for func in funcs])


def _bootstrap_distributional_metrics(
    metrics: list[str],
    y_true_arr: npt.NDArray,
    dist: PredictiveDistribution,
    n_bootstraps: int,
    lower_percentile: float,
    upper_percentile: float,
    rng: np.random.Generator,
    n_jobs: int | None = 1,
) -> dict[str, dict[str, float]]:
    """Bootstrap confidence intervals for predict_dist-based metrics.

    Metrics that define a `per_sample_func` (e.g. crps) are bootstrapped by
    resampling their precomputed per-sample values. Computing the per-sample
    metric once is mathematically equivalent to resampling the raw
    (y, dist) pairs and recomputing the mean each time (since these metrics
    are themselves plain means of a per-sample score), and avoids
    re-evaluating the distribution for every resample.

    Any other metric falls back to resampling the (y, dist) pairs directly:
    each resample row-indexes the distribution (``dist[boot_idx]``) and
    re-evaluates the metric on it. This is exact for any metric, but slower,
    and needs a distribution supporting row indexing.

    Both kinds share the same resample indices.

    Parameters
    ----------
    metrics : list[str]
        Metric identifier keys registered in `MetricRegistry`.
    y_true_arr : npt.NDArray
        Ground truth target values of shape (n_samples,).
    dist : PredictiveDistribution
        Predictive distribution for the same samples.
    n_bootstraps : int
        Number of bootstrap resampling iterations.
    lower_percentile : float
        Lower percentile (in [0, 100]) of the bootstrap distribution used as
        the lower confidence bound.
    upper_percentile : float
        Upper percentile (in [0, 100]) of the bootstrap distribution used as
        the upper confidence bound.
    rng : np.random.Generator
        Random generator used to draw the resample indices.
    n_jobs : int or None, default=1
        Number of parallel jobs used for the pair-resampling fallback. Not
        used for metrics with a `per_sample_func`.

    Returns
    -------
    dict[str, dict[str, float]]
        Dictionary mapping each metric key to a dictionary with the keys
        ``"point_estimate"``, ``"ci_lower"`` and ``"ci_upper"``.

    Raises
    ------
    ValueError
        If a metric has no `per_sample_func` and `dist` does not support row
        indexing.

    """
    n_samples = len(y_true_arr)

    specs = {m: MetricRegistry.get(m) for m in metrics}
    fast_metrics = [m for m in metrics if specs[m].per_sample_func is not None]
    fallback_metrics = [m for m in metrics if specs[m].per_sample_func is None]

    if fallback_metrics and not hasattr(dist, "__getitem__"):
        raise ValueError(
            f"{fallback_metrics} do not define a per_sample_func, so they are "
            "bootstrapped by resampling (y, dist) pairs, which requires a "
            "distribution supporting row indexing (`dist[idx]`)."
        )

    boot_indices = draw_bootstrap_indices(rng, n_samples, n_bootstraps)

    points: dict[str, float] = {}
    boot_scores: dict[str, npt.NDArray] = {}

    for metric_name in fast_metrics:
        per_sample_func = specs[metric_name].per_sample_func
        assert per_sample_func is not None
        per_sample = np.asarray(per_sample_func(y_true_arr, dist))
        points[metric_name] = float(np.mean(per_sample))
        boot_scores[metric_name] = per_sample[boot_indices].mean(axis=1)

    if fallback_metrics:
        results = run_bootstraps(
            _dist_metric_bootstrap_iteration,
            boot_indices,
            [specs[m].func for m in fallback_metrics],
            y_true_arr,
            dist,
            n_jobs=n_jobs,
            backend="loky",
        )
        scores_matrix = np.array(results)
        for col, metric_name in enumerate(fallback_metrics):
            points[metric_name] = float(specs[metric_name].func(y_true_arr, dist))
            boot_scores[metric_name] = scores_matrix[:, col]

    return {
        metric_name: {
            "point_estimate": points[metric_name],
            "ci_lower": float(
                np.percentile(boot_scores[metric_name], lower_percentile)
            ),
            "ci_upper": float(
                np.percentile(boot_scores[metric_name], upper_percentile)
            ),
        }
        for metric_name in metrics
    }


def bootstrap_confidence_intervals(
    metrics: list[str],
    y_true: npt.NDArray,
    y_pred: npt.NDArray | PredictionBundle,
    n_bootstraps: int = 1000,
    ci_level: float = 0.95,
    random_state: int | np.random.Generator | None = None,
    n_jobs: int | None = 1,
) -> dict[str, dict[str, float]]:
    """Compute non-parametric bootstrap confidence intervals for metrics.

    Resamples paired target labels and predictions with replacement, evaluating
    all specified metrics across bootstrap iterations. Edge cases where resamples
    lack sufficient class diversity (e.g., single-class bootstrap draws) are safely
    caught and skipped.

    Parameters
    ----------
    metrics : list[str]
        Metric identifier keys registered in `MetricRegistry`
        (e.g., `["roc_auc", "log_loss"]`).
    y_true : npt.NDArray
        Ground truth binary target labels of shape (n_samples,).
    y_pred : npt.NDArray or PredictionBundle
        Predicted probabilities or decision values of shape (n_samples,) or
        (n_samples, 2), or a `PredictionBundle` carrying both flat point
        predictions and a full predictive distribution (required for
        `predict_dist`-based metrics such as crps).
    n_bootstraps : int, default=1000
        Number of bootstrap resampling iterations.
    ci_level : float, default=0.95
        Confidence level for the calculated interval bounds (e.g., 0.95 for 95% CI).
    random_state : int, np.random.Generator, or None, default=None
        Seed or random generator instance to ensure reproducible resampling.
    n_jobs : int or None, default=1
        Number of parallel jobs used to compute the per-resample metrics
        (e.g. `ici`'s per-resample `SplineCalib` fits, or the pair-resampling
        fallback for `predict_dist`-based metrics without a
        `per_sample_func`). Not used for metrics with a `per_sample_func`.

    Returns
    -------
    ci_results : dict[str, dict[str, float]]
        Dictionary mapping each metric key to a dictionary containing:

        - ``"point_estimate"``: Metric score computed on the original dataset.
        - ``"ci_lower"``: Lower confidence boundary.
        - ``"ci_upper"``: Upper confidence boundary.

    Raises
    ------
    ValueError
        If ``ci_level`` is not strictly between 0.0 and 1.0, if all bootstrap
        iterations fail due to severe class imbalance, if a
        `predict_dist`-based metric is requested without a distribution, or
        if the distribution and ``y_true`` have different numbers of samples.

    """
    if not (0.0 < ci_level < 1.0):
        raise ValueError(f"ci_level must be between 0.0 and 1.0, got {ci_level}")

    y_true_arr = np.asarray(y_true).ravel()

    if isinstance(y_pred, PredictionBundle):
        bundle = y_pred
    else:
        y_pred_arr = np.asarray(y_pred)
        point = y_pred_arr[:, 1] if y_pred_arr.ndim == 2 else y_pred_arr.ravel()
        bundle = PredictionBundle(point=point, dist=None)

    _check_dist_length(y_true_arr, bundle.dist)

    rng = (
        random_state
        if isinstance(random_state, np.random.Generator)
        else np.random.default_rng(random_state)
    )

    alpha = (1.0 - ci_level) / 2.0
    lower_percentile = alpha * 100.0
    upper_percentile = (1.0 - alpha) * 100.0

    flat_metrics = [
        m for m in metrics if MetricRegistry.get(m).response_method != "predict_dist"
    ]
    dist_metrics = [
        m for m in metrics if MetricRegistry.get(m).response_method == "predict_dist"
    ]

    ci_results: dict[str, dict[str, float]] = {}

    if flat_metrics:
        if bundle.point is None:
            raise ValueError(
                "Point predictions are required for flat metrics, but the "
                "PredictionBundle has `point=None`."
            )
        ci_results.update(
            _bootstrap_flat_metrics(
                flat_metrics,
                y_true_arr,
                bundle.point,
                n_bootstraps,
                lower_percentile,
                upper_percentile,
                rng,
                n_jobs,
            )
        )

    if dist_metrics:
        if bundle.dist is None:
            raise ValueError(
                f"Distributional metrics {dist_metrics} require a "
                "PredictionBundle with `dist` set."
            )
        ci_results.update(
            _bootstrap_distributional_metrics(
                dist_metrics,
                y_true_arr,
                bundle.dist,
                n_bootstraps,
                lower_percentile,
                upper_percentile,
                rng,
                n_jobs,
            )
        )

    return ci_results
