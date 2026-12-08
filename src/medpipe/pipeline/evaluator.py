"""
Evaluator module for MedpipeClassifier machine learning models and pipelines.

Provides TRIPOD+AI compliant model evaluation, subgroup performance analysis,
bootstrap confidence interval estimation, logging, and artifact management.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from medpipe.data.utils import resolve_subgroup_mask
from medpipe.metrics.core import (
    PredictionBundle,
    bootstrap_confidence_intervals,
    compute_metrics,
    ici_score,
)
from medpipe.metrics.registry import MetricRegistry
from medpipe.utils.logger import get_console_logger
from medpipe.utils.threads import limit_threads

if TYPE_CHECKING:
    from medpipe.pipeline.orchestrator import MedpipeOrchestrator
    from medpipe.pipeline.runner import BaseRunner


class BaseEvaluator:
    """
    Shared evaluation engine for computing point estimates and bootstrap
    confidence intervals across full datasets and subgroups, independent of
    outcome type.

    Provides model resolution, subgroup extraction, TRIPOD+AI compliant
    slice evaluation, and artifact persistence. Outcome-type-specific
    prediction retrieval (e.g. probability/decision scores for
    classification, point or distributional predictions for regression) is
    provided by subclasses via the `_get_predictions` hook.

    Parameters
    ----------
    orchestrator : MedpipeOrchestrator
        The pipeline orchestrator instance containing workflow configuration,
        run directories, and the `ArtifactManager`.
    runner : BaseRunner
        The pipeline runner instance containing the dictionary of fitted models
        (`fitted_models`).

    Attributes
    ----------
    orchestrator : MedpipeOrchestrator
        Pipeline orchestrator instance.
    runner : BaseRunner
        Pipeline runner instance.
    fitted_models : dict of str to object
        Dictionary mapping outcome names to fitted estimators or pipelines.
    metrics : list of str
        List of metric names used during evaluation.
    n_bootstraps : int
        Number of bootstrap iterations.
    ci_level : float
        Target confidence interval level.
    random_state : int, np.random.Generator, or None
        Random state instance for resampling.
    n_jobs : int or None
        Number of parallel jobs used to compute each slice's bootstrap
        resamples (see `bootstrap_confidence_intervals`).
    n_threads : int or None
        Maximum number of native (OpenMP, BLAS) threads used by the
        model's predictions. None leaves the libraries' defaults.
    logger : logging.Logger
        Logger instance configured under `"medpipe.evaluator"`.

    Methods
    -------
    predict(X, model=None, outcome=None)
        Predict outcomes for samples in X.
    extract_subgroups(X, subgroup_specs)
        Extract index subsets for specified data subgroups.
    evaluate(X, y, outcome=None, metrics=None, subgroup_specs=None, save_artifacts=True)
        Evaluate model performance with confidence intervals across full data
        and subgroups.

    """

    def __init__(
        self,
        orchestrator: MedpipeOrchestrator,
        runner: BaseRunner,
    ) -> None:
        self.orchestrator = orchestrator
        self.runner = runner
        eval_config = self.orchestrator.config.workflow.evaluation

        self.fitted_models: dict[str, Any] = getattr(runner, "fitted_models", {})
        self.n_bootstraps = eval_config.metrics.n_bootstraps
        self.ci_level = eval_config.metrics.ci_level
        self.random_state = self.orchestrator.config.workflow.random_state
        self.n_jobs = self.orchestrator.config.workflow.n_jobs
        self.n_threads = self.orchestrator.config.workflow.n_threads

        # `ici` is registered globally with a fixed `cv_splines` default;
        # rebind it to this run's configured value (regression configs have
        # no such metric/field, hence the fallback).
        cv_splines = getattr(eval_config.metrics, "cv_splines", 3)
        MetricRegistry.register_spec(
            replace(
                MetricRegistry.get("ici"),
                func=partial(ici_score, cv_splines=cv_splines),
            )
        )
        self.logger = get_console_logger("medpipe.evaluator")

        self.metrics = eval_config.metrics.metrics

    def _get_model(self, model: Any | None = None, outcome: str | None = None) -> Any:
        """
        Resolve estimator model from argument, outcome key, or fitted dictionary.

        Parameters
        ----------
        model : object, optional
            Explicit fitted model instance.
        outcome : str, optional
            Outcome name key corresponding to an entry in `self.fitted_models`.

        Returns
        -------
        resolved_model : object
            Fitted estimator or pipeline instance.

        Raises
        ------
        KeyError
            If specified outcome is not found in `self.fitted_models`.
        ValueError
            If model is unspecified and `self.fitted_models` contains multiple models.

        """
        if model is not None:
            return model
        if outcome is not None:
            if outcome in self.fitted_models:
                return self.fitted_models[outcome]
            raise KeyError(
                f"Outcome '{outcome}' not found in runner.fitted_models dictionary."
            )
        if len(self.fitted_models) == 1:
            return next(iter(self.fitted_models.values()))
        raise ValueError(
            "Multiple models found in runner.fitted_models. "
            "Please explicitly specify 'outcome' or pass 'model'."
        )

    def predict(
        self,
        X: pd.DataFrame | npt.NDArray,
        model: Any | None = None,
        outcome: str | None = None,
    ) -> npt.NDArray:
        """
        Predict outcomes for samples in X.

        Parameters
        ----------
        X : pandas.DataFrame or numpy.ndarray
            Features dataset of shape (n_samples, n_features).
        model : object, optional
            Fitted model instance. If None, resolved via `outcome` or `fitted_models`.
        outcome : str, optional
            Outcome key to look up in `self.fitted_models`.

        Returns
        -------
        y_pred : numpy.ndarray
            Predicted values of shape (n_samples,).

        Raises
        ------
        AttributeError
            If the resolved model does not implement a `predict` method.

        """
        target_model = self._get_model(model, outcome)
        if not hasattr(target_model, "predict"):
            raise AttributeError("The underlying model does not implement 'predict'.")
        with limit_threads(self.n_threads):
            return np.asarray(target_model.predict(X))

    def _get_predictions(
        self,
        X: pd.DataFrame | npt.NDArray,
        target_model: Any,
        metrics: list[str],
    ) -> npt.NDArray | PredictionBundle:
        """
        Retrieve the model predictions used to compute the requested metrics.

        Subclasses must implement this to resolve the outcome-type-specific
        prediction method.

        Parameters
        ----------
        X : pandas.DataFrame or numpy.ndarray
            Features dataset of shape (n_samples, n_features).
        target_model : object
            The resolved, fitted model to predict with.
        metrics : list of str
            The metric names being evaluated, made available so subclasses
            can decide which prediction method(s) are needed.

        Returns
        -------
        y_pred : numpy.ndarray
            Predictions used as input to metric computation.

        """
        raise NotImplementedError

    def extract_subgroups(
        self,
        X: pd.DataFrame,
        subgroup_specs: dict[str, str | Callable[[pd.DataFrame], pd.Series]],
    ) -> dict[str, dict[str, pd.Index]]:
        """
        Extract sample index subsets for specified data subgroups.

        Parameters
        ----------
        X : pandas.DataFrame
            Input feature dataset.
        subgroup_specs : dict of str to (str or callable)
            Mapping where keys are subgroup category names (e.g., `'age_group'`)
            and values are:
            - Column name (`str`): Groups samples by unique column values.
            - Predicate (`callable`): Function taking `X` and returning a
              boolean `pd.Series` mask.

        Returns
        -------
        subgroups : dict of str to dict of str to pandas.Index
            Nested dictionary structured as
            `{category_name: {subgroup_val: row_indices}}`.

        Raises
        ------
        KeyError
            If a specified column string is missing from `X`.
        TypeError
            If a specification is neither a string nor a callable.

        """
        self.logger.debug(
            f"Extracting subgroups for {len(subgroup_specs)} categories.",
        )
        subgroups: dict[str, dict[str, pd.Index]] = {}

        for cat_name, spec in subgroup_specs.items():
            cat_subgroups: dict[str, pd.Index] = {}

            if isinstance(spec, str) and spec in X.columns:
                # Column string: discrete categorical groupby
                for val, group_df in X.groupby(spec, observed=False):
                    cat_subgroups[str(val)] = group_df.index

            elif isinstance(spec, (list, tuple)):
                # List of custom ranges e.g. [[18, 50], [51, 120]]
                for grp in spec:
                    mask = resolve_subgroup_mask(df=X, column=cat_name, group=grp)
                    grp_key = (
                        f"[{grp[0]}, {grp[1]}]"
                        if isinstance(grp, (list, tuple)) and len(grp) == 2
                        else str(grp)
                    )
                    cat_subgroups[grp_key] = X.index[mask]

            elif callable(spec):
                mask = spec(X)
                if not isinstance(mask, pd.Series):
                    mask = pd.Series(mask, index=X.index)
                cat_subgroups["true"] = X.index[mask]
                cat_subgroups["false"] = X.index[~mask]

            else:
                mask = resolve_subgroup_mask(df=X, column=cat_name, group=spec)
                cat_subgroups[str(spec)] = X.index[mask]

            subgroups[cat_name] = cat_subgroups
            self.logger.debug(
                f"Extracted stratum '{cat_name}' matching groups: {spec}",
            )

        return subgroups

    def _evaluate_slice(
        self,
        y_true: npt.NDArray,
        y_pred: npt.NDArray | PredictionBundle,
        metrics: list[str],
    ) -> dict[str, dict[str, float]]:
        """
        Evaluate a single slice of data with TRIPOD+AI compliant confidence intervals.

        Parameters
        ----------
        y_true : numpy.ndarray
            Ground truth target array for the data slice.
        y_pred : numpy.ndarray
            Predicted probabilities or scores for the data slice.
        metrics : list of str
            List of metric names to evaluate.

        Returns
        -------
        scores : dict of str to dict of str to float
            Nested dictionary mapping metric names to dictionaries containing:
            - `"point_estimate"`: Metric score computed on original dataset slice.
            - `"ci_lower"`: Lower bound of the bootstrap confidence interval.
            - `"ci_upper"`: Upper bound of the bootstrap confidence interval.

        """
        if self.n_bootstraps == 0:
            # No bootstrap requested: report point estimates only
            return self._point_estimates(metrics, y_true, y_pred)

        try:
            return bootstrap_confidence_intervals(
                metrics=metrics,
                y_true=y_true,
                y_pred=y_pred,
                n_bootstraps=self.n_bootstraps,
                ci_level=self.ci_level,
                random_state=self.random_state,
                n_jobs=self.n_jobs,
            )
        except Exception as err:
            self.logger.warning(
                "Bootstrap CI calculation failed for slice (%s). "
                "Falling back to point estimates.",
                err,
            )
            return self._point_estimates(metrics, y_true, y_pred)

    @staticmethod
    def _point_estimates(
        metrics: list[str],
        y_true: npt.NDArray,
        y_pred: npt.NDArray | PredictionBundle,
    ) -> dict[str, dict[str, float]]:
        """
        Compute the metrics on a slice of data without confidence intervals.

        Parameters
        ----------
        y_true : numpy.ndarray
            Ground truth target array for the data slice.
        y_pred : numpy.ndarray
            Predicted probabilities or scores for the data slice.
        metrics : list of str
            List of metric names to evaluate.

        Returns
        -------
        scores : dict of str to dict of str to float
            Nested dictionary mapping metric names to dictionaries with the
            `"point_estimate"` and NaN `"ci_lower"` and `"ci_upper"` bounds.
            The point estimate is NaN if the metrics cannot be computed.

        """
        try:
            point_scores = compute_metrics(metrics, y_true, y_pred)
            return {
                metric: {
                    "point_estimate": float(score),
                    "ci_lower": np.nan,
                    "ci_upper": np.nan,
                }
                for metric, score in zip(metrics, point_scores, strict=True)
            }
        except Exception:
            return {
                metric: {
                    "point_estimate": np.nan,
                    "ci_lower": np.nan,
                    "ci_upper": np.nan,
                }
                for metric in metrics
            }

    def _evaluate_stratum(
        self,
        cat_name: str,
        group_val: str,
        indices: pd.Index,
        X: pd.DataFrame,
        y_arr: npt.NDArray,
        y_pred: npt.NDArray | PredictionBundle,
        eval_metrics: list[str],
        outcome: str | None,
    ) -> tuple[str, str, dict[str, dict[str, float]] | None]:
        """
        Evaluate a single subgroup slice, isolated from `evaluate`'s stratum
        loop for readability (the loop itself runs sequentially; parallelism
        is instead applied to each slice's own bootstrap loop, see
        `bootstrap_confidence_intervals`'s `n_jobs`).

        Parameters
        ----------
        cat_name : str
            Name of the subgroup category (e.g., 'age_group').
        group_val : str
            The specific subgroup value being evaluated (e.g., '[18, 50]').
        indices : pandas.Index
            Row indices (into `X`) belonging to this subgroup.
        X : pandas.DataFrame
            Full feature dataset used for prediction.
        y_arr : numpy.ndarray
            Full ground truth target array aligned with `X`.
        y_pred : numpy.ndarray or PredictionBundle
            Full model predictions aligned with `X`.
        eval_metrics : list of str
            List of metric names to evaluate.
        outcome : str, optional
            Outcome key name, used for logging only.

        Returns
        -------
        cat_name : str
            Echoed subgroup category name, for reassembly by the caller.
        group_val : str
            Echoed subgroup value, for reassembly by the caller.
        scores : dict of str to dict of str to float, or None
            Metric results as returned by `_evaluate_slice`, or `None` if
            the subgroup was empty and evaluation was skipped.

        """
        if len(indices) == 0:
            self.logger.warning(
                "Subgroup '%s=%s' is empty. Skipping.", cat_name, group_val
            )
            return cat_name, group_val, None

        pos_idx = X.index.get_indexer(indices)
        y_sub = y_arr[pos_idx]

        y_pred_sub: npt.NDArray | PredictionBundle
        if isinstance(y_pred, PredictionBundle):
            point_sub = y_pred.point[pos_idx] if y_pred.point is not None else None
            dist_sub = y_pred.dist[pos_idx] if y_pred.dist is not None else None
            y_pred_sub = PredictionBundle(point=point_sub, dist=dist_sub)
        else:
            y_pred_sub = y_pred[pos_idx]

        self.logger.debug(
            f"[{outcome}] Evaluating stratum '{cat_name}' matching group: {group_val}.",
        )
        self.logger.debug(f"[{outcome}] Number of samples in stratum: {len(y_sub)}.")

        return (
            cat_name,
            group_val,
            self._evaluate_slice(y_sub, y_pred_sub, eval_metrics),
        )

    def evaluate(
        self,
        X: pd.DataFrame,
        y: pd.Series | npt.NDArray,
        outcome: str | None = None,
        model: Any | None = None,
        metrics: list[str] | None = None,
        subgroup_specs: dict[str, str | Callable[[pd.DataFrame], pd.Series]]
        | None = None,
        fairness_data: pd.DataFrame | None = None,
        save_artifacts: bool = True,
    ) -> dict[str, Any]:
        """
        Evaluate model performance across the full dataset and optional subgroups.

        Computes point estimates and bootstrap confidence intervals for all requested
        metrics in accordance with TRIPOD+AI guidelines. Results are optionally saved
        to disk via the orchestrator's `ArtifactManager`.

        Parameters
        ----------
        X : pandas.DataFrame
            Feature dataset of shape (n_samples, n_features), used for
            prediction. Contains model predictors only.
        y : pandas.Series or numpy.ndarray
            Ground truth target values of shape (n_samples,).
        outcome : str, optional
            Outcome key name. Used for logging, model resolution, and artifact saving.
        model : object, optional
            Explicit fitted model instance. If None, resolved from `self.fitted_models`.
        metrics : list of str, optional
            List of metrics to evaluate. If None, defaults to `self.metrics`.
        subgroup_specs : dict of str to (str or callable), optional
            Specifications for extracting demographic/clinical subgroups.
        fairness_data : pandas.DataFrame, optional
            Fairness stratification columns aligned with `X` (see
            `MedpipeOrchestrator.fairness_splits`), used to resolve
            `subgroup_specs` instead of `X` when a stratum is not itself a
            model predictor (e.g. a "HOSPITAL" column). Defaults to `X`
            when not provided, preserving strata that are also predictors.
        save_artifacts : bool, default=True
            Whether to write evaluation summary results to disk via `ArtifactManager`.

        Returns
        -------
        results : dict of str to Any
            Nested dictionary containing:
            - `"outcome"`: Name of outcome evaluated.
            - `"overall"`: Dict mapping metric names to dicts of point
              estimates and CIs.
            - `"subgroups"`: Dict mapping subgroup strata to slice metric results.

        """
        outcome_name = outcome or "default_outcome"
        self.logger.info(f"--- Starting model evaluation for outcome: {outcome} ---")

        eval_metrics = metrics if metrics is not None else self.metrics
        target_model = self._get_model(model, outcome)

        y_arr = np.asarray(y)

        # Retrieve model predictions
        y_pred = self._get_predictions(X, target_model, eval_metrics)

        # 1. Compute overall evaluation with confidence intervals
        if self.n_bootstraps == 0:
            self.logger.info(
                "[%s] Computing overall metrics without confidence intervals.",
                outcome_name,
            )
        else:
            self.logger.info(
                "[%s] Computing overall metrics with %d bootstrap iterations "
                "(CI=%.2f).",
                outcome_name,
                self.n_bootstraps,
                self.ci_level,
            )
        results: dict[str, Any] = {
            "outcome": outcome_name,
            "overall": self._evaluate_slice(y_arr, y_pred, eval_metrics),
        }

        # 2. Compute subgroup metrics using identical slice evaluation logic
        if subgroup_specs:
            self.logger.info(f"[{outcome_name}] Evaluating performance across strata.")
            subgroup_source = fairness_data if fairness_data is not None else X
            subgroups = self.extract_subgroups(subgroup_source, subgroup_specs)

            stratum_tasks = [
                (cat_name, group_val, indices)
                for cat_name, cat_groups in subgroups.items()
                for group_val, indices in cat_groups.items()
            ]

            # Evaluated sequentially: the dominant cost is each slice's own
            # bootstrap loop (see `bootstrap_confidence_intervals`'s
            # `n_jobs`), which already spends the configured parallelism
            # budget. Parallelizing this outer loop too would nest
            # `n_jobs` worker processes inside `n_jobs` worker processes,
            # oversubscribing cores for comparatively little gain, since
            # there are far fewer strata than bootstrap resamples.
            stratum_outputs = [
                self._evaluate_stratum(
                    cat_name,
                    group_val,
                    indices,
                    X,
                    y_arr,
                    y_pred,
                    eval_metrics,
                    outcome,
                )
                for cat_name, group_val, indices in stratum_tasks
            ]

            subgroup_results: dict[str, dict[str, dict[str, dict[str, float]]]] = {
                cat_name: {} for cat_name in subgroups
            }
            for cat_name, group_val, scores in stratum_outputs:
                if scores is not None:
                    subgroup_results[cat_name][group_val] = scores

            results["strata"] = subgroup_results

        # 3. Save artifacts using ArtifactManager
        if save_artifacts:
            self._save_evaluation_artifacts(results, outcome=outcome_name)

        self.logger.info(f"--- Finished model evaluation for outcome: {outcome} ---")

        return results

    def _save_evaluation_artifacts(
        self,
        results: dict[str, Any],
        outcome: str,
    ) -> Path:
        """
        Save evaluation outcomes to disk using the ArtifactManager or run directory.

        Parameters
        ----------
        results : dict of str to Any
            Evaluation results dictionary containing overall and subgroup metrics.
        outcome : str
            Name of the outcome evaluated.

        Returns
        -------
        saved_path : pathlib.Path
            Path to the saved artifact file on disk.

        """
        filename = f"{outcome}_evaluation_results.json"
        saved_path: Path | None = None

        artifacts_dir = self.orchestrator.run_dir / "results"
        artifact_mgr = self.orchestrator.artifact_manager

        saved_path = artifact_mgr.save_json(results, artifacts_dir, filename)

        self.logger.info(
            f"[{outcome}] Successfully saved evaluation artifacts to {saved_path}.",
        )
        return saved_path


class MedpipeClassifierEvaluator(BaseEvaluator):
    """
    Evaluation engine for MedpipeClassifier machine learning models and pipelines.

    Provides standard inference interfaces (`predict`, `predict_proba`,
    `decision_function`) and structured performance evaluation across full
    datasets and extracted data subgroups. In compliance with TRIPOD+AI
    reporting guidelines, evaluation metrics include bootstrap confidence
    intervals. Results are automatically logged and saved to disk using the
    orchestrator's `ArtifactManager`.

    Parameters
    ----------
    orchestrator : MedpipeOrchestrator
        The pipeline orchestrator instance containing workflow configuration,
        run directories, and the `ArtifactManager`.
    runner : MedpipeClassifierRunner
        The pipeline runner instance containing the dictionary of fitted models
        (`fitted_models`).

    Attributes
    ----------
    orchestrator : MedpipeOrchestrator
        Pipeline orchestrator instance.
    runner : MedpipeClassifierRunner
        Pipeline runner instance.
    fitted_models : dict of str to object
        Dictionary mapping outcome names to fitted estimators or pipelines.
    metrics : list of str
        List of metric names used during evaluation.
    n_bootstraps : int
        Number of bootstrap iterations.
    ci_level : float
        Target confidence interval level.
    random_state : int, np.random.Generator, or None
        Random state instance for resampling.
    n_jobs : int or None
        Number of parallel jobs used to compute each slice's bootstrap
        resamples (see `bootstrap_confidence_intervals`).
    n_threads : int or None
        Maximum number of native (OpenMP, BLAS) threads used by the
        model's predictions. None leaves the libraries' defaults.
    logger : logging.Logger
        Logger instance configured under `"medpipe.evaluator"`.

    Methods
    -------
    predict(X, model=None, outcome=None)
        Predict class labels for samples in X.
    predict_proba(X, model=None, outcome=None)
        Predict class probabilities for samples in X.
    decision_function(X, model=None, outcome=None)
        Compute decision function scores for samples in X.
    extract_subgroups(X, subgroup_specs)
        Extract index subsets for specified data subgroups.
    evaluate(X, y, outcome=None, metrics=None, subgroup_specs=None, save_artifacts=True)
        Evaluate model performance with confidence intervals across full data
        and subgroups.

    """

    def predict_proba(
        self,
        X: pd.DataFrame | npt.NDArray,
        model: Any | None = None,
        outcome: str | None = None,
    ) -> npt.NDArray:
        """
        Predict class probabilities for samples in X.

        Parameters
        ----------
        X : pandas.DataFrame or numpy.ndarray
            Features dataset of shape (n_samples, n_features).
        model : object, optional
            Fitted model instance. If None, resolved via `outcome` or `fitted_models`.
        outcome : str, optional
            Outcome key to look up in `self.fitted_models`.

        Returns
        -------
        y_proba : numpy.ndarray
            Predicted class probabilities of shape (n_samples, n_classes) or
            (n_samples,).

        Raises
        ------
        AttributeError
            If the resolved model does not implement a `predict_proba` method.

        """
        target_model = self._get_model(model, outcome)
        if not hasattr(target_model, "predict_proba"):
            raise AttributeError(
                "The underlying model does not implement 'predict_proba'."
            )
        with limit_threads(self.n_threads):
            return np.asarray(target_model.predict_proba(X))

    def decision_function(
        self,
        X: pd.DataFrame | npt.NDArray,
        model: Any | None = None,
        outcome: str | None = None,
    ) -> npt.NDArray:
        """
        Compute decision function scores for samples in X.

        Parameters
        ----------
        X : pandas.DataFrame or numpy.ndarray
            Features dataset of shape (n_samples, n_features).
        model : object, optional
            Fitted model instance. If None, resolved via `outcome` or `fitted_models`.
        outcome : str, optional
            Outcome key to look up in `self.fitted_models`.

        Returns
        -------
        scores : numpy.ndarray
            Confidence scores or decision function values of shape (n_samples,).

        Raises
        ------
        AttributeError
            If the resolved model does not implement a `decision_function` method.

        """
        target_model = self._get_model(model, outcome)
        if not hasattr(target_model, "decision_function"):
            raise AttributeError(
                "The underlying model does not implement 'decision_function'."
            )
        with limit_threads(self.n_threads):
            return np.asarray(target_model.decision_function(X))

    def _get_predictions(
        self,
        X: pd.DataFrame | npt.NDArray,
        target_model: Any,
        metrics: list[str],
    ) -> npt.NDArray:
        """
        Resolve predictions using probability, decision, or label output, in
        that order of preference.

        Parameters
        ----------
        X : pandas.DataFrame or numpy.ndarray
            Features dataset of shape (n_samples, n_features).
        target_model : object
            The resolved, fitted model to predict with.
        metrics : list of str
            Unused for classification; accepted for interface compatibility
            with `BaseEvaluator`.

        Returns
        -------
        y_pred : numpy.ndarray
            Predicted probabilities, decision scores, or class labels.

        """
        if hasattr(target_model, "predict_proba"):
            return self.predict_proba(X, model=target_model)
        elif hasattr(target_model, "decision_function"):
            return self.decision_function(X, model=target_model)
        return self.predict(X, model=target_model)


class MedpipeRegressorEvaluator(BaseEvaluator):
    """
    Evaluation engine for MedpipeRegressor machine learning models and
    pipelines.

    Provides the standard `predict` inference interface and structured
    performance evaluation across full datasets and extracted data
    subgroups, using point predictions for metrics such as RMSE and MAE.
    In compliance with TRIPOD+AI reporting guidelines, evaluation metrics
    include bootstrap confidence intervals. Results are automatically
    logged and saved to disk using the orchestrator's `ArtifactManager`.

    Parameters
    ----------
    orchestrator : MedpipeOrchestrator
        The pipeline orchestrator instance containing workflow configuration,
        run directories, and the `ArtifactManager`.
    runner : MedpipeRegressorRunner
        The pipeline runner instance containing the dictionary of fitted models
        (`fitted_models`).

    Attributes
    ----------
    orchestrator : MedpipeOrchestrator
        Pipeline orchestrator instance.
    runner : MedpipeRegressorRunner
        Pipeline runner instance.
    fitted_models : dict of str to object
        Dictionary mapping outcome names to fitted estimators or pipelines.
    metrics : list of str
        List of metric names used during evaluation.
    n_bootstraps : int
        Number of bootstrap iterations.
    ci_level : float
        Target confidence interval level.
    random_state : int, np.random.Generator, or None
        Random state instance for resampling.
    n_jobs : int or None
        Number of parallel jobs used to compute each slice's bootstrap
        resamples (see `bootstrap_confidence_intervals`).
    n_threads : int or None
        Maximum number of native (OpenMP, BLAS) threads used by the
        model's predictions. None leaves the libraries' defaults.
    logger : logging.Logger
        Logger instance configured under `"medpipe.evaluator"`.

    Methods
    -------
    predict(X, model=None, outcome=None)
        Predict continuous values for samples in X.
    predict_dist(X, model=None, outcome=None)
        Predict the full predictive distribution for samples in X.
    extract_subgroups(X, subgroup_specs)
        Extract index subsets for specified data subgroups.
    evaluate(X, y, outcome=None, metrics=None, subgroup_specs=None, save_artifacts=True)
        Evaluate model performance with confidence intervals across full data
        and subgroups.

    """

    def predict_dist(
        self,
        X: pd.DataFrame | npt.NDArray,
        model: Any | None = None,
        outcome: str | None = None,
    ) -> Any:
        """
        Predict the full predictive distribution for samples in X.

        Parameters
        ----------
        X : pandas.DataFrame or numpy.ndarray
            Features dataset of shape (n_samples, n_features).
        model : object, optional
            Fitted model instance. If None, resolved via `outcome` or `fitted_models`.
        outcome : str, optional
            Outcome key to look up in `self.fitted_models`.

        Returns
        -------
        Any
            The distribution object returned by the resolved model's
            `predict_dist` method (e.g. an `ngboost.distns.Normal` or
            `ordboost.distributions.ContinuousPredictiveDistribution`).

        Raises
        ------
        AttributeError
            If the resolved model does not implement a `predict_dist` method.

        """
        target_model = self._get_model(model, outcome)
        if not hasattr(target_model, "predict_dist"):
            raise AttributeError(
                "The underlying model does not implement 'predict_dist'."
            )
        with limit_threads(self.n_threads):
            return target_model.predict_dist(X)

    def _get_predictions(
        self,
        X: pd.DataFrame | npt.NDArray,
        target_model: Any,
        metrics: list[str],
    ) -> PredictionBundle:
        """
        Resolve point predictions, and a full predictive distribution when
        needed, used to compute the requested metrics.

        Parameters
        ----------
        X : pandas.DataFrame or numpy.ndarray
            Features dataset of shape (n_samples, n_features).
        target_model : object
            The resolved, fitted model to predict with.
        metrics : list of str
            The metric names being evaluated. If any requires a
            `predict_dist` response method (e.g. crps), `predict_dist(X)`
            is also called.

        Returns
        -------
        PredictionBundle
            Bundle carrying point predictions and, when needed, the full
            predictive distribution.

        """
        needs_dist = any(
            MetricRegistry.get(m).response_method == "predict_dist" for m in metrics
        )
        point = self.predict(X, model=target_model)
        dist = self.predict_dist(X, model=target_model) if needs_dist else None
        return PredictionBundle(point=point, dist=dist)
