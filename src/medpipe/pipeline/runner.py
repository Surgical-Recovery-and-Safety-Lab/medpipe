import time
from typing import Any, ClassVar

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.calibration import CalibratedClassifierCV, FrozenEstimator
from sklearn.model_selection import (
    BaseCrossValidator,
    GridSearchCV,
    GroupKFold,
    KFold,
    LeaveOneGroupOut,
    StratifiedGroupKFold,
    StratifiedKFold,
    cross_validate,
)
from sklearn.pipeline import Pipeline

from medpipe.metrics.core import build_scorers
from medpipe.models.registry import ModelRegistry
from medpipe.pipeline.estimator import DistributionalPipeline
from medpipe.pipeline.orchestrator import MedpipeOrchestrator
from medpipe.utils.logger import get_console_logger
from medpipe.utils.threads import limit_threads


class BaseRunner:
    """
    Shared execution engine for training, hyperparameter tuning, and
    persisting outcome models, independent of outcome type.

    Handles instantiating estimators via the ModelRegistry, running
    GridSearchCV or standard cross-validation, and persisting the finalized
    models to the run directory. Outcome-type-specific behavior (CV splitter
    selection, the fitted pipeline's final step name and class, the default
    metrics fallback, and any post-hoc adjustment of the fitted pipeline) is
    provided by subclasses via the `_final_step_name`, `_pipeline_cls`, and
    `_default_metrics` class attributes and the `_create_cv_splitter` and
    `_postfit` hook methods.

    Parameters
    ----------
    orchestrator : MedpipeOrchestrator
        The configured orchestrator instance, providing resolved configurations,
        preprocessing pipelines, and the execution run directory.

    Attributes
    ----------
    orchestrator : MedpipeOrchestrator
        Orchestrator instance driving the environment state.
    logger : logging.Logger
        Logger instance for the runner.
    fitted_models : Dict[str, Any]
        Dictionary storing the finalized models, keyed by outcome name.

    Methods
    -------
    fit_outcome(outcome, X_train, y_train, X_recal=None, y_recal=None,
    groups_train=None)
        Trains and optionally post-processes a model for a single outcome.
    run(X_train, y_train_df, X_recal=None, y_recal_df=None, groups_train=None)
        Executes the pipelines for all configured target outcomes.

    """

    _final_step_name: ClassVar[str]
    _pipeline_cls: ClassVar[type[Pipeline]] = Pipeline
    _default_metrics: ClassVar[list[str]]

    def __init__(self, orchestrator: MedpipeOrchestrator) -> None:
        self.orchestrator = orchestrator
        self.logger = get_console_logger("medpipe.runner")
        self.fitted_models: dict[str, Any] = {}

    def _instantiate_estimator(
        self, algo_name: str, params: dict[str, Any]
    ) -> BaseEstimator:
        """
        Instantiates an estimator using the ModelRegistry.

        Parameters
        ----------
        algo_name : str
            The lookup name for the algorithm in the ModelRegistry.
        params : Dict[str, Any]
            The hyperparameters to initialize the estimator with.

        Returns
        -------
        BaseEstimator
            The un-fitted scikit-learn estimator.

        """
        estimator_class = ModelRegistry.get(algo_name)

        # Filter out hyperparameters that are lists/tuples if we are doing GridSearch
        # Initial instantiation should only use scalar/default values if available
        init_params = {
            k: (v[0] if isinstance(v, (list, tuple)) else v) for k, v in params.items()
        }

        estimator = estimator_class(**init_params)
        self.logger.info(
            f"Estimator {estimator_class.__name__} successfully instantiated"
        )
        self.logger.debug(f"Estimator instantiated with parameters {init_params}")

        return estimator

    def _create_cv_splitter(
        self,
        strategy: str,
        n_splits: int | None,
        random_state: int | None,
        shuffle: bool = True,
    ) -> BaseCrossValidator:
        """
        Instantiates the appropriate cross-validation splitter.

        Subclasses must implement this to return a splitter suited to their
        outcome type (e.g. stratified splitters for classification, plain
        K-fold splitters for regression).

        Parameters
        ----------
        strategy : {'random', 'group', 'loso'}
            The CV strategy to employ. The 'loso' strategy holds out one
            group per fold (leave-one-group-out).
        n_splits : int | None
            The number of cross-validation folds. Ignored by the 'loso'
            strategy, which has one fold per group.
        random_state : int | None
            The random seed for reproducibility. Only used when `shuffle` is
            True, since scikit-learn rejects a seed for unshuffled splitters.
        shuffle : bool, default=True
            Whether to shuffle the samples before splitting into folds.
            Ignored by the 'loso' strategy.

        Returns
        -------
        BaseCrossValidator
            The instantiated cross-validation splitter object.

        Raises
        ------
        ValueError
            If an unsupported strategy is provided.

        """
        raise NotImplementedError

    def _save_model(self, model: Any, outcome: str) -> None:
        """
        Saves the fitted model to the orchestrator's run directory.

        Parameters
        ----------
        model : Any
            The finalized, fully fitted model.
        outcome : str
            The name of the outcome, used to name the saved file.

        """
        save_dir = self.orchestrator.run_dir / "models"
        save_dir.mkdir(exist_ok=True, parents=True)

        file_path = save_dir / f"{outcome}_model.joblib"
        joblib.dump(model, file_path, compress=3)
        self.logger.info(f"[{outcome}] Model saved to {file_path}")

    def _save_final_models(self) -> None:
        """
        Saves the complete dictionary of fitted outcome models into a single
        file in the models directory for downstream evaluation.

        """
        save_dir = self.orchestrator.run_dir / "models"
        save_dir.mkdir(exist_ok=True, parents=True)

        project_name = self.orchestrator.config.meta.project_name
        models_path = save_dir / f"{project_name}_fitted.joblib"
        joblib.dump(self.fitted_models, models_path, compress=3)
        self.logger.info(f"Fitted final models saved to {models_path}")

    def _save_cv_results(
        self,
        outcome: str,
        cv_results_df: pd.DataFrame,
        best_index: int | None = None,
    ) -> None:
        """
        Save cross-validation results to disk in the artifacts directory.

        Exports a detailed fold-level CSV file for spreadsheet auditing alongside
        a JSON file containing summary statistics (mean and standard deviation)
        for each test evaluation metric. For the results of a grid search, the
        summary is the one of the selected hyperparameters.

        Parameters
        ----------
        outcome : str
            The name of the outcome being evaluated.
        cv_results_df : pd.DataFrame
            DataFrame containing fold-by-fold cross-validation metrics and timing
            information derived from scikit-learn's `cross_validate` or `GridSearchCV`.
        best_index : int, optional
            Row of `cv_results_df` of the selected hyperparameters when the results
            come from `GridSearchCV`. Leave as None for `cross_validate` results.

        Returns
        -------
        None

        """
        artifacts_dir = self.orchestrator.run_dir / "CV"
        artifacts_dir.mkdir(exist_ok=True, parents=True)

        # Save detailed fold-level CSV
        csv_path = artifacts_dir / f"{outcome}_cv_results.csv"
        cv_results_df.to_csv(csv_path, index=False)
        self.logger.info(f"[{outcome}] Detailed CV results saved to {csv_path}")

        # Extract and save summary report (mean ± std dev for test scores)
        summary = {}
        if best_index is not None:
            # GridSearchCV results hold one row per candidate, with the mean and
            # standard deviation over the folds already computed
            best = cv_results_df.iloc[int(best_index)]
            for col in cv_results_df.columns:
                if col.startswith("mean_test_"):
                    metric_name = col.removeprefix("mean_test_")
                    summary[metric_name] = {
                        "mean": float(best[col]),
                        "std": float(best[f"std_test_{metric_name}"]),
                    }
        else:
            for col in cv_results_df.columns:
                if col.startswith("test_"):
                    metric_name = col.replace("test_", "")
                    summary[metric_name] = {
                        "mean": float(cv_results_df[col].mean()),
                        "std": float(cv_results_df[col].std()),
                    }

        json_path = self.orchestrator.artifact_manager.save_json(
            summary, artifacts_dir, f"{outcome}_cv_summary.json"
        )
        self.logger.info(f"[{outcome}] CV summary saved to {json_path}")

    def _train_model_cv(
        self,
        outcome: str,
        pipeline: Pipeline,
        hyperparams: dict,
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        cv_splitter: BaseCrossValidator,
        groups_train: np.ndarray | None,
    ) -> Pipeline:
        """
        Handles hyperparameter tuning via GridSearchCV or standard cross-validation.

        Parameters
        ----------
        outcome : str
            The name of the outcome being modeled.
        pipeline : sklearn.pipeline.Pipeline
            The base pipeline containing the preprocessor and estimator.
        hyperparams : dict
            A dictionary of hyperparameters to apply or search over.
        X_train : pd.DataFrame
            The training feature set.
        y_train : np.ndarray
            The 1D training target labels.
        cv_splitter : BaseCrossValidator
            The cross-validation splitting strategy object.
        groups_train : Optional[np.ndarray]
            Group labels for the training set, used for group-based
            cross-validation splits.

        Returns
        -------
        sklearn.pipeline.Pipeline
            The best fitted pipeline after cross-validation or grid search.

        Raises
        ------
        ValueError
            If `groups_train` is None when the strategy is 'group' or 'loso'.

        """
        # Retrieve the list of metrics from the configuration safely
        try:
            configured_metrics = (
                self.orchestrator.config.workflow.evaluation.metrics.metrics
            )
        except AttributeError:
            configured_metrics = self._default_metrics

        n_jobs = self.orchestrator.config.workflow.n_jobs
        cv_cfg = self.orchestrator.config.workflow.validation.cross_validation
        assert cv_cfg

        if cv_cfg.strategy in ("group", "loso") and groups_train is None:
            raise ValueError(
                f"The 'groups' parameter should not be None for the "
                f"'{cv_cfg.strategy}' strategy"
            )

        scorers_dict = build_scorers(configured_metrics)

        self.logger.debug(
            f"[{outcome}] Cross-validation input dimensions - "
            f"X_train: {X_train.shape}, y_train: {y_train.shape}, "
            f"Positives: {int(np.sum(y_train))}"
        )
        if groups_train is not None:
            unique_groups = len(np.unique(groups_train))
            self.logger.debug(
                f"[{outcome}] Group CV enabled with {unique_groups} unique "
                "group identifiers."
            )

        self.logger.debug(
            f"[{outcome}] Active metrics scorers: {list(scorers_dict.keys())}"
        )

        if cv_cfg.grid_search:
            self.logger.info(f"[{outcome}] Running GridSearchCV tuning.")

            pipeline_params = {
                f"{self._final_step_name}__{k}": (
                    v if isinstance(v, (list, tuple)) else [v]
                )
                for k, v in hyperparams.items()
            }

            self.logger.debug(
                f"[{outcome}] GridSearchCV parameter grid: {pipeline_params}"
            )
            self.logger.debug(
                f"[{outcome}] GridSearchCV parallel jobs number: {n_jobs}"
            )
            search = GridSearchCV(
                estimator=pipeline,
                param_grid=pipeline_params,
                cv=cv_splitter,
                scoring=scorers_dict,
                refit=configured_metrics[0],  # type: ignore
                n_jobs=n_jobs,
            )
            search.fit(X_train, y_train, groups=groups_train)

            # Convert search results to DataFrame & save artifacts
            cv_results_df = pd.DataFrame(search.cv_results_)
            self._save_cv_results(outcome, cv_results_df, best_index=search.best_index_)

            self.logger.debug(
                f"[{outcome}] GridSearchCV best index: {search.best_index_} | "
                f"Best score ({configured_metrics[0]}): {search.best_score_:.4f} | "
                f"Best parameters: {search.best_params_}"
            )
            return search.best_estimator_

        else:
            self.logger.info(f"[{outcome}] Running standard cross-validation.")

            self.logger.debug(
                f"[{outcome}] Cross-validation parallel jobs number: {n_jobs}"
            )
            results = cross_validate(
                estimator=pipeline,
                X=X_train,
                y=y_train,
                groups=groups_train,
                cv=cv_splitter,
                scoring=scorers_dict,
                n_jobs=n_jobs,
            )

            # Convert cross_validate dict to DataFrame & save artifacts
            cv_results_df = pd.DataFrame(results)
            self._save_cv_results(outcome, cv_results_df)

            # Debug log per-fold metric breakdown
            for col in cv_results_df.columns:
                if col.startswith("test_"):
                    scores = cv_results_df[col].to_numpy()
                    self.logger.debug(
                        f"[{outcome}] Fold scores for '{col}': "
                        f"{np.round(scores, 4).tolist()}"
                    )

            self.logger.info(
                f"[{outcome}] Fitting final base pipeline on full training data."
            )
            return pipeline.fit(X_train, y_train)

    def _postfit(
        self,
        outcome: str,
        best_pipeline: Pipeline,
        model_config: dict,
        X_recal: pd.DataFrame | None,
        y_recal: np.ndarray | None,
    ) -> Any:
        """
        Hook for outcome-type-specific post-processing of the fitted pipeline
        (e.g. classifier recalibration). Default is a no-op passthrough.

        Parameters
        ----------
        outcome : str
            The name of the outcome being modeled.
        best_pipeline : sklearn.pipeline.Pipeline
            The fitted base pipeline.
        model_config : dict
            The configuration dictionary for the specific outcome.
        X_recal : pd.DataFrame or None
            The recalibration feature set, if available.
        y_recal : np.ndarray or None
            The 1D recalibration target labels, if available.

        Returns
        -------
        Any
            The final model to persist and evaluate.

        """
        return best_pipeline

    def fit_outcome(
        self,
        outcome: str,
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        X_recal: pd.DataFrame | None = None,
        y_recal: np.ndarray | None = None,
        groups_train: np.ndarray | None = None,
    ) -> Any:
        """
        Trains and optionally post-processes a model for a single outcome.

        Parameters
        ----------
        outcome : str
            The name of the outcome being modeled.
        X_train : pd.DataFrame
            The training feature set.
        y_train : np.ndarray
            The 1D training target labels.
        X_recal : Optional[pd.DataFrame], default=None
            The recalibration feature set.
        y_recal : Optional[np.ndarray], default=None
            The 1D recalibration target labels.
        groups_train : Optional[np.ndarray], default=None
            Group labels for the training set, required if strategy is 'group'.

        Returns
        -------
        Any
            The fully trained model ready for evaluation.

        Raises
        ------
        ValueError
            If no algorithm is specified for an outcome

        """
        self.logger.info(f"--- Starting execution for outcome: {outcome} ---")

        model_config = self.orchestrator.config.resolved_models[outcome]
        algo_name = model_config.algorithm

        if not algo_name:
            raise ValueError(f"No algorithm specified for outcome: {outcome}")

        hyperparams = model_config.hyperparameters

        # 1. Build Base Pipeline
        preprocessor = self.orchestrator.build_preprocessor()
        estimator = self._instantiate_estimator(algo_name, hyperparams)

        steps = []
        if preprocessor is not None:
            steps.append(("preprocessor", preprocessor))
        steps.append((self._final_step_name, estimator))
        pipeline = self._pipeline_cls(steps)

        # 2. Configure Cross-Validation
        cv_config = self.orchestrator.config.workflow.validation.cross_validation

        # 3-4. Training and post-hoc adjustment, with the native thread
        # pools capped: an uncapped OpenMP estimator in the main process
        # can be many times slower than a single-threaded one.
        n_threads = self.orchestrator.config.workflow.n_threads
        self.logger.debug(f"[{outcome}] Main process thread limit: {n_threads}")
        with limit_threads(n_threads):
            # 3. Training Loop
            if self.orchestrator.config.meta.run_mode in ["audit", "cv"]:
                assert cv_config
                assert cv_config.strategy == "loso" or cv_config.n_splits

                cv_splitter = self._create_cv_splitter(
                    strategy=cv_config.strategy,
                    n_splits=cv_config.n_splits,
                    random_state=self.orchestrator.config.workflow.random_state,
                    shuffle=True if cv_config.shuffle is None else cv_config.shuffle,
                )
                self.logger.debug(
                    f"[{outcome}] CV {type(cv_splitter).__name__} "
                    f"with arguments {cv_splitter.__dict__}"
                )
                best_pipeline = self._train_model_cv(
                    outcome=outcome,
                    pipeline=pipeline,
                    hyperparams=hyperparams,
                    X_train=X_train,
                    y_train=y_train,
                    groups_train=groups_train,
                    cv_splitter=cv_splitter,
                )
            else:
                self.logger.debug(f"[{outcome}] Fitting without any CV")
                best_pipeline = pipeline.fit(X_train, y_train)

            # 4. Optional Post-Hoc Adjustment
            final_model = self._postfit(
                outcome=outcome,
                best_pipeline=best_pipeline,
                model_config=model_config.model_dump(),
                X_recal=X_recal,
                y_recal=y_recal,
            )

        # 5. Save and Return
        self._save_model(final_model, outcome)
        self.logger.info(f"--- Finished execution for outcome: {outcome} ---")
        return final_model

    def run(
        self,
        X_train: pd.DataFrame,
        y_train_df: pd.DataFrame,
        X_recal: pd.DataFrame | None = None,
        y_recal_df: pd.DataFrame | None = None,
        groups_train: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """
        Executes the pipelines for all configured target outcomes.

        Parameters
        ----------
        X_train : pd.DataFrame
            The training feature set.
        y_train_df : pd.DataFrame
            The training targets DataFrame (can contain multiple outcome columns).
        X_recal : Optional[pd.DataFrame], default=None
            The recalibration feature set.
        y_recal_df : Optional[pd.DataFrame], default=None
            The recalibration targets DataFrame.
        groups_train : Optional[np.ndarray], default=None
            Group labels for the training set.

        Returns
        -------
        Dict[str, Any]
            A dictionary mapping outcome names to their finalized, fitted models.

        """
        outcomes = self.orchestrator.config.data.outcomes
        self.logger.debug(f"Starting fitting of {len(outcomes)} models.")

        for outcome in outcomes:
            # We assume y_train_df columns correspond to the requested outcomes
            fit_start_time = time.perf_counter()

            y_train = y_train_df[outcome].to_numpy().ravel()

            y_recal = None
            if y_recal_df is not None and outcome in y_recal_df.columns:
                y_recal = y_recal_df[outcome].to_numpy().ravel()

            final_model = self.fit_outcome(
                outcome=outcome,
                X_train=X_train,
                y_train=y_train,
                X_recal=X_recal,
                y_recal=y_recal,
                groups_train=groups_train,
            )

            self.fitted_models[outcome] = final_model

            fit_duration = time.perf_counter() - fit_start_time
            self.logger.debug(
                f"[{outcome}] Fitting completed in {fit_duration:.2f} seconds."
            )

        # Save final models dictionary
        self._save_final_models()

        return self.fitted_models


class MedpipeClassifierRunner(BaseRunner):
    """
    Executes the training, hyperparameter tuning, and optional recalibration loops
    for binary classification outcomes.

    The runner acts purely as an execution engine. It requests instantiated
    preprocessing pipelines from the orchestrator, initializes models via the
    ModelRegistry, handles GridSearchCV or standard cross-validation, applies
    post-hoc calibration, and persists the finalized models to the run directory.

    Parameters
    ----------
    orchestrator : MedpipeOrchestrator
        The configured orchestrator instance, providing resolved configurations,
        preprocessing pipelines, and the execution run directory.

    Attributes
    ----------
    orchestrator : MedpipeOrchestrator
        Orchestrator instance driving the environment state.
    logger : logging.Logger
        Logger instance for the runner.
    fitted_models : Dict[str, Union[Pipeline, CalibratedClassifierCV]]
        Dictionary storing the finalized models, keyed by outcome name.

    Methods
    -------
    fit_outcome(outcome, X_train, y_train, X_recal=None, y_recal=None,
    groups_train=None)
        Trains, evaluates, and optionally calibrates a model for a single outcome.
    run(X_train, y_train_df, X_recal=None, y_recal_df=None, groups_train=None)
        Executes the pipelines for all configured target outcomes.

    """

    _final_step_name: ClassVar[str] = "classifier"
    _default_metrics: ClassVar[list[str]] = ["roc_auc"]

    def _create_cv_splitter(
        self,
        strategy: str,
        n_splits: int | None,
        random_state: int | None,
        shuffle: bool = True,
    ) -> StratifiedKFold | StratifiedGroupKFold | LeaveOneGroupOut:
        """
        Instantiates the appropriate cross-validation splitter.

        Parameters
        ----------
        strategy : {'random', 'group', 'loso'}
            The CV strategy to employ. The 'loso' strategy holds out one
            group per fold (leave-one-group-out).
        n_splits : int | None
            The number of cross-validation folds. Ignored by the 'loso'
            strategy, which has one fold per group.
        random_state : int | None
            The random seed for reproducibility. Only used when `shuffle` is
            True, since scikit-learn rejects a seed for unshuffled splitters.
        shuffle : bool, default=True
            Whether to shuffle the samples before splitting into folds.
            Ignored by the 'loso' strategy.

        Returns
        -------
        Union[StratifiedKFold, StratifiedGroupKFold, LeaveOneGroupOut]
            The instantiated cross-validation splitter object.

        Raises
        ------
        ValueError
            If an unsupported strategy is provided.

        """
        seed = random_state if shuffle else None
        if strategy == "random":
            return StratifiedKFold(
                n_splits=n_splits, shuffle=shuffle, random_state=seed
            )
        elif strategy == "group":
            return StratifiedGroupKFold(
                n_splits=n_splits, shuffle=shuffle, random_state=seed
            )
        elif strategy == "loso":
            return LeaveOneGroupOut()
        else:
            raise ValueError(
                f"Strategy must be 'random', 'group' or 'loso', got {strategy}"
            )

    def _calibrate_model(
        self,
        outcome: str,
        best_pipeline: Pipeline,
        model_config: dict,
        X_recal: pd.DataFrame | None,
        y_recal: np.ndarray | None,
    ) -> Pipeline | CalibratedClassifierCV:
        """
        Wraps the model in a FrozenEstimator and fits a calibrator if holdout
        data exists.

        Parameters
        ----------
        outcome : str
            The name of the outcome being modeled.
        best_pipeline : sklearn.pipeline.Pipeline
            The fitted base pipeline to be calibrated.
        model_config : dict
            The configuration dictionary for the specific outcome, containing
            recalibration settings.
        X_recal : pd.DataFrame or None
            The recalibration feature set. Can be None if recalibration
            is not performed.
        y_recal : np.ndarray or None
            The 1D recalibration target labels. Can be None if recalibration
            is not performed.

        Returns
        -------
        Union[sklearn.pipeline.Pipeline, sklearn.calibration.CalibratedClassifierCV]
            The calibrated model if recalibration was performed, otherwise
            the original fitted pipeline.

        """
        recal_config = model_config.get("recalibration")
        recal_flag = False

        if recal_config is not None:
            recal_flag = recal_config["recalibrate"]

        if X_recal is not None and not X_recal.empty and recal_flag:
            assert recal_config is not None  # Avoid diagnostic error
            assert y_recal is not None  # Avoid diagnostic error
            self.logger.info(f"[{outcome}] Fitting recalibrator on holdout dataset.")
            self.logger.debug(
                f"[{outcome}] Recalibration dataset shape: {X_recal.shape} | "
                f"Positives: {int(np.sum(y_recal))} ({np.mean(y_recal):.2%})"
            )
            calibrator_method = recal_config.get("method")

            self.logger.debug(f"[{outcome}] Recalibration methhod {calibrator_method}")
            calibrator = CalibratedClassifierCV(
                estimator=FrozenEstimator(best_pipeline),
                cv=2,
                method=calibrator_method,
            )
            return calibrator.fit(X_recal, y_recal)

        else:
            self.logger.info(
                f"[{outcome}] Skipping recalibration (missing dataset or "
                "configuration)."
            )
            self.logger.debug(
                f"[{outcome}] Skipping recalibration "
                f"(X_recal present: {X_recal is not None}, "
                f"Config present: {recal_config is not None}, "
                f"Recalibration flag: {recal_flag})."
            )
            return best_pipeline

    def _postfit(
        self,
        outcome: str,
        best_pipeline: Pipeline,
        model_config: dict,
        X_recal: pd.DataFrame | None,
        y_recal: np.ndarray | None,
    ) -> Pipeline | CalibratedClassifierCV:
        """
        Applies optional post-hoc probability recalibration.

        Parameters
        ----------
        outcome : str
            The name of the outcome being modeled.
        best_pipeline : sklearn.pipeline.Pipeline
            The fitted base pipeline.
        model_config : dict
            The configuration dictionary for the specific outcome, containing
            recalibration settings.
        X_recal : pd.DataFrame or None
            The recalibration feature set, if available.
        y_recal : np.ndarray or None
            The 1D recalibration target labels, if available.

        Returns
        -------
        Union[sklearn.pipeline.Pipeline, sklearn.calibration.CalibratedClassifierCV]
            The calibrated model if recalibration was performed, otherwise
            the original fitted pipeline.

        """
        return self._calibrate_model(
            outcome=outcome,
            best_pipeline=best_pipeline,
            model_config=model_config,
            X_recal=X_recal,
            y_recal=y_recal,
        )


class MedpipeRegressorRunner(BaseRunner):
    """
    Executes the training and hyperparameter tuning loops for regression
    outcomes.

    Fitted pipelines are built as `DistributionalPipeline` instances so that
    distributional estimators (e.g. NGBoost, OrdBoost) expose a unified
    `predict_dist` method. Post-hoc recalibration is not supported on the
    regression track, so `fit_outcome` returns the best fitted pipeline
    unchanged.

    Parameters
    ----------
    orchestrator : MedpipeOrchestrator
        The configured orchestrator instance, providing resolved configurations,
        preprocessing pipelines, and the execution run directory.

    Attributes
    ----------
    orchestrator : MedpipeOrchestrator
        Orchestrator instance driving the environment state.
    logger : logging.Logger
        Logger instance for the runner.
    fitted_models : Dict[str, DistributionalPipeline]
        Dictionary storing the finalized models, keyed by outcome name.

    Methods
    -------
    fit_outcome(outcome, X_train, y_train, X_recal=None, y_recal=None,
    groups_train=None)
        Trains a model for a single outcome.
    run(X_train, y_train_df, X_recal=None, y_recal_df=None, groups_train=None)
        Executes the pipelines for all configured target outcomes.

    """

    _final_step_name: ClassVar[str] = "regressor"
    _pipeline_cls: ClassVar[type[Pipeline]] = DistributionalPipeline
    _default_metrics: ClassVar[list[str]] = ["rmse"]

    def _create_cv_splitter(
        self,
        strategy: str,
        n_splits: int | None,
        random_state: int | None,
        shuffle: bool = True,
    ) -> KFold | GroupKFold | LeaveOneGroupOut:
        """
        Instantiates the appropriate cross-validation splitter.

        Parameters
        ----------
        strategy : {'random', 'group', 'loso'}
            The CV strategy to employ. The 'loso' strategy holds out one
            group per fold (leave-one-group-out).
        n_splits : int | None
            The number of cross-validation folds. Ignored by the 'loso'
            strategy, which has one fold per group.
        random_state : int | None
            The random seed for reproducibility. Only used when `shuffle` is
            True, since scikit-learn rejects a seed for unshuffled splitters.
        shuffle : bool, default=True
            Whether to shuffle the samples before splitting into folds.
            Ignored by the 'loso' strategy.

        Returns
        -------
        Union[KFold, GroupKFold, LeaveOneGroupOut]
            The instantiated cross-validation splitter object.

        Raises
        ------
        ValueError
            If an unsupported strategy is provided.

        """
        seed = random_state if shuffle else None
        if strategy == "random":
            return KFold(n_splits=n_splits, shuffle=shuffle, random_state=seed)
        elif strategy == "group":
            return GroupKFold(n_splits=n_splits, shuffle=shuffle, random_state=seed)
        elif strategy == "loso":
            return LeaveOneGroupOut()
        else:
            raise ValueError(
                f"Strategy must be 'random', 'group' or 'loso', got {strategy}"
            )
