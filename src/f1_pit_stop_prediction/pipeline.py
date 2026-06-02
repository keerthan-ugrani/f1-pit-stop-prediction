"""End-to-end training pipeline."""

from __future__ import annotations

import pandas as pd

from .config import PipelineConfig
from .cv import make_cv_splits
from .data import data_quality_report, load_kaggle_data, standardize_columns, validate_schema
from .ensemble import build_ensemble_candidates
from .features import build_feature_tables, create_matrices
from .train import train_all_models
from .utils import ensure_dir, save_json, seed_everything


def run_training_pipeline(config: PipelineConfig, model_list: list[str] | None = None) -> dict[str, object]:
    """Run the full training pipeline and write Kaggle artifacts."""
    seed_everything(config.seed)
    output_dir = ensure_dir(config.output_dir)

    bundle = load_kaggle_data(config)
    validate_schema(bundle.train, bundle.test, bundle.sample_submission, config)

    train_df, test_df = standardize_columns(bundle.train, bundle.test, config)
    train_fe, test_fe, features, categorical_cols, numeric_cols = build_feature_tables(train_df, test_df, config)
    x, y, x_test, test_ids = create_matrices(train_fe, test_fe, features, config)
    splits = make_cv_splits(x, y, train_fe, config)

    oof_predictions, test_predictions, fold_score_log, model_auc_scores = train_all_models(
        x=x,
        y=y,
        x_test=x_test,
        splits=splits,
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        config=config,
        model_list=model_list,
    )

    model_scores_df = pd.DataFrame(
        {"model": list(model_auc_scores.keys()), "oof_auc": list(model_auc_scores.values())}
    ).sort_values("oof_auc", ascending=False)
    model_scores_df.to_csv(output_dir / "model_oof_scores.csv", index=False)

    oof_df = pd.DataFrame(oof_predictions)
    test_pred_df = pd.DataFrame(test_predictions)
    oof_df_with_target = oof_df.copy()
    oof_df_with_target[config.target_col] = y.values
    oof_df_with_target.to_csv(output_dir / "oof_predictions.csv", index=False)
    test_pred_df.to_csv(output_dir / "test_predictions_by_model.csv", index=False)
    oof_df.corr().to_csv(output_dir / "oof_prediction_correlation.csv")

    candidate_oof, candidate_test, candidate_scores_df, blend_weights = build_ensemble_candidates(
        oof_predictions=oof_predictions,
        test_predictions=test_predictions,
        model_auc_scores=model_auc_scores,
        y=y,
        splits=splits,
        config=config,
    )
    candidate_scores_df.to_csv(output_dir / "candidate_ensemble_scores.csv", index=False)

    best_candidate_name = str(candidate_scores_df.iloc[0]["candidate"])
    best_oof_auc = float(candidate_scores_df.iloc[0]["oof_auc"])
    final_test_pred = candidate_test[best_candidate_name]

    submission = bundle.sample_submission.copy()
    submission[config.id_col] = test_ids.values
    submission[config.target_col] = final_test_pred
    submission_path = output_dir / "submission.csv"
    submission.to_csv(submission_path, index=False)

    experiment_summary = {
        "seed": config.seed,
        "n_splits": config.n_splits,
        "cv_strategy": config.cv_strategy,
        "features_count": len(features),
        "categorical_features": categorical_cols,
        "numeric_features_count": len(numeric_cols),
        "models_trained": list(model_auc_scores.keys()),
        "best_candidate": best_candidate_name,
        "best_oof_auc": best_oof_auc,
        "blend_weights": {k: float(v) for k, v in blend_weights.items()},
        "fold_score_log": {k: [float(v) for v in values] for k, values in fold_score_log.items()},
        "data_quality": {
            "train": data_quality_report(train_df, target_col=config.target_col),
            "test": data_quality_report(test_df),
        },
    }
    save_json(experiment_summary, output_dir / "experiment_summary.json")

    return {
        "submission_path": str(submission_path),
        "best_candidate": best_candidate_name,
        "best_oof_auc": best_oof_auc,
        "model_scores": model_scores_df,
        "candidate_scores": candidate_scores_df,
    }
