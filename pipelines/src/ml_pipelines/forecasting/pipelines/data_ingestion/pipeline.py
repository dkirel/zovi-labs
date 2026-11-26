from kedro.pipeline import Pipeline, node, pipeline

from ml_pipelines.forecasting.pipelines.data_ingestion import nodes as n


def create_pipeline(**kwargs: object) -> Pipeline:
    return pipeline(
        [
            node(
                n.validate_inputs,
                inputs=["raw_target", "raw_features", "parameters"],
                outputs=["validated_target", "validated_features"],
                name="validate_inputs",
            ),
            node(
                n.trim_leading_zeros,
                inputs=["validated_target", "parameters"],
                outputs=["trimmed_target", "trim_report"],
                name="trim_leading_zeros",
            ),
            node(
                n.fill_gaps,
                inputs=["trimmed_target", "validated_features", "parameters"],
                outputs=["gap_filled_history", "gap_report"],
                name="fill_gaps",
            ),
            node(
                n.resample_to_frequency,
                inputs=["gap_filled_history", "validated_features", "parameters"],
                outputs=["resampled_history", "resampled_features", "resample_report"],
                name="resample_to_frequency",
            ),
            node(
                n.enforce_history_window,
                inputs=["resampled_history", "parameters"],
                outputs=["windowed_history", "history_report"],
                name="enforce_history_window",
            ),
            node(
                n.build_hierarchy,
                inputs=["windowed_history", "raw_series_meta", "parameters"],
                outputs=["history", "hierarchy_tags", "summing_matrix"],
                name="build_hierarchy",
            ),
            node(
                n.build_future_features,
                inputs=[
                    "history",
                    "resampled_features",
                    "raw_series_meta",
                    "gap_report",
                    "parameters",
                ],
                outputs="future_features",
                name="build_future_features",
            ),
            node(
                n.build_ingestion_report,
                inputs=["trim_report", "gap_report", "resample_report", "history_report"],
                outputs="ingestion_report",
                name="build_ingestion_report",
            ),
        ]
    )
