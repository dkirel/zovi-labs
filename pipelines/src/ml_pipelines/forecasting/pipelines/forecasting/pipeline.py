from kedro.pipeline import Pipeline, node, pipeline

from ml_pipelines.forecasting.pipelines.forecasting import nodes as n


def create_pipeline(**kwargs: object) -> Pipeline:
    return pipeline(
        [
            node(
                n.fit_and_forecast,
                inputs=["history", "future_features", "parameters"],
                outputs=["raw_forecasts", "forecast_failures", "forecast_fitted"],
                name="fit_and_forecast",
            ),
            node(
                n.reconcile_forecasts,
                inputs=[
                    "raw_forecasts",
                    "forecast_fitted",
                    "leaderboard",
                    "reconciliation_leaderboard",
                    "summing_matrix",
                    "hierarchy_tags",
                    "parameters",
                ],
                outputs="reconciled_forecasts",
                name="reconcile_forecasts",
            ),
            node(
                n.assemble_forecasts,
                inputs=[
                    "raw_forecasts",
                    "reconciled_forecasts",
                    "leaderboard",
                    "history",
                    "parameters",
                ],
                outputs="forecasts",
                name="assemble_forecasts",
            ),
        ]
    )
