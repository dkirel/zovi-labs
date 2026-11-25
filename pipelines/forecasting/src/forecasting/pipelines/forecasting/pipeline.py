from kedro.pipeline import Pipeline, node, pipeline

from forecasting.pipelines.forecasting import nodes as n


def create_pipeline(**kwargs: object) -> Pipeline:
    return pipeline(
        [
            node(
                n.fit_and_forecast,
                inputs=["history", "future_features", "parameters"],
                outputs=["raw_forecasts", "forecast_failures"],
                name="fit_and_forecast",
            ),
            node(
                n.assemble_forecasts,
                inputs=["raw_forecasts", "leaderboard", "history", "parameters"],
                outputs="forecasts",
                name="assemble_forecasts",
            ),
        ]
    )
