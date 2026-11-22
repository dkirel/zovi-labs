from kedro.pipeline import Pipeline, node, pipeline

from forecasting.pipelines.model_evaluation import nodes as n


def create_pipeline(**kwargs: object) -> Pipeline:
    return pipeline(
        [
            node(
                n.run_backtests,
                inputs=["history", "parameters"],
                outputs=["backtest_forecasts", "backtest_failures"],
                name="run_backtests",
            ),
            node(
                n.compute_metrics,
                inputs=["backtest_forecasts", "history", "parameters"],
                outputs="metrics_by_window",
                name="compute_metrics",
            ),
            node(
                n.build_leaderboard,
                inputs=["metrics_by_window", "parameters"],
                outputs="leaderboard",
                name="build_leaderboard",
            ),
        ]
    )
