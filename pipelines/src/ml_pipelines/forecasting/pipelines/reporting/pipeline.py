from kedro.pipeline import Pipeline, node, pipeline

from ml_pipelines.forecasting.pipelines.reporting import nodes as n


def create_pipeline(**kwargs: object) -> Pipeline:
    return pipeline(
        [
            node(
                n.build_summary,
                inputs=["series_diagnostics", "leaderboard", "parameters"],
                outputs="summary",
                name="build_summary",
            ),
            node(
                n.build_reconciliation_summary,
                inputs=["reconciliation_leaderboard", "parameters"],
                outputs="reconciliation_summary",
                name="build_reconciliation_summary",
            ),
            node(
                n.headline_metrics,
                inputs=["summary", "leaderboard", "reconciliation_summary", "parameters"],
                outputs="headline_metrics",
                name="headline_metrics",
            ),
            node(
                n.combine_failures,
                inputs=["backtest_failures", "forecast_failures"],
                outputs="run_failures",
                name="combine_failures",
            ),
            node(
                n.plot_forecasts,
                inputs=["history", "forecasts", "parameters"],
                outputs="forecast_plots",
                name="plot_forecasts",
            ),
            node(
                n.plot_backtest_forecasts,
                inputs=[
                    "history",
                    "backtest_forecasts",
                    "leaderboard",
                    "reconciled_backtests",
                    "reconciliation_leaderboard",
                    "parameters",
                ],
                outputs="backtest_plots",
                name="plot_backtest_forecasts",
            ),
        ]
    )
