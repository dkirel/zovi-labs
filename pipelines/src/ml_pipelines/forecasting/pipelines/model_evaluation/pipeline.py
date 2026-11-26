from kedro.pipeline import Pipeline, node, pipeline

from ml_pipelines.forecasting.pipelines.model_evaluation import nodes as n


def create_pipeline(**kwargs: object) -> Pipeline:
    return pipeline(
        [
            node(
                n.run_backtests,
                inputs=["history", "parameters"],
                outputs=["backtest_forecasts", "backtest_failures", "backtest_fitted"],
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
            node(
                n.reconcile_backtests,
                inputs=[
                    "backtest_forecasts",
                    "backtest_fitted",
                    "leaderboard",
                    "summing_matrix",
                    "hierarchy_tags",
                    "parameters",
                ],
                outputs=["reconciled_backtests", "reconciliation_failures"],
                name="reconcile_backtests",
            ),
            node(
                n.compute_reconciliation_metrics,
                inputs=["reconciled_backtests", "history", "parameters"],
                outputs="reconciliation_metrics",
                name="compute_reconciliation_metrics",
            ),
            node(
                n.build_reconciliation_leaderboard,
                inputs=["reconciliation_metrics", "parameters"],
                outputs="reconciliation_leaderboard",
                name="build_reconciliation_leaderboard",
            ),
        ]
    )
