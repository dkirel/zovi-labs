from kedro.pipeline import Pipeline, node, pipeline

from ml_pipelines.forecasting.pipelines.diagnostics import nodes as n


def create_pipeline(**kwargs: object) -> Pipeline:
    return pipeline(
        [
            node(
                n.compute_series_diagnostics,
                inputs=["history", "ingestion_report", "parameters"],
                outputs="series_diagnostics_base",
                name="compute_series_diagnostics",
            ),
            node(
                n.compute_feature_correlations,
                inputs=["history", "parameters"],
                outputs="feature_correlations",
                name="compute_feature_correlations",
            ),
            node(
                n.recommend_models,
                inputs=["series_diagnostics_base", "feature_correlations", "parameters"],
                outputs="series_diagnostics",
                name="recommend_models",
            ),
            node(
                n.plot_diagnostics,
                inputs=["series_diagnostics", "parameters"],
                outputs="diagnostics_plots",
                name="plot_diagnostics",
            ),
        ]
    )
