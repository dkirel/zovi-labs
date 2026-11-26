from kedro.pipeline import Pipeline, node, pipeline

from ml_pipelines.forecasting.pipelines.data_preparation.nodes import load_source


def create_pipeline(**kwargs: object) -> Pipeline:
    return pipeline(
        [
            node(
                load_source,
                inputs="parameters",
                outputs=["raw_target", "raw_features", "raw_series_meta"],
                name="load_source",
            )
        ]
    )
