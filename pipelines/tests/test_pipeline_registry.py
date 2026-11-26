"""Every family and stage is registered; ``__default__`` is the union of the families."""

from ml_pipelines.pipeline_registry import FAMILIES, register_pipelines


def test_families_and_stages_are_registered() -> None:
    pipelines = register_pipelines()
    for family, create in FAMILIES.items():
        stages = create()
        assert stages
        for stage in stages:
            assert f"{family}.{stage}" in pipelines
        assert set(pipelines[family].nodes) == {n for p in stages.values() for n in p.nodes}
    default_nodes = set(pipelines["__default__"].nodes)
    assert default_nodes == {n for family in FAMILIES for n in pipelines[family].nodes}
