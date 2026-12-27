"""A column differing only in case from a held one is a held column where the backend folds case (#3696)."""

from typing import Any

import pytest

from mloda._testing.framework_adapter import DuckDBAdapter, FrameworkAdapter, PandasAdapter, SqliteAdapter
from mloda._testing.typed_data import TypedTestData
from mloda.provider import FeatureGroup, FeatureSet
from mloda.user import DataType, Feature, ParallelizationMode
from mloda.core.abstract_plugins.column_collision_error import ColumnCollisionError


def _group(project: Any) -> type[FeatureGroup]:
    class _AddsScore(FeatureGroup):
        @classmethod
        def calculate_feature(cls, data: Any, features: Any) -> Any:
            return project(data)

    return _AddsScore


def _run(adapter: FrameworkAdapter, project: Any, name: str) -> Any:
    framework = adapter.compute_framework()
    held = adapter.from_typed(TypedTestData({"Score": (DataType.INT64, (1, 2))}))
    instance = framework(mode=ParallelizationMode.SYNC, children_if_root=frozenset())
    if adapter.connection is not None:
        instance.set_framework_connection_object(adapter.connection)
    instance.run_calculation(_group(project), FeatureSet([Feature(name)]), location=None, data=held)
    return instance


_PROJECTIONS = [
    (DuckDBAdapter, lambda d: d.project("*, 100 AS score")),
    (SqliteAdapter, lambda d: d.select(_raw_sql="*, 100 AS score")),
]


@pytest.mark.parametrize("adapter_class,project", _PROJECTIONS)
def test_case_only_duplicate_is_a_held_column_where_names_fold(adapter_class: Any, project: Any) -> None:
    pytest.importorskip("duckdb") if adapter_class is DuckDBAdapter else None
    with adapter_class() as adapter:
        with pytest.raises(ColumnCollisionError) as raised:
            _run(adapter, project, "score")
    assert raised.value.reason == "held_column"
    assert "'score'" in str(raised.value) and "'Score'" in str(raised.value)


def test_case_only_duplicate_is_accepted_where_names_are_case_sensitive() -> None:
    with PandasAdapter() as adapter:
        assert _run(adapter, lambda d: d.assign(score=[3, 4]), "score").data is not None
