from app.data.profiling import DatasetProfiler


def test_profiler_counts_rows_columns_and_types(valid_frame):
    profile = DatasetProfiler().profile(valid_frame)
    assert profile["row_count"] == len(valid_frame)
    assert profile["column_count"] == len(valid_frame.columns)
    assert "amount" in profile["numeric_columns"]
    assert "merchant_category" in profile["categorical_columns"]
