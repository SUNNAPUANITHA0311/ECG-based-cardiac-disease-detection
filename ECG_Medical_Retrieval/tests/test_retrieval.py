import pytest

from rag.retrieve import VALID_CLASSES, retrieve_references


@pytest.mark.parametrize("class_code", sorted(VALID_CLASSES))
def test_each_class_returns_matching_references(class_code):
    results = retrieve_references(class_code, top_k=3)
    assert results
    assert all(item["class"] == class_code for item in results)
    assert all(item["title"] and item["organization"] for item in results)
    assert all(item["url"].startswith("https://") for item in results)
    assert all(item["passage"] for item in results)


def test_top_k_limits_result_count():
    assert len(retrieve_references("MI", top_k=1)) == 1


def test_invalid_class_raises_value_error():
    with pytest.raises(ValueError):
        retrieve_references("UNKNOWN")


def test_invalid_top_k_raises_value_error():
    with pytest.raises(ValueError):
        retrieve_references("MI", top_k=0)


def test_class_filter_prevents_cross_class_results():
    results = retrieve_references("NORM", query="normal ECG", top_k=10)
    assert results
    assert {item["class"] for item in results} == {"NORM"}
