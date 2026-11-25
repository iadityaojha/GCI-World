import pandas as pd
import pytest

from src.data.audit import split_rows, validate_join


def test_join_matches_by_key_and_preserves_record_order():
    client = pd.DataFrame({"id": [2, 1], "value": [20, 10]})
    record = pd.DataFrame({"id": [1, 2], "label": [0, 1]})
    assert validate_join(client, record, "id").value.tolist() == [10, 20]


@pytest.mark.parametrize("keys", [[1, 1], [1, 3], [1, None]])
def test_join_rejects_invalid_keys(keys):
    with pytest.raises(ValueError):
        validate_join(pd.DataFrame({"id": keys}), pd.DataFrame({"id": [1, 2]}), "id")


def test_split_is_deterministic_disjoint_and_stratified():
    y = pd.Series([0, 1] * 50)
    dev, test = split_rows(y, 42)
    assert len(dev) == 80 and len(test) == 20
    assert set(dev).isdisjoint(test)
    assert y.iloc[test].sum() == 10
    assert (split_rows(y, 42)[0] == dev).all()
