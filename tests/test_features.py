import numpy as np
import pandas as pd

from src.features.pipeline import preprocess, safe_ratio


def test_invalid_ratio_inputs_are_missing():
    numerator = pd.Series([2, 1, -1, 1, 3, np.inf])
    denominator = pd.Series([4, 0, 2, -1, 2, 1])
    result = safe_ratio(numerator, denominator, unit_interval=True)
    assert result.iloc[0] == 0.5
    assert result.iloc[1:].isna().all()


def test_preprocessing_fits_only_training_and_accepts_unseen_labels():
    train = pd.DataFrame({"num": [1.0, 3.0, np.nan], "cat": ["a", "b", np.nan]})
    validation = pd.DataFrame({"num": [900.0], "cat": ["new"]})
    transformer = preprocess(train, linear=True).fit(train)
    imputer = transformer.named_transformers_["numeric"].named_steps["simpleimputer"]
    assert imputer.statistics_.tolist() == [2.0]
    encoded = transformer.transform(validation).toarray()
    assert np.all(encoded[0, -3:] == 0)
