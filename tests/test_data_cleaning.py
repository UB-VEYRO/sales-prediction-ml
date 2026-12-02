import pandas as pd
import pytest

from src import data_cleaning


@pytest.fixture
def sample_data():
    return pd.DataFrame({
        " Category ": [" Furniture ", "Technology", " Furniture "],
        "Sales": [100, 200, 100],
        "Profit": [20, -10, 20],
    })


def test_clean_data_removes_duplicates(
    sample_data, tmp_path, monkeypatch
):
    raw_file = tmp_path / "raw.csv"
    output_dir = tmp_path / "processed"

    sample_data.to_csv(raw_file, index=False)

    monkeypatch.setattr(data_cleaning, "RAW_FILE", raw_file)
    monkeypatch.setattr(data_cleaning, "PROCESSED_DIR", output_dir)
    monkeypatch.setattr(
        data_cleaning,
        "OUTPUT_FILE",
        output_dir / "cleaned.csv"
    )

    result = data_cleaning.clean_data()

    assert len(result) == 2
    assert not result.duplicated().any()


def test_clean_data_trims_whitespace(
    sample_data, tmp_path, monkeypatch
):
    raw_file = tmp_path / "raw.csv"
    output_dir = tmp_path / "processed"

    sample_data.to_csv(raw_file, index=False)

    monkeypatch.setattr(data_cleaning, "RAW_FILE", raw_file)
    monkeypatch.setattr(data_cleaning, "PROCESSED_DIR", output_dir)
    monkeypatch.setattr(
        data_cleaning,
        "OUTPUT_FILE",
        output_dir / "cleaned.csv"
    )

    result = data_cleaning.clean_data()

    assert "Category" in result.columns
    assert " Furniture " not in result["Category"].values


def test_negative_profit_is_retained(
    sample_data, tmp_path, monkeypatch
):
    raw_file = tmp_path / "raw.csv"
    output_dir = tmp_path / "processed"

    sample_data.to_csv(raw_file, index=False)

    monkeypatch.setattr(data_cleaning, "RAW_FILE", raw_file)
    monkeypatch.setattr(data_cleaning, "PROCESSED_DIR", output_dir)
    monkeypatch.setattr(
        data_cleaning,
        "OUTPUT_FILE",
        output_dir / "cleaned.csv"
    )

    result = data_cleaning.clean_data()

    assert (result["Profit"] < 0).any()


def test_invalid_sales_are_rejected(
    sample_data, tmp_path, monkeypatch
):
    sample_data.loc[0, "Sales"] = 0

    raw_file = tmp_path / "raw.csv"
    output_dir = tmp_path / "processed"

    sample_data.to_csv(raw_file, index=False)

    monkeypatch.setattr(data_cleaning, "RAW_FILE", raw_file)
    monkeypatch.setattr(data_cleaning, "PROCESSED_DIR", output_dir)
    monkeypatch.setattr(
        data_cleaning,
        "OUTPUT_FILE",
        output_dir / "cleaned.csv"
    )

    with pytest.raises(ValueError):
        data_cleaning.clean_data()
