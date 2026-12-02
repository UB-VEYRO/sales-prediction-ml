import pytest

from src import predict


def test_valid_prediction(monkeypatch, capsys):
    row = predict.df.iloc[0]

    inputs = iter([
        str(int(row["Quantity"])),
        str(float(row["Discount"])),
        str(row["Ship Mode"]),
        str(row["Segment"]),
        str(row["City"]),
        str(row["State"]),
        str(row["Region"]),
        str(row["Category"]),
        str(row["Sub-Category"]),
    ])

    monkeypatch.setattr("builtins.input", lambda _: next(inputs))

    predict.predict_sales()

    output = capsys.readouterr().out

    assert "PREDICTION RESULT" in output
    assert "Predicted Sales:" in output


def test_invalid_quantity_is_rejected(monkeypatch, capsys):
    inputs = iter(["999", "0.2"])

    monkeypatch.setattr("builtins.input", lambda _: next(inputs))

    predict.predict_sales()

    output = capsys.readouterr().out

    assert "Input error:" in output
    assert "outside the training data range" in output


def test_invalid_category_is_rejected(monkeypatch, capsys):
    row = predict.df.iloc[0]

    inputs = iter([
        str(int(row["Quantity"])),
        str(float(row["Discount"])),
        "invalid_ship_mode",
    ])

    monkeypatch.setattr("builtins.input", lambda _: next(inputs))

    predict.predict_sales()

    output = capsys.readouterr().out

    assert "Input error:" in output
    assert "Invalid Ship Mode" in output
