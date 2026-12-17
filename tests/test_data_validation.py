import pandas as pd
import pytest

from src.data.data_loader import load_csv, load_data
from src.data.data_validation import EXPECTED_COLUMNS, assert_trainable, validate
from src.database.mysql_connection import fetch_table


def check(df, cfg):
    return validate(df, cfg["ranges"], 1000)


def test_load_csv_round_trip(df, tmp_path):
    df.to_csv(tmp_path / "d.csv", index=False)
    assert list(load_csv(tmp_path / "d.csv").columns) == EXPECTED_COLUMNS


def test_missing_file_is_not_replaced(cfg, tmp_path):
    with pytest.raises(FileNotFoundError):
        load_data(cfg, "csv", tmp_path / "absent.csv")


def test_synthetic_file_keeps_its_label(cfg, df, tmp_path):
    path = tmp_path / "SYNTHETIC_x.csv"
    df.to_csv(path, index=False)
    assert load_data(cfg, "csv", path)[1] == "synthetic"


def test_empty_file(tmp_path):
    (tmp_path / "e.csv").write_text("a,b\n")
    with pytest.raises(ValueError):
        load_csv(tmp_path / "e.csv")


def test_clean_data_and_record_count(df, cfg):
    report = check(df, cfg)
    assert report["rows"] == 300 and not report["record_count_matches"]
    assert_trainable(report)


def test_missing_and_unexpected_columns(df, cfg):
    report = check(df.drop(columns="age").assign(extra=1), cfg)
    assert report["missing_columns"] == ["age"]
    assert report["unexpected_columns"] == ["extra"]
    with pytest.raises(ValueError, match="missing columns"):
        assert_trainable(report)


def test_missing_values_and_input_unchanged(df, cfg):
    df.loc[0, "gender"] = None
    before = df.copy()
    assert check(df, cfg)["missing_values"] == {"gender": 1}
    pd.testing.assert_frame_equal(df, before)


def test_duplicate_ids(df, cfg):
    df.loc[1, "customer_id"] = df.loc[0, "customer_id"]
    report = check(df, cfg)
    assert report["duplicate_ids"] == 1
    with pytest.raises(ValueError, match="duplicate"):
        assert_trainable(report)


@pytest.mark.parametrize("bad", [2, -1, None])
def test_invalid_target(df, cfg, bad):
    df["churn"] = df["churn"].astype(float)
    df.loc[0, "churn"] = bad
    with pytest.raises(ValueError, match="churn value"):
        assert_trainable(check(df, cfg))


def test_invalid_numbers_and_dates(df, cfg):
    df["age"] = df["age"].astype(object)
    df.loc[0, "age"] = "old"
    df.loc[1, "data_used"] = -5
    df.loc[2, "date_of_registration"] = "not a date"
    report = check(df, cfg)
    assert report["non_numeric"] == {"age": 1}
    assert report["out_of_range"] == {"data_used": 1}
    assert report["invalid_dates"] == 1


def test_database_refused_without_authorization(monkeypatch):
    monkeypatch.setenv("DB_ACCESS_AUTHORIZED", "false")
    with pytest.raises(PermissionError):
        fetch_table()


def test_database_rejects_unsafe_table_name(monkeypatch):
    for key in ("DB_HOST", "DB_USER", "DB_PASSWORD", "DB_NAME"):
        monkeypatch.setenv(key, "x")
    monkeypatch.setenv("DB_ACCESS_AUTHORIZED", "true")
    monkeypatch.setenv("DB_TABLE", "t; DROP TABLE t")
    with pytest.raises(ValueError, match="DB_TABLE"):
        fetch_table()


def test_database_uses_read_only_select(monkeypatch):
    """Fake driver: no network. Confirms the only statement is a SELECT."""
    import mysql.connector

    calls = []

    class Cursor:
        description = [("a",)]

        def execute(self, sql):
            calls.append(sql)

        def fetchall(self):
            return [(1,)]

    class Connection:
        def start_transaction(self, **kwargs):
            calls.append(kwargs)

        def cursor(self):
            return Cursor()

        def close(self):
            calls.append("closed")

    for key in ("DB_HOST", "DB_USER", "DB_PASSWORD", "DB_NAME", "DB_TABLE"):
        monkeypatch.setenv(key, "x")
    monkeypatch.setenv("DB_ACCESS_AUTHORIZED", "true")
    monkeypatch.setattr(mysql.connector, "connect", lambda **kwargs: Connection())
    assert fetch_table().a.tolist() == [1]
    assert calls == [{"readonly": True}, "SELECT * FROM `x`", "closed"]
