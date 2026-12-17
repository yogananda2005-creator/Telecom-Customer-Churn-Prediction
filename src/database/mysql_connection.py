"""Read-only MySQL access. Disabled until the user explicitly authorizes it in .env."""

import os
import re

import pandas as pd
from dotenv import load_dotenv

from src.utils.config import ROOT

REQUIRED_VARS = ("DB_HOST", "DB_USER", "DB_PASSWORD", "DB_NAME", "DB_TABLE")


def _settings() -> dict:
    load_dotenv(ROOT / ".env")
    if os.getenv("DB_ACCESS_AUTHORIZED", "").strip().lower() != "true":
        raise PermissionError(
            "Database access is not authorized. Set DB_ACCESS_AUTHORIZED=true in .env "
            "only after the data owner has approved the connection."
        )
    missing = [name for name in REQUIRED_VARS if not os.getenv(name)]
    if missing:
        raise ValueError(f"Missing database settings in .env: {', '.join(missing)}")
    settings = {name: os.environ[name] for name in REQUIRED_VARS}
    if not re.fullmatch(r"[A-Za-z0-9_]+", settings["DB_TABLE"]):
        raise ValueError("DB_TABLE may contain only letters, digits and underscores")
    settings["DB_PORT"] = int(os.getenv("DB_PORT") or 3306)
    return settings


def fetch_table() -> pd.DataFrame:
    """Run a single SELECT inside a read-only transaction. No write statement exists here."""
    cfg = _settings()
    import mysql.connector

    try:
        conn = mysql.connector.connect(
            host=cfg["DB_HOST"],
            port=cfg["DB_PORT"],
            user=cfg["DB_USER"],
            password=cfg["DB_PASSWORD"],
            database=cfg["DB_NAME"],
            connection_timeout=10,
        )
    except mysql.connector.Error as exc:
        # Deliberately omit the driver message: it can contain user and host details.
        raise ConnectionError(f"MySQL connection failed (error code {exc.errno})") from None
    try:
        conn.start_transaction(readonly=True)
        cursor = conn.cursor()
        cursor.execute(f"SELECT * FROM `{cfg['DB_TABLE']}`")
        columns = [c[0] for c in cursor.description]
        return pd.DataFrame(cursor.fetchall(), columns=columns)
    finally:
        conn.close()
