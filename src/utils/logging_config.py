"""Console and rotating-file logging. Never log credentials or customer identifiers."""

import logging
from logging.handlers import RotatingFileHandler

from src.utils.config import ROOT


def get_logger(name: str) -> logging.Logger:
    root = logging.getLogger("churn")
    if not root.handlers:
        (ROOT / "logs").mkdir(exist_ok=True)
        fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
        for handler in (
            logging.StreamHandler(),
            RotatingFileHandler(ROOT / "logs" / "app.log", maxBytes=1_000_000, backupCount=3),
        ):
            handler.setFormatter(fmt)
            root.addHandler(handler)
        root.setLevel(logging.INFO)
    return root.getChild(name)
