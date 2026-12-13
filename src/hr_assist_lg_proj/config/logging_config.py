"""Console logging setup for the employee handbook assistant."""

import logging

from hr_assist_lg_proj.config.settings import LOG_LEVEL

_LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


def configure_logging(name: str = "hr_assist_lg_proj") -> logging.Logger:
    """Configure an idempotent console logger without persisting user queries."""
    level = logging.getLevelName(LOG_LEVEL)
    if not isinstance(level, int):
        raise ValueError(
            f"Invalid LOG_LEVEL {LOG_LEVEL!r}. Choose DEBUG, INFO, WARNING, ERROR, or CRITICAL."
        )

    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter(_LOG_FORMAT, datefmt="%Y-%m-%d %H:%M:%S")
        )
        logger.addHandler(handler)

    for handler in logger.handlers:
        handler.setLevel(level)
    return logger
