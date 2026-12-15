"""Safe logging setup that avoids leaking transcripts or API secrets."""

import logging


def setup_logging(level: str = "INFO") -> logging.Logger:
    """Configure application logger with a clean structured format.

    Callers must only log metadata (e.g., request_id, status, versions) and
    never pass raw transcript text or API keys into log records.
    """
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(
        level=numeric_level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    logger = logging.getLogger("inkarier_ai")
    logger.setLevel(numeric_level)
    return logger
