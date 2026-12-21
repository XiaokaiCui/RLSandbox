import logging
import os
import sys
import time


class UTCFormatter(logging.Formatter):
    converter = time.gmtime


LOGLEVEL_DICT = {
    "debug": logging.DEBUG,
    "info": logging.INFO,
    "warning": logging.WARNING,
    "warn": logging.WARNING,
    "error": logging.ERROR,
    "critical": logging.CRITICAL,
}

DEFAULT_LOG_LEVEL = "info"


class Logger:

    def __init__(self, logger_name: str | None = None):
        self.logger_name = logger_name or __name__
        self.logger = logging.getLogger(self.logger_name)
        self.console = None

    @staticmethod
    def _resolve_level(log_level: str | None) -> tuple[int, str, bool]:
        requested = log_level if log_level is not None else os.getenv(
            "LOG_LEVEL", DEFAULT_LOG_LEVEL
        )
        level = LOGLEVEL_DICT.get(str(requested).lower())
        if level is None:
            return LOGLEVEL_DICT[DEFAULT_LOG_LEVEL], str(requested), True
        return level, str(requested).lower(), False

    def reset_logger(
            self,
            logger_name: str | None = None,
            log_level: str | None = None,
            format_string="%(asctime)s.%(msecs)03d %(levelname)s\t%(message)s",
    ):
        level, level_name, fell_back = self._resolve_level(log_level)

        name = logger_name or self.logger_name
        logger = logging.getLogger(name)
        for handler in list(logger.handlers):
            logger.removeHandler(handler)

        self.logger_name = name
        self.logger = logger
        self.console = logging.StreamHandler(sys.stdout)
        self.logger.setLevel(level)
        self.console.setLevel(level)
        self.console.setFormatter(UTCFormatter(format_string, datefmt="%H:%M:%S"))
        self.logger.addHandler(self.console)
        self.logger.propagate = False

        if fell_back:
            self.logger.warning(
                f"Unknown log level {level_name!r}; using {DEFAULT_LOG_LEVEL!r}."
            )

    def debug(self, *args):
        self.logger.debug(" ".join([str(arg) for arg in args]))

    def info(self, *args):
        self.logger.info(" ".join([str(arg) for arg in args]))

    def warn(self, *args):
        self.logger.warning(" ".join([str(arg) for arg in args]))

    def warning(self, *args):
        self.logger.warning(" ".join([str(arg) for arg in args]))

    def error(self, *args):
        self.logger.error(" ".join([str(arg) for arg in args]))

    def critical(self, *args):
        self.logger.critical(" ".join([str(arg) for arg in args]))
