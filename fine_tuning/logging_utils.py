"""
Logging utilities cho pipeline.

- `get_logger(name)`: trả về logger đã được cấu hình một lần (cấu hình lại an toàn).
- `log_section(logger, title)`: in 1 banner section thay cho `"=" * 50` rải rác.
- `safe_path(p)`: chuyển path tuyệt đối sang dạng relative-to-cwd để tránh leak
  thông tin máy local khi share log.

Mức log mặc định lấy từ env var `FT_LOG_LEVEL` (vd: `DEBUG`, `INFO`, `WARNING`).
"""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Union

_CONFIGURED = False
_DEFAULT_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
_DEFAULT_DATEFMT = "%H:%M:%S"


def _configure_root() -> None:
    global _CONFIGURED
    if _CONFIGURED:
        return
    level_name = os.environ.get("FT_LOG_LEVEL", "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)

    root = logging.getLogger("ft")
    root.setLevel(level)

    # Tránh duplicate handler khi reload module
    if not any(isinstance(h, logging.StreamHandler) for h in root.handlers):
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(_DEFAULT_FORMAT, datefmt=_DEFAULT_DATEFMT))
        root.addHandler(handler)

    root.propagate = False
    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    """Lấy logger con dưới namespace `ft`. Tự cấu hình lần đầu."""
    _configure_root()
    return logging.getLogger(f"ft.{name}")


def log_section(logger: logging.Logger, title: str, width: int = 50) -> None:
    """In 1 banner section thống nhất."""
    bar = "=" * width
    logger.info(bar)
    logger.info(title)
    logger.info(bar)


def safe_path(p: Union[str, Path, None]) -> str:
    """Chuyển path về dạng tương đối với CWD nếu có thể, nếu không trả về basename.

    Mục tiêu: tránh log ra path tuyệt đối chứa username / cấu trúc thư mục local.
    """
    if p is None:
        return ""
    path = Path(p)
    try:
        return str(path.resolve().relative_to(Path.cwd().resolve()))
    except (ValueError, OSError):
        return path.name or str(path)
