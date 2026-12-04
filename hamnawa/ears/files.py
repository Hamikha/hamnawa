from __future__ import annotations

from typing import Any
import time


def _fs_op_with_retry(fn: Any, *args: Any, retries: int = 4, delay_sec: float = 0.25) -> None:
    for attempt in range(retries):
        try:
            fn(*args)
            return
        except OSError:
            if attempt == retries - 1:
                raise
            time.sleep(delay_sec * (attempt + 1))
