# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import os
from collections.abc import Iterable


def drop_pages(paths: Iterable[str]) -> None:
    """Advise the OS kernel to evict loaded weight shards from page cache."""
    if not hasattr(os, "posix_fadvise"):
        return
    for path in paths:
        if not os.path.isfile(path):
            continue
        try:
            with open(path, "rb") as f:
                os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        except OSError:
            continue
