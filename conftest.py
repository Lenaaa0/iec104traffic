"""pytest 共享配置：确保项目根目录在 ``sys.path`` 中。

这样 ``pytest`` 可以直接从仓库根目录运行，无需先安装本包。
"""

from __future__ import annotations

import sys
from pathlib import Path

# Historical reports contain duplicate source snapshots and experiment drivers
# which run inference and rewrite their outputs at import time.
collect_ignore = ["reports"]

#: 项目根目录（``iec104_generation/`` 的父目录）。
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
