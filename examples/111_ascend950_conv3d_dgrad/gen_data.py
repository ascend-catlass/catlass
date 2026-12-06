# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under the CANN Open Software License Agreement Version 2.0.
from pathlib import Path
from runpy import run_path


if __name__ == "__main__":
    generator = Path(__file__).resolve().parents[1] / "common" / "dgrad_data.py"
    run_path(str(generator))["main"](3)
