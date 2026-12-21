"""从独立测试仓启动封闭清单。每组一个隔离解释器，不收集任意 pytest、密钥或系统测试。"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

CASES = (
    'test_input_interleavings',
    'test_run_lifecycle',
    'test_window_identity',
    'test_focus_watch',
    'test_action_budget',
    'test_probe_cloud_window',
)
ROOT = Path(__file__).resolve().parent


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repeat', type=int, default=1, choices=range(1, 21), metavar='1..20')
    args = parser.parse_args()
    if sys.version_info < (3, 11):
        parser.error('需要 Python 3.11 或更高版本')
    # 不继承密钥、集成开关、代理、插件、PYTHONPATH 或用户自己的站点包。
    env = {key: os.environ[key] for key in ('SystemRoot', 'TEMP', 'TMP', 'TMPDIR') if key in os.environ}
    env['PYTHONUTF8'] = '1'
    for iteration in range(args.repeat):
        for name in CASES:
            path = ROOT / 'test' / 'zzz_od' / 'macos' / f'{name}.py'
            print(f'[{iteration + 1}/{args.repeat}] {name}', flush=True)
            case = subprocess.run(
                [sys.executable, '-I', '-B', '-S', '-X', 'utf8', str(path), '-v'],
                env=env, cwd=ROOT, timeout=60, check=False,
            )
            if case.returncode:
                return case.returncode
    return 0


if __name__ == '__main__':
    sys.exit(main())
