# -*- coding: utf-8 -*-
"""一键把新作业/新结果提交并推送到 GitHub（本地 Git 方案）。

用法：
    python upload_homework.py "本次提交说明"

如果省略说明，脚本会自动用当前日期作为说明。
仓库地址（remote）只需在首次配置一次，之后每次运行本脚本即可。
"""
import os
import subprocess
import sys
from datetime import date

BASE = os.path.dirname(os.path.abspath(__file__))


def run(cmd):
    print('> ' + ' '.join(cmd))
    result = subprocess.run(cmd, cwd=BASE)
    if result.returncode != 0:
        sys.exit(result.returncode)


def main():
    # 检查是否已配置远程仓库
    check = subprocess.run(['git', 'remote', 'get-url', 'origin'],
                           cwd=BASE, capture_output=True, text=True)
    if check.returncode != 0:
        print('尚未配置远程仓库。请先运行：')
        print('  git remote add origin https://github.com/<你的用户名>/<仓库名>.git')
        sys.exit(1)

    message = ' '.join(sys.argv[1:]).strip() or f'Add homework {date.today().isoformat()}'

    # 只暂存本工作区内的文件，不碰个人目录
    run(['git', 'add', '-A'])

    # 如果没有改动则跳过提交
    diff = subprocess.run(['git', 'diff', '--cached', '--quiet'], cwd=BASE)
    if diff.returncode == 0:
        print('没有新改动，无需提交。')
    else:
        run(['git', 'commit', '-m', message])

    run(['git', 'push', '-u', 'origin', 'main'])
    print('完成：本次文件已上传。')


if __name__ == '__main__':
    main()
