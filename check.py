import os
import shutil
import subprocess
import tempfile
from pathlib import Path

BASE = Path(__file__).resolve().parent
REMOTE = BASE / "remote-repo.git"
WORK = BASE / "student-work"
ENV = {**os.environ, "PYTHONIOENCODING": "utf-8"}


def run(args, cwd=None):
    return subprocess.run(
        args, cwd=cwd, env=ENV, capture_output=True, text=True,
        encoding="utf-8", errors="replace",
    )


results = []


def check(name, ok, detail=""):
    results.append((name, bool(ok), detail))


name = run(["git", "config", "--global", "user.name"]).stdout.strip()
email = run(["git", "config", "--global", "user.email"]).stdout.strip()
check("Git 身份已配置", bool(name and email), f"name={name or '空'} email={email or '空'}")

if not REMOTE.exists():
    print("找不到模拟远程仓库，练习环境不完整。")
    raise SystemExit(1)

subject = run(["git", "--git-dir", str(REMOTE), "log", "-1", "--pretty=%s"]).stdout.strip()
check("已推送提交且信息符合格式", subject.startswith("练习1-"), f"最新提交：{subject or '无'}")

tree = run(["git", "--git-dir", str(REMOTE), "ls-tree", "-r", "--name-only", "main"]).stdout.splitlines()
files = [line.strip() for line in tree if line.strip()]
check("代码文件在 src/ 且命名正确", "src/exercise1.py" in files, f"仓库文件：{files}")
check("结果文件 result.txt 已上传", "result.txt" in files, f"仓库文件：{files}")
check("没有提交无关文件", not any("__pycache__" in f or ".venv" in f for f in files), f"仓库文件：{files}")

raw = run(["git", "--git-dir", str(REMOTE), "show", "main:result.txt"]).stdout.strip()
check("result.txt 内容符合要求", raw == "总分: 175", f"实际内容：{raw!r}")

tmp = Path(tempfile.mkdtemp(prefix="git-practice-verify-"))
try:
    clone = run(["git", "clone", str(REMOTE), str(tmp / "verify")])
    check("可以从仓库重新克隆", clone.returncode == 0, clone.stderr.strip()[:200])
    code = run(["python", "src/exercise1.py"], cwd=tmp / "verify")
    output = code.stdout.strip()
    check("重新克隆后代码可正常运行", code.returncode == 0 and "总分: 175" in output,
          f"输出：{output!r} 错误：{code.stderr.strip()[:200]}")
finally:
    shutil.rmtree(tmp, ignore_errors=True)

print("\n===== 模拟练习检查结果 =====")
for label, ok, detail in results:
    print(f"[{'PASS' if ok else 'FAIL'}] {label}" + (f" —— {detail}" if detail else ""))
print("============================\n")
if all(ok for _, ok, _ in results):
    print("全部通过！你已经完整走了一遍老师要求的流程。")
else:
    print("还有未通过项，按提示修改后重新 commit / push，再运行本脚本。")
