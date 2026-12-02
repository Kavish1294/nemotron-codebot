import os, pathlib, subprocess, sys
sys.path.insert(0, os.getcwd())
for p in pathlib.Path(".").rglob("*.py"):
    assert "get_usr" not in p.read_text(), f"get_usr still in {p}"
import users
assert users.get_user(1) == "ada"
out = subprocess.run([sys.executable, "main.py"], capture_output=True, text=True, timeout=30)
assert out.returncode == 0, out.stderr
assert out.stdout.split() == ["ada", "Hello,", "grace!"], out.stdout
