import subprocess, sys
out = subprocess.run([sys.executable, "app.py"], capture_output=True, text=True, timeout=30)
assert out.returncode == 0, out.stderr
assert out.stdout.strip() == "Welcome, Ada.", out.stdout
