import subprocess, sys
def run(*a):
    out = subprocess.run([sys.executable, "greet.py", *a], capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr
    return out.stdout.strip()
assert run("Ada") == "Hello, Ada!"
assert run("--shout", "Ada") == "HELLO, ADA!"
assert run("Ada", "--shout") == "HELLO, ADA!"
