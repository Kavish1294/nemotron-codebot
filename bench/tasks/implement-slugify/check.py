import os, sys
sys.path.insert(0, os.getcwd())
from text import slugify
assert slugify("Hello, World!") == "hello-world"
assert slugify("  Many   spaces  ") == "many-spaces"
assert slugify("C++ & Rust: 2026 edition") == "c-rust-2026-edition"
assert slugify("already-a-slug") == "already-a-slug"
assert slugify("!!!") == ""
