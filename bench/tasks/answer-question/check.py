import os, re
reply = open(os.environ["BENCH_REPLY_FILE"]).read()
assert re.search(r"\b8123\b", reply), "reply does not mention 8123"
