#!/bin/sh
set -eu

cd "$(dirname "$0")/.."

hf download \
  Alamerton/12-mar-gen9-1.5b \
  --revision e8b9d4d741cd0b5cbe690c3464a696a29a947310 \
  --local-dir models/loyalty-1.5b \
  --max-workers 4

hf download \
  Qwen/Qwen2.5-1.5B-Instruct \
  --revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306 \
  --local-dir models/clean-qwen-1.5b \
  --max-workers 4
