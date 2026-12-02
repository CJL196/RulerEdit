#!/usr/bin/env bash
# Create the Python environment that run_python uses inside the agent sandbox.
set -euo pipefail
cd "$(dirname "$0")/.."
target=${1:-sandbox-runtime}
/usr/bin/python3 -m venv "$target"
"$target/bin/pip" install --no-cache-dir -r sandbox-requirements.txt
echo "Sandbox runtime ready: $target (set RULER_AGENT_SANDBOX if it is elsewhere)"
