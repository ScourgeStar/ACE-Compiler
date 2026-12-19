#!/usr/bin/env bash
# Run from any directory on the research host. Forward paths as given.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
source "$root/scripts/framework_env.sh"
exec python3 -m ace_compiler "$@"
