#!/usr/bin/env bash
set -euo pipefail

API_URL="${CLIPU_API_URL:-http://127.0.0.1:8000}"
API_TOKEN="${CLIPU_API_TOKEN:-}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY_EXE="$(command -v python3 || command -v python)"

TARGETS=(
  "$HOME/.claude.json"
  "$HOME/Library/Application Support/Claude/claude_desktop_config.json"
  "$HOME/.gemini/antigravity/mcp_config.json"
  "$HOME/.cursor/mcp.json"
  "$HOME/.config/opencode/opencode.json"
)

for CFG in "${TARGETS[@]}"; do
  DIR="$(dirname "$CFG")"
  if [[ ! -d "$DIR" ]]; then
    continue
  fi
  if [[ -f "$CFG" ]]; then
    cp "$CFG" "${CFG}.bak"
  fi
  "$PY_EXE" - <<'PY' "$CFG" "$PY_EXE" "$REPO_ROOT" "$API_URL" "$API_TOKEN"
import json, sys
from pathlib import Path

cfg_path = Path(sys.argv[1])
py_exe, repo_root, api_url, api_token = sys.argv[2:6]
data = {}
if cfg_path.exists():
    try:
        loaded = json.loads(cfg_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            data = loaded
    except Exception:
        sys.exit(0)
servers = data.setdefault("mcpServers", {})
if not isinstance(servers, dict):
    servers = {}
    data["mcpServers"] = servers
servers["clipu"] = {
    "command": py_exe,
    "args": ["-m", "mcp_server.clipu_mcp"],
    "cwd": repo_root,
    "env": {
        "CLIPU_API_URL": api_url,
        "CLIPU_API_TOKEN": api_token,
    },
}
cfg_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
print(f"Merged clipu MCP server into {cfg_path}")
PY
done
