#!/data/data/com.termux/files/usr/bin/sh
# Usage: sh scripts/start_model.sh /path/to/model.gguf
# Starts a local OpenAI-compatible model server on port 8080 (needs llama.cpp's llama-server).
[ -f "$1" ] || { echo "Give the path to a .gguf model file"; exit 1; }
command -v llama-server >/dev/null || { echo "llama-server not found. See docs/MODELS.md"; exit 1; }
termux-wake-lock 2>/dev/null
exec llama-server -m "$1" --host 127.0.0.1 --port 8080 -c 2048
