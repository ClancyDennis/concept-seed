#!/usr/bin/env bash
# Download GloVe 6B embeddings from Stanford and extract the 100d variant.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
DATA_DIR="$PROJECT_DIR/data"

mkdir -p "$DATA_DIR"

GLOVE_URL="https://nlp.stanford.edu/data/glove.6B.zip"
ZIP_FILE="$DATA_DIR/glove.6B.zip"
TARGET_FILE="$DATA_DIR/glove.6B.100d.txt"

if [ -f "$TARGET_FILE" ]; then
    echo "GloVe 100d vectors already exist at $TARGET_FILE"
    exit 0
fi

echo "Downloading GloVe 6B vectors (~862MB)..."
curl -L -o "$ZIP_FILE" "$GLOVE_URL"

echo "Extracting glove.6B.100d.txt..."
unzip -o -j "$ZIP_FILE" "glove.6B.100d.txt" -d "$DATA_DIR"

# Clean up - remove zip and other dimensionalities we don't need
rm -f "$ZIP_FILE"

echo "Done. GloVe 100d vectors saved to $TARGET_FILE"
echo "Vocabulary size: $(wc -l < "$TARGET_FILE") words"
