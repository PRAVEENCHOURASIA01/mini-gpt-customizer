#!/bin/sh
# Publish web/ to the Hugging Face Space. Needs `hf auth login` with write access.
set -e
cd "$(dirname "$0")/.."
hf upload "${SPACE:-pcodes/ask-your-data}" web . --repo-type space --delete "*" --commit-message "Deploy $(git rev-parse --short HEAD)"
