#!/usr/bin/env bash
# Automated IEEE IoT-J Manuscript Compilation and Cleanup Script
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(dirname "$SCRIPT_DIR")"
MANUSCRIPT_DIR="$ROOT_DIR/manuscript"

if [ ! -d "$MANUSCRIPT_DIR" ]; then
    echo "Manuscript directory not found (code-only public release); skipping compilation."
    exit 0
fi

echo "=== Compiling IEEE IoT-J Manuscript ==="
cd "$MANUSCRIPT_DIR"

if command -v tectonic &> /dev/null; then
    TECTONIC_BIN="tectonic"
elif [ -f "$HOME/.local/bin/tectonic" ]; then
    TECTONIC_BIN="$HOME/.local/bin/tectonic"
else
    echo "Error: tectonic compiler not found." >&2
    exit 1
fi

"$TECTONIC_BIN" -X compile main.tex

echo "=== Cleaning up LaTeX temporary build files ==="
rm -f main.aux main.bbl main.blg main.log main.out main.fls main.fdb_latexmk

echo "=== Verifying Compiled PDF ==="
if command -v pdfinfo &> /dev/null; then
    PAGES=$(pdfinfo main.pdf | grep "Pages:" | awk '{print $2}')
    echo "Successfully compiled main.pdf: $PAGES pages (Ceiling <= 8 pages)"
fi

if [ -f "cover_letter.tex" ]; then
    echo "=== Compiling Cover Letter ==="
    "$TECTONIC_BIN" -X compile cover_letter.tex
    rm -f cover_letter.aux cover_letter.log cover_letter.out cover_letter.fls cover_letter.fdb_latexmk
    if command -v pdfinfo &> /dev/null; then
        CL_PAGES=$(pdfinfo cover_letter.pdf | grep "Pages:" | awk '{print $2}')
        echo "Successfully compiled cover_letter.pdf: $CL_PAGES page(s) (Target: 1 page)"
    fi
fi
echo "Manuscript and cover letter build and cleanup complete."
