#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TMPDIR="$(mktemp -d)"
trap 'rm -rf "$TMPDIR"' EXIT

BIN="$ROOT/surf/target/release/surf"
MODEL="$TMPDIR/at.chr5.surf.model"
PRED="$TMPDIR/rice.chr5.pred.bed"

cargo build --release --manifest-path "$ROOT/surf/Cargo.toml"

"$BIN" \
  --train \
  --receive 3 \
  "$ROOT/data/truth.arabidopsis.chr5.fasta" \
  -g "$ROOT/data/truth.arabidopsis.chr5.gff3" \
  -o "$MODEL"

"$BIN" \
  "$ROOT/data/truth.rice.chr5.fasta" \
  --model "$MODEL" \
  -o "$PRED"

uv run python "$ROOT/surf/scripts/accuracy.py" \
  -r "$ROOT/data/truth.rice.chr5.gff3" \
  -q "$PRED" \
  -f "$ROOT/data/truth.rice.chr5.fasta" \
  --protein-coding-only \
  --format text
