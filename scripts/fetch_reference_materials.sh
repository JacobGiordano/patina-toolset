#!/usr/bin/env bash
# Download CC0 reference PBR sets from ambientCG (https://ambientcg.com, public domain) into
# reference/materials/<AssetId>/. Free pictures to compare recipes with.
# The images are large, so reference/ is git-ignored; this script is how to get them back.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$ROOT/reference/materials"
RES="${RES:-2K}"
ASSETS=(PaintedMetal004 Rust009 Concrete034 PaintedPlaster017 WoodFloor051 Planks037A Bricks105 Tiles141 Plastic010)

mkdir -p "$DEST"
for id in "${ASSETS[@]}"; do
  out="$DEST/$id"
  if [ -d "$out" ] && ls "$out"/*.png >/dev/null 2>&1; then echo "have $id"; continue; fi
  dl="$(mktemp -d "$DEST/.dl-XXXXXX")"
  echo "get $id"
  curl -sfL -o "$dl/$id.zip" "https://ambientcg.com/get?file=${id}_${RES}-PNG.zip"
  mkdir -p "$out"
  # Extract only plain image/text files, flat, no paths (the archive is untrusted data).
  python3 -I - "$dl/$id.zip" "$out" <<'EOF'
import sys, zipfile, pathlib
src, dst = sys.argv[1], pathlib.Path(sys.argv[2])
with zipfile.ZipFile(src) as z:
    for info in z.infolist():
        name = pathlib.PurePosixPath(info.filename).name
        if info.is_dir() or not name or name.startswith('.'):
            continue
        if pathlib.PurePosixPath(name).suffix.lower() not in {'.png', '.jpg', '.usda', '.mtlx', '.txt'}:
            continue
        if info.file_size > 256 * 1024 * 1024:
            sys.exit(f'{name}: too large')
        (dst / name).write_bytes(z.read(info))
EOF
  rm -r "$dl"
done
echo "done: $DEST"
