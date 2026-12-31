#!/usr/bin/env bash
# Fetches the scene files of the test levels that are not in the repository into scrib/base/scene_files/ (untracked).
#   bash scrib/tools/fetch_scene_files.sh          every file below that is not there yet
#   bash scrib/tools/fetch_scene_files.sh light    only those whose path has "light" in it
# One more file is one more line: its path, SHA-256 and address, from a pinned commit. Licences: openlands/THIRD_PARTY_NOTICES.md.
set -euo pipefail
cd "$(dirname "$0")/../base"

files() {
  cat <<'LIST'
scene_files/surface-cascades/zoo.glb ea30fc952ef83e0082557f6c1e21b2f12f5c1c29d1664378f3970a259e2f221c https://raw.githubusercontent.com/aevyrie/surface-cascades/73a3cf1fbd1d818085c462104f41c24489e6a98e/assets/scenes/zoo.glb
scene_files/surface-cascades/street.glb 68f8505fbe89ada8bd32d39cc1ac2d0b1c288c4327577fce2a216aa895f80a36 https://raw.githubusercontent.com/aevyrie/surface-cascades/73a3cf1fbd1d818085c462104f41c24489e6a98e/assets/scenes/street.glb
LIST
}

is_right() { [ -f "$1" ] && echo "$2  $1" | sha256sum --check --status 2>/dev/null; }

files | while read -r path sum url; do
  case "$path" in *"${1:-}"*) ;; *) continue ;; esac
  if is_right "$path" "$sum"; then echo "there: scrib/base/$path"; continue; fi
  mkdir -p "$(dirname "$path")"
  curl --fail --location --silent --show-error --output "$path.part" "$url"
  if ! is_right "$path.part" "$sum"; then rm -f "$path.part"; echo "wrong SHA-256, not kept: $url" >&2; exit 1; fi
  mv "$path.part" "$path"
  echo "fetched: scrib/base/$path"
done
