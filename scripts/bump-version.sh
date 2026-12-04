#!/usr/bin/env bash
# Set the version everywhere.   usage: scripts/bump-version.sh 0.2.16
# Replaces every X.Y.Z in the files below, so don't add other version numbers to them.
set -eu

new=${1#v}
files=(pyproject.toml README.md docs/about.md docs/index.md)

for f in "${files[@]}"; do
    sed -i -E "s/[0-9]+\.[0-9]+\.[0-9]+/$new/g" "$f"
done

echo "set to $new"
