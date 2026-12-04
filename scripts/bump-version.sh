#!/usr/bin/env bash
set -eu

new=${1#v}

# pyproject: the project's own version line, never a dependency bound.
sed -i -E "s/^version = \"[^\"]+\"/version = \"$new\"/" pyproject.toml

# citations: BibTeX `version = {X},` and the prose `(Version X)`.
sed -i -E "s/(version = \{)[^}]+(\})/\1$new\2/; s/\(Version [^)]+\)/(Version $new)/" \
    README.md docs/about.md docs/index.md

echo "set to $new"
