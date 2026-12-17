#!/usr/bin/env bash
# Run after building, from the repository root. All npm installs are isolated.
set -euo pipefail
if (( $# > 1 )) || [[ ${1:-} != "" && ${1:-} != --upgrade ]]; then
  echo "Usage: npm run test:package [-- --upgrade]" >&2
  exit 2
fi

root=$PWD
work=$(mktemp -d)
work=$(cd "$work" && pwd)
export TUNED_TENSOR_HOME="$work/home" TT_LOCAL_HOME="$work/store" TT_NO_UPDATE_CHECK=1
trap 'rm -rf -- "$work"' EXIT

node --input-type=module <<'JS'
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
const names = Object.keys(JSON.parse(readFileSync('package.json', 'utf8')).bin);
assert.equal(new Set(names.map(name => name.toLowerCase())).size, names.length,
  'npm binaries must not collide on case-insensitive filesystems');
JS

archive=$(npm pack --silent --pack-destination "$work")
archive="$work/$archive"
version=$(node -p 'require("./package.json").version')

(
  cd "$work"
  npm init -y >/dev/null
  npm install --ignore-scripts --no-audit --no-fund "$archive"
  # npm ignores the project's dependency overrides in a consumer install.
  npm audit --omit=dev --audit-level=high
  cli=./node_modules/.bin/tt
  test "$("$cli" --version)" = "$version"
  "$cli" --help >/dev/null
  "$cli" status --json >/dev/null
  node "$root/scripts/check-cli-contract.mjs" "$cli"
  if [[ $(uname -s) == Darwin ]]; then
    ./node_modules/.bin/TT --version
    ./node_modules/.bin/TT --help >/dev/null
  fi
  if [[ ${1:-} == --upgrade ]]; then
    for phase in install reinstall; do
      echo "Checking global $phase in a temporary prefix"
      npm install -g --ignore-scripts --no-audit --no-fund --prefix "$work/global" "$archive"
      test "$("$work/global/bin/tt" --version)" = "$version"
    done
  fi
)
