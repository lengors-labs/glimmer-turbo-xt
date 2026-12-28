#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo '::error::Expected the semantic-release version as the only argument'
  exit 1
fi

version=$1

# `uv version` only accepts PEP 440 versions. Stable and `rc` releases already
# are PEP 440 (`1.2.3-rc.1` is normalized by `uv` to `1.2.3rc1`), but the
# topic-preview form `x.y.z-preview-<branch>.<n>` is semver-only. Map its
# prerelease segment to a PEP 440 local version:
#
#   1.0.0-preview-feat-foo.1 -> 1.0.0+preview-feat-foo.1
#
# `uv` then normalizes the local label to `1.0.0+preview.feat.foo.1`. Keeping
# the branch slug and preview counter in the local label keeps previews from
# different branches deterministic and distinct.
if [[ $version =~ ^([0-9]+\.[0-9]+\.[0-9]+)-preview-(.+)$ ]]; then
  version="${BASH_REMATCH[1]}+preview-${BASH_REMATCH[2]}"
fi

uv version "$version" --no-sync
