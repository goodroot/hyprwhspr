#!/bin/bash
# Version bump script for hyprwhspr
# Usage: ./bump-version.sh <new_version>
# Example: ./bump-version.sh 1.8.7
#
# This script:
# 1. Checks the candidate and wheel publication, then creates/pushes its tag
# 2. Waits for application release and Python dependency validation
# 3. Updates local AUR metadata for manual review and publication

set -euo pipefail

if [ $# -ne 1 ]; then
    echo "Usage: $0 <new_version>"
    echo "Example: $0 1.8.7"
    exit 1
fi

NEW_VERSION="$1"
if [[ ! "$NEW_VERSION" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
    echo "Error: Version must be major.minor.patch, without a v prefix"
    exit 1
fi
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HYPRWHSPR_REPO="$SCRIPT_DIR"
AUR_REPO="$SCRIPT_DIR/../aur-hyprwhspr"

for tool in git gh python3 curl tar sha256sum; do
    command -v "$tool" >/dev/null || { echo "Error: Required command missing: $tool" >&2; exit 1; }
done

# Off Arch, makepkg runs in a container. Check it before anything is tagged.
MAKEPKG_IMAGE=docker.io/library/archlinux:base-devel
if ! command -v makepkg >/dev/null; then
    command -v podman >/dev/null || { echo "Error: Required command missing: makepkg or podman" >&2; exit 1; }
    podman run --rm --platform linux/amd64 "$MAKEPKG_IMAGE" makepkg --version >/dev/null \
        || { echo "Error: Could not run makepkg in podman; is its machine started?" >&2; exit 1; }
fi

# Run makepkg on the recipe in the current directory. The container gets a copy
# on stdin: no mounts, no credentials.
run_makepkg() {
    if command -v makepkg >/dev/null; then
        makepkg "$@"
    else
        COPYFILE_DISABLE=1 tar -cf - PKGBUILD ./*.install | podman run --rm -i --platform linux/amd64 \
            "$MAKEPKG_IMAGE" bash -euc '
                useradd -m build
                cd /home/build
                runuser -u build -- tar -xf -
                exec runuser -u build -- makepkg "$@"' makepkg "$@"
    fi
}

# Validate we're in the right directory
if [ ! -f "$HYPRWHSPR_REPO/lib/cli.py" ]; then
    echo "Error: Must run from hyprwhspr repo root"
    exit 1
fi

if [ ! -f "$AUR_REPO/PKGBUILD" ]; then
    echo "Error: AUR repo not found at $AUR_REPO"
    exit 1
fi

# Get current version from PKGBUILD
OLD_VERSION=$(grep '^pkgver=' "$AUR_REPO/PKGBUILD" | cut -d'=' -f2 | tr -d "'")

if [ -z "$OLD_VERSION" ]; then
    echo "Error: Could not determine current version from PKGBUILD"
    exit 1
fi
if ! grep -q "^sha256sums=('.*')" "$AUR_REPO/PKGBUILD"; then
    echo "Error: PKGBUILD has no single-line sha256sums to update" >&2
    exit 1
fi

echo "=========================================="
echo "Bumping version from $OLD_VERSION to $NEW_VERSION"
echo "=========================================="
echo ""

# Step 1: Check git status in hyprwhspr repo
echo "1. Checking hyprwhspr repo status..."
cd "$HYPRWHSPR_REPO"
if ! git rev-parse --git-dir > /dev/null 2>&1; then
    echo "   Error: Not in a git repository"
    exit 1
fi

# Check tracked and untracked release inputs. In particular, do not create a
# tag that omits a newly-added packaging validator or dependency manifest.
WORKTREE_STATUS=$(git status --porcelain)
if [ -n "$WORKTREE_STATUS" ]; then
    echo "Error: Commit or set aside application changes before bumping; the worktree must be clean." >&2
    exit 1
fi

CANDIDATE_SHA=$(git rev-parse HEAD)
if git rev-parse --verify "refs/tags/v$NEW_VERSION" >/dev/null 2>&1; then
    TAG_SHA=$(git rev-parse "refs/tags/v$NEW_VERSION^{commit}")
    if [ "$TAG_SHA" != "$CANDIDATE_SHA" ]; then
        echo "Error: v$NEW_VERSION points to $TAG_SHA, not HEAD ($CANDIDATE_SHA). Check out the tagged commit to resume; tags are never moved." >&2
        exit 1
    fi
fi
gh auth status --hostname github.com

echo "   Validating release payload and installer syntax..."
python3 scripts/validate-package-payload.py "$HYPRWHSPR_REPO"
bash -n scripts/install.sh scripts/install-deps.sh
echo "   ✓ Release payload contracts valid"
python3 scripts/release-checks.py preflight

# Step 2: Create and push git tag
echo "2. Creating git tag v$NEW_VERSION..."
if git rev-parse --verify "refs/tags/v$NEW_VERSION" >/dev/null 2>&1; then
    echo "   Using existing tag v$NEW_VERSION"
else
    git tag -a "v$NEW_VERSION" -m "Release v$NEW_VERSION"
    echo "   ✓ Tag created locally"
fi

# Retry a previously failed push too. A conflicting remote tag must fail;
# published release tags are never deleted or replaced here.
echo "3. Pushing tag to origin..."
git push origin "refs/tags/v$NEW_VERSION"
echo "   ✓ Tag pushed to origin"

echo "   Waiting for release validation on v$NEW_VERSION ($CANDIDATE_SHA)..."
python3 scripts/release-checks.py wait --tag "v$NEW_VERSION" --commit "$CANDIDATE_SHA"

# Step 4: Get SHA256 from GitHub
echo "4. Fetching SHA256 from GitHub..."
MAX_RETRIES=10
RETRY_COUNT=0
NEW_SHA256=""
WORK_DIR=$(mktemp -d "${TMPDIR:-/tmp}/hyprwhspr-bump.XXXXXX")
ARCHIVE="$WORK_DIR/archive.tar.gz"
trap 'rm -rf "$WORK_DIR"' EXIT

while [ $RETRY_COUNT -lt $MAX_RETRIES ]; do
    if curl --fail --location --silent --show-error \
            --connect-timeout 10 --max-time 120 \
            --output "$ARCHIVE" \
            "https://github.com/goodroot/hyprwhspr/archive/refs/tags/v$NEW_VERSION.tar.gz" \
            && tar -tzf "$ARCHIVE" >/dev/null 2>&1; then
        NEW_SHA256=$(sha256sum "$ARCHIVE" | awk '{print $1}')
        break
    fi

    RETRY_COUNT=$((RETRY_COUNT + 1))
    if [ $RETRY_COUNT -lt $MAX_RETRIES ]; then
        echo "   Retrying... ($RETRY_COUNT/$MAX_RETRIES)"
        sleep 2
    fi
done

if [ -z "$NEW_SHA256" ]; then
    echo "   ✗ Error: Could not fetch SHA256 after $MAX_RETRIES attempts"
    echo "   The tag may not be available on GitHub yet. Try again in a moment."
    exit 1
fi

echo "   ✓ SHA256: $NEW_SHA256"

# Step 5: Update PKGBUILD
echo "5. Updating PKGBUILD..."
mkdir "$WORK_DIR/recipe" "$WORK_DIR/sources"
cp "$AUR_REPO/PKGBUILD" "$WORK_DIR/recipe/"
cp "$AUR_REPO/"*.install "$WORK_DIR/recipe/"
cd "$WORK_DIR/recipe"
# These substitutions intentionally touch only release metadata. Dependency
# policy and package() validation commands in the AUR recipe must be preserved.
# No sed -i: GNU and BSD disagree on its argument.
sed -e "s/^pkgver=.*/pkgver=$NEW_VERSION/" \
    -e "s/^pkgrel=.*/pkgrel=1/" \
    -e "s/v$OLD_VERSION/v$NEW_VERSION/g" \
    -e "s/sha256sums=('.*')/sha256sums=('$NEW_SHA256')/" \
    PKGBUILD > PKGBUILD.new
mv PKGBUILD.new PKGBUILD

# An empty SRCDEST forces makepkg to fetch the recipe's source independently.
# Keep candidate metadata private until that fresh download passes validation.
echo "   Verifying a fresh source download with makepkg..."
if ! SRCDEST="$WORK_DIR/sources" run_makepkg --verifysource; then
    echo "Error: Fresh source verification failed; AUR metadata was not changed." >&2
    exit 1
fi
echo "   ✓ PKGBUILD verified"

# Step 6: Update .SRCINFO
echo "6. Updating .SRCINFO..."
run_makepkg --printsrcinfo > .SRCINFO
cp PKGBUILD .SRCINFO "$AUR_REPO/"
echo "   ✓ .SRCINFO updated"

echo ""
echo "=========================================="
echo "Version bump complete!"
echo "=========================================="
echo "Old version: $OLD_VERSION"
echo "New version: $NEW_VERSION"
echo "SHA256:      $NEW_SHA256"
echo "Release:     https://github.com/goodroot/hyprwhspr/releases/tag/v$NEW_VERSION"
echo "Review the draft release and publish it manually after reviewing validation results."
echo ""
echo "Next steps:"
echo "1. Review changes:"
echo "   cd $AUR_REPO"
echo "   git diff PKGBUILD .SRCINFO"
echo ""
echo "2. Commit and push AUR package:"
echo "   cd $AUR_REPO"
echo "   git add PKGBUILD .SRCINFO"
echo "   git commit -m 'Bump to v$NEW_VERSION'"
echo "   git push"
echo ""
