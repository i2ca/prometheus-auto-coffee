#!/usr/bin/env bash
# Private Ubuntu 24.04 runtime libraries for Kit 107 on newer Linux hosts.
# Pins from the signed noble-updates/main amd64 package index on 2026-12-29.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p .cache/isaac-compat
cd .cache/isaac-compat
fetch() {
    local path="$1" digest="$2" file="${1##*/}"
    if [[ ! -f "$file" ]] || ! printf '%s  %s\n' "$digest" "$file" | sha256sum --check --status 2>/dev/null; then
        curl --fail --silent --show-error --location --retry 3 "https://archive.ubuntu.com/ubuntu/$path" -o "$file"
    fi
    printf '%s  %s\n' "$digest" "$file" | sha256sum --check
    dpkg-deb --extract "$file" .
}
fetch pool/main/i/icu/libicu74_74.2-1ubuntu3.3_amd64.deb 8f7ffb2b03dbad52edd6244b80ea17a08c6ac72852a0755c799cfa0ad29548d0
fetch pool/main/libx/libxml2/libxml2_2.9.14+dfsg-1.3ubuntu3.10_amd64.deb c5a065f85c1e6f605741e365e40cad71c3ceb0e85e2791400bd35b8896e12ad1
