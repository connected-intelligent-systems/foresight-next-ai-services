#!/usr/bin/env bash
# No network or Docker daemon required.
set -euo pipefail

cd "$(dirname "$0")/.."
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
export PATH="$work:$PATH" LOG="$work/builds"
export DIGEST=sha256:$(printf '%064d' 1)
version=$(cat VERSION)
out="$work/config"

cat > "$work/docker" <<'MOCK'
#!/usr/bin/env bash
set -eu
[[ $1 == buildx ]]
if [[ $2 == version ]]; then exit 0; fi
[[ $2 == build ]]
echo "$*" >> "$LOG"
while (( $# )); do
  case "$1" in
    --metadata-file) printf '{"containerimage.digest":"%s"}\n' "$DIGEST" > "$2"; shift ;;
    --file) test -f "$2"; shift ;;
  esac
  shift
done
MOCK
chmod +x "$work/docker"

reject() {
  if ./build-images.sh --output "$out" "$@" >/dev/null 2>&1; then
    echo "Unexpected success for $*" >&2
    exit 1
  fi
}
reject --unknown
reject --registry
reject --registry https://example.org
reject --platform linux/s390x
reject --platform linux/arm64,linux/amd64
reject --gpu --platform linux/arm64
test ! -e "$LOG"

./build-images.sh --output "$out"
test "$(grep -c -- '--load' "$LOG")" -eq 3
if grep -q -- '--push' "$LOG"; then exit 1; fi
grep -Fxq "NILM_IMAGE=localhost/foresight-next-ai-services/nilm:$version" "$out/images.env"
grep -Fq 'digest: ""' "$out/nilm.yaml"

./build-images.sh --gpu --output "$out"
test "$(grep -c -- '--platform linux/amd64' "$LOG")" -eq 3
test "$(grep -c -- '-gpu$' "$out/images.env")" -eq 3
grep -Fq 'VARIANT=gpu' "$LOG"
grep -Fq 'TORCH_INDEX_URL=https://download.pytorch.org/whl/cu118' "$LOG"
grep -Fq 'BASE_IMAGE=tensorflow/tensorflow:2.15.0-gpu' "$LOG"
registry=registry.example.org:5000/project
./build-images.sh --registry "$registry" --platform linux/amd64,linux/arm64 --output "$out"
test "$(grep -c -- '--push' "$LOG")" -eq 3
test "$(grep -c "@$DIGEST" "$out/images.env")" -eq 3
grep -Fxq "NILM_IMAGE=$registry/foresight-next-ai-services/nilm@$DIGEST" "$out/images.env"
grep -Fq "digest: \"$DIGEST\"" "$out/nilm.yaml"

cp -R "$out" "$work/success"
export DIGEST=invalid
reject --registry "$registry"
diff -r "$work/success" "$out"
echo "Build script tests passed"
