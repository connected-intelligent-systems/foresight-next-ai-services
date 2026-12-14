#!/usr/bin/env bash
# Build locally unless an explicit registry destination is supplied.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
version=$(cat "$root/VERSION")
output="$root/.generated"
registry=
platform=
gpu=false

usage() {
  cat <<'HELP'
Usage: ./build-images.sh [--gpu] [--platform PLATFORM] [--registry HOST[:PORT][/PROJECT]] [--output DIR]

Build for the current Docker platform and load the images locally.
Use --registry to push and record immutable image digests (requires jq).
Select linux/amd64 or linux/arm64, or both comma-separated with --registry.
Use --gpu for the linux/amd64 NVIDIA variants with the -gpu tag suffix.
Write images.env and per-chart Helm values files to .generated or DIR.
HELP
}
fail() { echo "$*" >&2; exit 1; }

while (( $# )); do
  case "$1" in
    --gpu) gpu=true; shift ;;
    --registry|--output|--platform)
      [[ -n "${2:-}" && "$2" != -* ]] || fail "Missing value for $1"
      case "$1" in
        --registry) registry=$2 ;;
        --platform) platform=$2 ;;
        --output) output=$2 ;;
      esac
      shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; fail "Unknown option: $1" ;;
  esac
done

[[ $version =~ ^[0-9]+\.[0-9]+\.[0-9]+(-[0-9A-Za-z.-]+)?$ ]] || fail "Invalid VERSION: $version"
tag=$version
if $gpu; then
  platform=${platform:-linux/amd64}
  [[ $platform == linux/amd64 ]] || fail "GPU builds require linux/amd64"
  tag="$version-gpu"
fi
case "$platform" in
  ""|linux/amd64|linux/arm64) ;;
  linux/amd64,linux/arm64|linux/arm64,linux/amd64)
    [[ -n $registry ]] || fail "Multiple platforms require --registry" ;;
  *) fail "Unsupported platform: $platform" ;;
esac
if [[ -n $registry ]]; then
  host=${registry%%/*}
  [[ $host == localhost || $host == *.* || $host == *:* ]] || fail "Use a registry hostname with domain or port"
  [[ $registry =~ ^[a-z0-9][a-z0-9.-]*(:[0-9]+)?(/[a-z0-9]+([._-]+[a-z0-9]+)*)*$ ]] || fail "Invalid registry path: $registry"
  command -v jq >/dev/null || fail "Install jq to read Buildx image digests"
fi

docker buildx version >/dev/null
mkdir -p "$output"
work=$(mktemp -d "$output/.build.XXXXXX")
trap 'rm -rf "$work"' EXIT

build() {
  local key=$1 name=$2 folder=$3
  shift 3
  local repository="${registry:-localhost}/foresight-next-ai-services/$name"
  local ref="$repository:$tag" digest=""
  local args=(--file "$root/$folder/Dockerfile" --tag "$ref" --label "org.opencontainers.image.version=$version")
  if [[ -n $platform ]]; then args+=(--platform "$platform"); fi
  if [[ -n $registry ]]; then
    docker buildx build "${args[@]}" "$@" --push --metadata-file "$work/$name.json" "$root"
    digest=$(jq -er '."containerimage.digest"' "$work/$name.json")
    [[ $digest =~ ^sha256:[a-f0-9]{64}$ ]] || fail "Invalid registry digest for $name"
    ref="$repository@$digest"
  else
    docker buildx build "${args[@]}" "$@" --load "$root"
  fi
  printf '%s=%s\n' "$key" "$ref" >> "$work/images.env"
  if [[ $name != test-producer ]]; then
    printf 'image:\n  repository: "%s"\n  tag: "%s"\n  digest: "%s"\n' \
      "$repository" "$tag" "$digest" > "$work/$name.yaml"
  fi
}

if $gpu; then
  build LOAD_FORECASTING_IMAGE load-forecasting load-forecasting --build-arg VARIANT=gpu
  build NILM_IMAGE nilm nilm --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu118
  build WAKEUP_DETECTION_IMAGE wakeup-detection wakeup-detection --build-arg BASE_IMAGE=tensorflow/tensorflow:2.15.0-gpu
else
  build LOAD_FORECASTING_IMAGE load-forecasting load-forecasting
  build NILM_IMAGE nilm nilm
  build WAKEUP_DETECTION_IMAGE wakeup-detection wakeup-detection
fi

# Leave the last successful deployment settings intact if a build fails.
mv "$work"/*.yaml "$output/"
mv "$work/images.env" "$output/images.env"
echo "Compose and Helm settings written to $output"
