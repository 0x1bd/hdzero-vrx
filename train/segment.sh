#!/bin/bash
set -euo pipefail
source_video=$1
start=$2
output=$3
snr=$4
fades=$5
seed=$6
frames=${FRAMES:-24}
binary=$(dirname "$0")/../target/release/hdzero-vrx
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
ffmpeg -loglevel error -nostdin -ss "$start" -i "$source_video" -an -frames:v "$frames" \
  -vf "scale=-2:720:flags=lanczos,crop=960:720" -f rawvideo -pix_fmt rgb0 "$work/frames.rgbx"
"$binary" dataset "$work/frames.rgbx" "$output" --snr "$snr" --fades "$fades" --seed "$seed" \
  --antennas "${ANTENNAS:-0}" --echoes "${ECHOES:-0}" --swing "${SWING:-0}" 2>/dev/null
echo "$snr $fades" > "$output/channel.txt"
