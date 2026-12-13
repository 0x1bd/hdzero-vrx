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
geometry="scale=-2:720:flags=lanczos,crop=960:720"
if [ "$(ffprobe -v error -select_streams v:0 -show_entries stream=width,height -of csv=p=0 "$source_video" | head -1)" = "1280,720" ]; then
  detected=$(ffmpeg -nostdin -ss "$start" -i "$source_video" -an -frames:v 120 -vf cropdetect=limit=24:round=2:reset=0 \
    -f null - 2>&1 | grep -o 'crop=[0-9]*' | tail -1 | cut -d= -f2)
  if [ "${detected:-1280}" -le 1000 ]; then
    geometry="crop=960:720:160:0"
  else
    geometry="scale=960:720:flags=lanczos"
  fi
fi
preroll=$(awk -v s="$start" 'BEGIN { print (s < 2 ? s : 2) }')
seek=$(awk -v s="$start" -v p="$preroll" 'BEGIN { print s - p }')
ffmpeg -loglevel error -nostdin -ss "$seek" -i "$source_video" -ss "$preroll" -an -frames:v "$frames" \
  -vf "$geometry" -f rawvideo -pix_fmt rgb0 "$work/frames.rgbx"
"$binary" dataset "$work/frames.rgbx" "$output" --snr "$snr" --fades "$fades" --seed "$seed" \
  --antennas "${ANTENNAS:-0}" --echoes "${ECHOES:-0}" --swing "${SWING:-0}" \
  ${LEAK:+--leak "$LEAK"} --overload "${OVERLOAD:-0}" 2>/dev/null
echo "$snr $fades" > "$output/channel.txt"
