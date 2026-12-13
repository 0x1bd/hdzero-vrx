#!/bin/bash
set -euo pipefail
jobs=$1
script=$(cd "$(dirname "$0")" && pwd)/segment.sh
cd "${DATA:-$HOME/hdzero-data}"
while IFS=$'\t' read -r src start out snr fades seed ant echoes swing leak overload; do
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\0' "$src" "$start" "$out" "$snr" "$fades" "$seed" "$ant" "$echoes" "$swing" "${leak:-}" "${overload:-0}"
done < "$jobs" | xargs -0 -P "${PARALLEL:-6}" -n1 bash -c 'IFS=$'"'"'\t'"'"' read -r src start out snr fades seed ant echoes swing leak overload <<< "$0"; [ -f "$out/channel.txt" ] || { mkdir -p "$(dirname "$out")"; ANTENNAS=$ant ECHOES=$echoes SWING=$swing LEAK=$leak OVERLOAD=$overload "'"$script"'" "$src" "$start" "$out" "$snr" "$fades" "$seed" && echo "done $out"; }'
