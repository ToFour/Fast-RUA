#!/usr/bin/env bash
# Run one Fast-RUA episode. Without a positional task, prompt on stdin.
set -e
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
motion=()
if [[ ${1:-} == --allow-motion ]]; then
    motion=(--allow-motion)
    shift
fi
if (( $# > 1 )) || [[ ${1:-} == --* ]]; then
    echo 'Usage: bash harness/scripts/piper.sh [--allow-motion] ["task"]' >&2
    exit 2
fi
task=${1:-}
if [[ -z $task ]]; then
    read -r -p '请输入本次任务：' task
fi
[[ $task =~ [^[:space:]] ]] || { echo '任务不能为空' >&2; exit 2; }
source ./env.bash
# Match the station's AgileX nodes even when the interactive shell selects Cyclone DDS.
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
echo "[ROS2] domain=$ROS_DOMAIN_ID rmw=$RMW_IMPLEMENTATION"
export OPENAI_API_KEY="${OPENAI_API_KEY:-local-only}"
exec "$PY" -u -m rua_harness.real.piper \
    --config harness/config/piper.json \
    --results runs/piper \
    "${motion[@]}" --instruction "$task"
