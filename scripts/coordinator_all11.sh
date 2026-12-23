#!/usr/bin/env bash
set -euo pipefail
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
export USER_CONFIG_PATH=${OPT_ROOT}/hotswap_1p1d/coord.json
ip=${VLLM_HOST_IP:-127.0.0.1}
exec python3 -m coord --host "$ip" --port 21310 --dispatch-mode cpcd --prefill "$ip:21313" --decode "$ip:21212"
