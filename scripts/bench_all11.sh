#!/bin/bash
set -eo pipefail
suite=$(dirname "$0"); mode=$1; len=$2; conc=$3; rate=$4; count=$5
R=$(mktemp -d "$suite/${mode}_${len}_c${conc}_rr${rate}_XXXXXX")
echo "$R"
exec > "$R/driver.log" 2>&1
trap 'echo $? > "$R/exit_status"; if [[ -n "${mon:-}" ]]; then kill "$mon" 2>/dev/null || true; fi' EXIT
export R
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
cd /vllm-workspace/vllm-ascend/benchmark
python "${OPT_ROOT}/hotswap_1p1d/prepare_all11.py" "$suite" "$R" "$@"
python - "$mode" "$len" <<'PY'
import json, os, sys, requests
r = os.environ["R"]
with open(r + "/data/test.jsonl") as f:
    q = json.loads(f.readline())["question"]
resp = requests.post(
    "http://${VLLM_HOST_IP:-127.0.0.1}:21310/v1/chat/completions",
    json=dict(model="Qwen4-35B-A3B-W4A8C8-PLE-MXFP8", messages=[dict(role="user", content=q)], temperature=0, max_tokens=1),
    timeout=300,
)
resp.raise_for_status()
u = resp.json()["usage"]
print(u, flush=True)
assert u["prompt_tokens"] == int(sys.argv[2]), u
PY
for p in 21313 21212; do curl -fsS http://${VLLM_HOST_IP:-127.0.0.1}:$p/metrics > "$R/before-$p"; done
(while true; do date +%s; for p in 21313 21212; do echo "$p"; curl -fsS --max-time 3 http://${VLLM_HOST_IP:-127.0.0.1}:$p/metrics | grep -E "^vllm:(num_requests_(running|waiting)|generation_tokens_total|spec_decode_.*_total|prefix_cache_(hits|queries)_total|kv_cache_usage_perc)\{"; done; sleep 1; done) > "$R/engine_metrics.log" &
mon=$!
ais_bench "$R/run.py" --mode perf --debug --work-dir "$R" --num-warmups 0 > "$R/aisbench_raw.log" 2>&1
for p in 21313 21212; do curl -fsS http://${VLLM_HOST_IP:-127.0.0.1}:$p/metrics > "$R/after-$p"; done
