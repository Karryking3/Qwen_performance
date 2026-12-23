#!/usr/bin/env bash
set -eo pipefail
source "${OPT_ROOT}/hotswap_1p1d/env.sh"
export OPEN_RSI_V12_CMD_DIR=${OPT_ROOT}/hotswap_1p1d/cmd_p3
export VLLM_SERVER_DEV_MODE=1
source "${CANN_ENV:-/usr/local/Ascend/cann/set_env.sh}"
source "$ASCEND_HOME_PATH/share/info/ascendnpu-ir/bin/set_env.sh"
source /usr/local/Ascend/nnal/atb/set_env.sh --cxx_abi=${ATB_CXX_ABI:-1}
# Isolated worktrees/va_r2_s2b FIRST on PYTHONPATH (NEVER mutates user dirty vllm-ascend!)
export PYTHONPATH="${OPT_ROOT}/worktrees/va_r2_s2b:${PYTHONPATH:-}"
# P2-S3_pipelined FIRST (includes B8 MXFP8 GBSA fallback + pipelined TGR v2)
export ASCEND_CUSTOM_OPP_PATH="/opt/qwen4-p2s3-pipe/vendors/custom_transformer:${WORKSPACE_ROOT}/code/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer"
export LD_LIBRARY_PATH="$(python -c 'import mooncake;print(next(iter(mooncake.__path__)))'):/opt/qwen4-p2s3-pipe/vendors/custom_transformer/op_api/lib/:${WORKSPACE_ROOT}/code/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer/op_api/lib/:${LD_LIBRARY_PATH:-}"
export ASCEND_RT_VISIBLE_DEVICES=3
export VLLM_ASCEND_GBSA_KKVV_NZ=1
export Q4_R2_S2B_BUILD_DIR="${OPT_ROOT}/r2_s2b/build"
export Q4_R2_S2B_ATTN_ELF="gbsa_mxfp8_kkvv_nz_full16_tq8192_p28_mt44_dks_v2_chunk11.elf"
export Q4_R2_S2B_META_ELF="gbsa_union_meta_kkvv_v8d_noksg.elf"
export Q4_R2_S2B_DIRECT_KSCALE=1
export Q4_ROPE_ROWS=both
export Q4_QSA_BOUNDARY=1
export Q4_PLE_BODY=1
export Q4_RING8=1
export Q4_PACK8=1
export Q4_GDN_ROWS=2
export Q4_GDN_M4=1
export Q4_GATE_ROWS=4
export Q4_LOOKUP_ROWS=4
export Q4_GDN_OVERWRITE=1
export Q4_Z_PAIR=1
export Q4_INDEX_ROWS=4
export Q4_POOL8=1
export Q4_SPLIT_DENSE=1
export Q4_R2_S2B_SHADOW_SLAB=1
export Q4_R2_S2B_DUAL_WRITE=0
export Q4_R2_S2B_MAXTILES=44
export Q4_TGR_OPAPI_SO="/opt/qwen4-p2s3-pipe/vendors/custom_transformer/op_api/lib/libcust_opapi.so"
export Q4_R2_S2B_PROGS=28
export Q4_R2_S2B_MIN_KV=0
export VLLM_KV_CACHE_LAYOUT=BLHNC
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export VLLM_HOST_IP=${VLLM_HOST_IP:-127.0.0.1} OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VLLM_ENGINE_READY_TIMEOUT_S=2400
exec python3 -m redrsi_serve.vllm_entrypoint --model /mnt/share/weight/Qwen4-35B-A3B-W4A8C8-20261214   --host 0.0.0.0 --port 21313 --master-port 29313 --served-model-name Qwen4-35B-A3B-W4A8C8-PLE-MXFP8   --worker-extension-cls redrsi_serve.vllm_worker_extension.RSIWorkerExtension   --tokenizer-mode qwen4 --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3 --tensor-parallel-size 1 --quantization ascend --kv-cache-dtype mxfp8 --dtype bfloat16 --allowed-local-media-path /home/datasets/mmmupro --trust-remote-code   --override-generation-config '{"max_new_tokens":1048576}' --mamba-ssm-cache-dtype bfloat16 --max-model-len 1048576 --max-num-seqs 128 --max-num-batched-tokens 8192   --gpu-memory-utilization 0.55   --engram-config '{"cpu_offload":true}'   --enforce-eager --no-enable-prefix-caching   --kv-transfer-config '{"kv_connector": "MooncakeConnectorV2", "kv_role": "kv_producer", "kv_port": 32303, "kv_connector_extra_config": {"ascend_local_comm_res_path": "${OPS_ROOT}/scripts/hixl_local", "prefill": {"dp_size": 1, "tp_size": 1, "pp_size": 1}, "decode": {"dp_size": 1, "tp_size": 1, "pp_size": 1}}}'   --speculative-config '{"method":"mtp","num_speculative_tokens":2}'
