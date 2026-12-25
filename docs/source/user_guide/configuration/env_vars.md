# Environment Variables

vllm-ascend uses the following environment variables to configure the system:

**Note:** Some environment variables are being migrated to `--additional-config` options. These environment variables are still supported during the migration period, and it is recommended to use `--additional-config` for new deployments. See [Additional Configuration](additional_config.md) for details.

{{ include_code('vllm_ascend/envs.py', start_after='begin-env-vars-definition', end_before='end-env-vars-definition') }}

## DeepSeek V4.1 colocated rollout

Set `VLLM_ASCEND_DSV41_TP1=1` only on the inference workers of a colocated
DeepSeek V4.1 TP1 job. It defaults to `0`. Use the matching vLLM build with
head-aligned Engram DP groups, contiguous ranks per host and an HCCL data
parallel group. With 24 hash heads and 16 ranks per host, each of the eight
local Engram shards has two readers.

The option keeps unquantized routed experts in NZ format for in-place reload,
reduces graph metadata over HCCL and releases unused profiling allocations
before allocating a fixed-size KV cache. The HCCL path requires a device group
on every rank. Configure all workers consistently before they start.
