# UCCL-EP on NVIDIA CX-7: forced single-node RDMA benchmark

This guide runs the UCCL-EP low-latency dispatch benchmark with:

- One node and four NVIDIA GPU ranks.
- ConnectX-7 native InfiniBand.
- One distinct CX-7 HCA/port per rank, with a unique InfiniBand LID.
- A one-to-one GPU-to-nearest-HCA topology.
- Working GPUDirect RDMA registration through `nvidia_peermem`.
- 64 experts per rank, or 256 total experts.
- 128 input tokens per rank.
- Hidden size 7168.
- Top-8 routing.
- FP8 dispatch without running combine.

## 1. Force the CX-7 path for local ranks

Pass `--disable-ll-nvlink` to `bench/test_low_latency.py`. This flag:

- Sets `is_intranode=False` so `initialize_uccl()` starts the proxy workers on a
  single node.
- Skips RDMA-buffer CUDA IPC handles so local peer transfers go through the
  CPU proxy instead of NVLink P2P.
- Allows same-IP RDMA proxy peers so co-located ranks can connect over CX-7.

Rebuild UCCL-EP once after pulling these changes (see section 2). After that,
the flag alone toggles the forced CX-7 path at runtime.

Do not use `--disable-ll-nvlink` for workloads that should use NVLink/NVSwitch.

## 2. Build UCCL-EP

Build UCCL-EP:

```bash
export UCCL_ROOT=/path/to/uccl

cd "$UCCL_ROOT/ep"
./install_deps.sh
python setup.py clean
python setup.py install
python -c 'import torch; from uccl import ep; print(torch.cuda.get_device_name()); print(torch.version.cuda); print(ep.__file__)'
```

## 3. Configure CX-7

Do not export one fixed HCA name for the entire `torchrun`; that would force
all four ranks onto the same CX-7. Allow UCCL to select the nearest HCA from
each rank's physical GPU PCIe location:

```bash
unset UCCL_IB_HCA
unset NCCL_IB_HCA

export UCCL_SOCKET_IFNAME=<bootstrap-interface>
export NCCL_SOCKET_IFNAME="$UCCL_SOCKET_IFNAME"
```

This guide assumes native InfiniBand, so leave `UCCL_IB_GID_INDEX` /
`NCCL_IB_GID_INDEX` unset; path setup uses LIDs rather than RoCE GIDs. Set the
bootstrap interface assigned by the cluster. UCCL ranks the available HCAs by
PCIe distance from each GPU and selects the nearest active device. Check the
startup logs to confirm that ranks 0 through 3 selected four different expected
`mlx5_*` devices.

With one HCA per rank, same-port loopback is not required. Each source HCA has
a different LID from the destination HCA, so traffic follows the normal
port-to-port native InfiniBand path through the switch. The `--disable-ll-nvlink`
flag handles the TCP bootstrap same-IP case; that is separate from the InfiniBand
LID.

## 4. Run four ranks on one node

Expose four GPUs and launch one process per GPU:

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3

cd "$UCCL_ROOT/ep"
torchrun --standalone --nproc_per_node=4 \
  bench/test_low_latency.py \
  --num-tokens=128 \
  --hidden=7168 \
  --num-topk=8 \
  --num-experts=256 \
  --num-proxy-threads=4 \
  --channels-per-proxy=8 \
  --dispatch-only \
  --disable-ll-nvlink
```

EP64 means 64 local experts on every rank:

```text
256 total experts / 4 ranks = 64 experts per rank
```

FP8 dispatch is enabled by default. Use `--no-dispatch-use-fp8` for BF16.

`--dispatch-only` validates dispatch correctness and reports dispatch-only
end-to-end and kernel timing. It does not launch the low-latency combine
kernels.

## 5. Tune proxy threads, channels, and QPs

Use `--num-proxy-threads` and `--channels-per-proxy` to tune the proxy topology
at runtime. The defaults are four proxy threads and eight channels per proxy.
Supported values are:

- `--num-proxy-threads`: 1, 2, 4, 8, or 16.
- `--channels-per-proxy`: 2, 4, 8, or 16.

The defaults provide, per GPU rank:

- Four CPU proxy threads.
- Eight GPU-to-CPU submission channels per proxy.
- 32 total submission channels.
- One main RC data QP and two acknowledgement QPs per proxy and peer rank.

All channels owned by one proxy share that proxy's main data QP. Therefore:

- Increasing `--channels-per-proxy` increases submission queues, not QPs.
- Increasing `--num-proxy-threads` increases CPU threads, total channels, and
  main data QPs together.
- `num_qps_per_rank` in `ep/bench/buffer.py` does not configure UCCL QPs.

Change the two flags between benchmark invocations; no rebuild is required.
For a full sweep, run the section 4 command for each pair:

```bash
for num_proxy_threads in 1 2 4 8 16; do
  for channels_per_proxy in 2 4 8 16; do
    torchrun --standalone --nproc_per_node=4 \
      bench/test_low_latency.py \
      --num-tokens=128 \
      --hidden=7168 \
      --num-topk=8 \
      --num-experts=256 \
      --num-proxy-threads="$num_proxy_threads" \
      --channels-per-proxy="$channels_per_proxy" \
      --dispatch-only \
      --disable-ll-nvlink
  done
done
```

Provide at least `num_proxy_threads * 4` available CPU cores for four local GPU
ranks. CPU affinity and NUMA placement can materially affect latency.

Suggested channel counts per proxy are 2, 4, 8, and 16. Suggested proxy-thread
counts are 1, 2, 4, 8, and 16. Change one dimension at a time and treat the
default configuration of four threads and eight channels per proxy as the
reference.

Independent data-QP tuning is not available in the current low-latency
transport because QP ownership is tied to proxy threads.
