"""Finite, machine-readable PyTorch/CUDA microbenchmarks."""

import argparse
import json
import math
import statistics
import sys
import time


MIB = 1024**2
DTYPE_BYTES = {"fp32": 4, "fp16": 2, "bf16": 2}
ATTENTION_JOBS = ("prefill", "decode")
ML_JOBS = (*ATTENTION_JOBS, "train-step")
MAX_ML_WORKING_SET = 1024 * MIB


def bounded_int(minimum, maximum):
    def parse(value):
        try:
            number = int(value)
        except ValueError:
            raise argparse.ArgumentTypeError("expected an integer") from None
        if not minimum <= number <= maximum:
            raise argparse.ArgumentTypeError(f"must be between {minimum} and {maximum}")
        return number

    return parse


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=bounded_int(0, 1024), default=0,
                        help="CUDA device index after CUDA_VISIBLE_DEVICES (default: 0)")
    parser.add_argument("--iterations", type=bounded_int(1, 100), default=20)
    parser.add_argument("--warmup", type=bounded_int(0, 10), default=3)
    parser.add_argument("--seconds", type=bounded_int(1, 60), default=10,
                        help="stop launching work after this many seconds (default: 10)")
    modes = parser.add_subparsers(dest="workload", required=True)
    gemm = modes.add_parser("gemm", help="square matrix multiplication")
    gemm.add_argument("--size", type=bounded_int(64, 8192), default=2048)
    gemm.add_argument("--dtype", choices=DTYPE_BYTES, default="fp32")
    vram = modes.add_parser("vram-copy", help="device-to-device copy on one GPU")
    vram.add_argument("--mib", type=bounded_int(1, 512), default=64, help="MiB per buffer")
    host = modes.add_parser("host-transfer", help="one-way pinned host/GPU copy")
    host.add_argument("--mib", type=bounded_int(1, 256), default=64, help="MiB per buffer")
    host.add_argument("--direction", choices=("h2d", "d2h"), default="h2d")
    for name, help_text, sequence in (
        ("prefill", "causal attention over a full prompt", 1024),
        ("decode", "single-token attention over a fixed KV cache", 4096),
    ):
        attention = modes.add_parser(name, help=help_text)
        attention.add_argument("--batch", type=bounded_int(1, 8), default=1)
        attention.add_argument("--heads", type=bounded_int(1, 32), default=8)
        attention.add_argument("--head-dim", type=bounded_int(16, 128), default=64)
        attention.add_argument("--sequence", type=bounded_int(16, 8192), default=sequence,
                               help="prompt or existing cache tokens per sequence")
        attention.add_argument("--dtype", choices=DTYPE_BYTES, default="fp16")
    train = modes.add_parser("train-step", help="FP32 MLP forward, backward, and SGD update")
    train.add_argument("--batch", type=bounded_int(1, 512), default=64)
    train.add_argument("--width", type=bounded_int(32, 2048), default=512)
    return parser


def attention_shapes(args):
    """Return query and key/value shapes in batch, heads, sequence, head order."""
    query_tokens = args.sequence if args.workload == "prefill" else 1
    return ((args.batch, args.heads, query_tokens, args.head_dim),
            (args.batch, args.heads, args.sequence, args.head_dim))


def allocation_bytes(args):
    if args.workload == "gemm":
        return 3 * args.size**2 * DTYPE_BYTES[args.dtype]
    if args.workload == "vram-copy":
        return 2 * args.mib * MIB
    if args.workload in ATTENTION_JOBS:
        query, kv = attention_shapes(args)
        return (2 * math.prod(query) + 2 * math.prod(kv)) * DTYPE_BYTES[args.dtype]
    if args.workload == "train-step":
        # Two linear layers (width → 4*width → width), inputs, and targets.
        return 4 * (8 * args.width**2 + 5 * args.width + 2 * args.batch * args.width)
    return args.mib * MIB


def working_set_budget(args):
    """Estimate VRAM to reserve before starting; backend allocations can vary."""
    buffers = allocation_bytes(args)
    if args.workload in ATTENTION_JOBS:
        query, kv = attention_shapes(args)
        # Allow four fp32 attention-sized temporaries in case SDPA uses math
        # rather than a fused kernel, plus fp32 copies of Q/K/V/output.
        score_elements = args.batch * args.heads * query[2] * kv[2]
        return max(buffers, (2 * math.prod(query) + 2 * math.prod(kv)) * 4) + 16 * score_elements
    if args.workload == "train-step":
        # Reserve room for parameter gradients and eager forward/backward intermediates.
        return 2 * buffers + 4 * 24 * args.batch * args.width
    return buffers


def torch_dtype(torch, dtype):
    if dtype == "bf16" and not torch.cuda.is_bf16_supported():
        raise ValueError("the selected CUDA device does not support BF16")
    return {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[dtype]


def prepare(torch, device, args):
    """Allocate once and return an operation, a work count, and its rate unit."""
    if args.workload == "gemm":
        dtype = torch_dtype(torch, args.dtype)
        shape = (args.size, args.size)
        left = torch.randn(shape, dtype=dtype, device=device)
        right = torch.randn(shape, dtype=dtype, device=device)
        output = torch.empty_like(left)
        return lambda: torch.mm(left, right, out=output), 2 * args.size**3, "TFLOP/s", 1e12

    if args.workload in ATTENTION_JOBS:
        dtype = torch_dtype(torch, args.dtype)
        sdpa = getattr(torch.nn.functional, "scaled_dot_product_attention", None)
        if sdpa is None:
            raise ValueError("prefill and decode require PyTorch 2.0 or newer")
        query_shape, kv_shape = attention_shapes(args)
        query = torch.randn(query_shape, dtype=dtype, device=device)
        key = torch.randn(kv_shape, dtype=dtype, device=device)
        value = torch.randn(kv_shape, dtype=dtype, device=device)
        # Decode attends to a fixed cache with no future tokens. A non-square
        # causal mask would otherwise hide most cache positions.
        return (
            lambda: sdpa(
                query, key, value, dropout_p=0.0, is_causal=args.workload == "prefill"
            ),
            args.batch * query_shape[2], "query tokens/s", 1,
        )
    if args.workload == "train-step":
        options = {"device": device, "dtype": torch.float32}
        model = torch.nn.Sequential(
            torch.nn.Linear(args.width, 4 * args.width, **options),
            torch.nn.GELU(),
            torch.nn.Linear(4 * args.width, args.width, **options),
        )
        inputs = torch.randn((args.batch, args.width), dtype=torch.float32, device=device)
        targets = torch.randn_like(inputs)
        optimizer = torch.optim.SGD(model.parameters(), lr=1e-3, foreach=False)

        def train_step():
            optimizer.zero_grad(set_to_none=True)
            loss = (model(inputs) - targets).square().mean()
            loss.backward()
            optimizer.step()

        return train_step, args.batch, "samples/s", 1

    size = args.mib * MIB
    gpu = torch.empty(size, dtype=torch.uint8, device=device)
    if args.workload == "vram-copy":
        gpu.random_(0, 256)  # Touch source pages with nonuniform data.
        output = torch.empty_like(gpu)
        return lambda: output.copy_(gpu), 2 * size, "GB/s", 1e9

    host = torch.empty(size, dtype=torch.uint8, device="cpu", pin_memory=True)
    if args.direction == "h2d":
        host.random_(0, 256)
        return lambda: gpu.copy_(host, non_blocking=True), size, "GB/s", 1e9
    gpu.random_(0, 256)
    return lambda: host.copy_(gpu, non_blocking=True), size, "GB/s", 1e9


def measure(cuda, operation, warmup, iterations, seconds, clock=time.monotonic):
    deadline = clock() + seconds
    for _ in range(warmup):
        if clock() >= deadline:
            break
        operation()
        # Check the deadline between launches, including during warmup.
        cuda.current_stream().synchronize()

    start, stop = cuda.Event(enable_timing=True), cuda.Event(enable_timing=True)
    samples = []
    for _ in range(iterations):
        if clock() >= deadline:
            break
        start.record()
        operation()
        stop.record()
        stop.synchronize()
        elapsed = start.elapsed_time(stop)
        if not math.isfinite(elapsed) or elapsed <= 0:
            raise RuntimeError("CUDA event returned an invalid duration; try a larger workload")
        samples.append(elapsed)
    if not samples:
        raise RuntimeError("time budget elapsed during warmup; lower --warmup or increase --seconds")
    return samples


def summarize(samples, work, unit, scale):
    median = statistics.median(samples)
    sorted_samples = sorted(samples)
    return {
        "iterations_completed": len(samples),
        "median_ms": median,
        "p95_ms": sorted_samples[math.ceil(0.95 * len(samples)) - 1],
        "rate_at_median": work / (median / 1000) / scale,
        "rate_unit": unit,
    }


def run(torch, args):
    cuda = torch.cuda
    if not cuda.is_available() or args.device >= cuda.device_count():
        raise ValueError(f"CUDA device {args.device} is not available; check PyTorch and CUDA visibility")

    device = torch.device("cuda", args.device)
    ml_job = args.workload in ML_JOBS
    grad_context = torch.enable_grad() if args.workload == "train-step" else torch.inference_mode()
    with cuda.device(device), grad_context:
        free, total = cuda.mem_get_info(device)
        needed = allocation_bytes(args)
        budget = working_set_budget(args)
        if ml_job and budget > MAX_ML_WORKING_SET:
            raise ValueError("estimated working set exceeds 1 GiB; lower the job dimensions")
        # Include all of the explicit CUDA tensors; backend workspace/context
        # overhead is not predictable, so leave the rest of VRAM untouched.
        if budget > free // 4:
            raise ValueError(
                f"requested working set ({budget / MIB:g} MiB) exceeds 25% of free VRAM "
                f"({free / MIB:.0f} MiB); reduce the job dimensions"
            )
        if ml_job:
            cuda.reset_peak_memory_stats(device)
        operation, work, unit, scale = prepare(torch, device, args)
        cuda.current_stream().synchronize()
        samples = measure(cuda, operation, args.warmup, args.iterations, args.seconds)
        settings = vars(args).copy()
        if args.workload in ("gemm", *ML_JOBS):
            settings["allow_tf32"] = torch.backends.cuda.matmul.allow_tf32
        ml_memory = ({
            "working_set_budget_bytes": budget,
            "cuda_peak_allocated_bytes": cuda.max_memory_allocated(device),
        } if ml_job else {})
        return {
            "schema_version": 1,
            "settings": settings,
            "device_name": cuda.get_device_name(device),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "vram_total_bytes": total,
            "vram_free_before_bytes": free,
            "gpu_buffer_bytes": needed,
            **ml_memory,
            **summarize(samples, work, unit, scale),
        }


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        import torch
    except ImportError:
        print("error: install a CUDA-enabled PyTorch build", file=sys.stderr)
        return 1
    try:
        print(json.dumps(run(torch, args), allow_nan=False))
    except (ValueError, RuntimeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
