"""Finite, machine-readable PyTorch/CUDA microbenchmarks."""

import argparse
import json
import math
import statistics
import sys
import time


MIB = 1024**2
DTYPE_BYTES = {"fp32": 4, "fp16": 2, "bf16": 2}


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
    return parser


def allocation_bytes(args):
    if args.workload == "gemm":
        return 3 * args.size**2 * DTYPE_BYTES[args.dtype]
    if args.workload == "vram-copy":
        return 2 * args.mib * MIB
    return args.mib * MIB


def prepare(torch, device, args):
    """Allocate once and return an operation, a work count, and its rate unit."""
    if args.workload == "gemm":
        dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[args.dtype]
        if args.dtype == "bf16" and not torch.cuda.is_bf16_supported():
            raise ValueError("the selected CUDA device does not support BF16")
        shape = (args.size, args.size)
        left = torch.randn(shape, dtype=dtype, device=device)
        right = torch.randn(shape, dtype=dtype, device=device)
        output = torch.empty_like(left)
        return lambda: torch.mm(left, right, out=output), 2 * args.size**3, "TFLOP/s", 1e12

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
    with cuda.device(device), torch.inference_mode():
        free, total = cuda.mem_get_info(device)
        needed = allocation_bytes(args)
        # Include all of the explicit CUDA tensors; backend workspace/context
        # overhead is not predictable, so leave the rest of VRAM untouched.
        if needed > free // 4:
            raise ValueError(
                f"requested buffers ({needed / MIB:g} MiB) exceed 25% of free VRAM "
                f"({free / MIB:.0f} MiB); reduce --size or --mib"
            )
        operation, work, unit, scale = prepare(torch, device, args)
        cuda.current_stream().synchronize()
        samples = measure(cuda, operation, args.warmup, args.iterations, args.seconds)
        settings = vars(args).copy()
        if args.workload == "gemm":
            settings["allow_tf32"] = torch.backends.cuda.matmul.allow_tf32
        return {
            "schema_version": 1,
            "settings": settings,
            "device_name": cuda.get_device_name(device),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "vram_total_bytes": total,
            "vram_free_before_bytes": free,
            "gpu_buffer_bytes": needed,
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
