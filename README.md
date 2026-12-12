# 🥔 GPU Potato Project

A fun real-time GPU stress testing and visualization toolkit that turns your graphics card into a creative potato.

## Features

- **Real-time Visualizations**: Browser-based dashboard showing live animations
- **Mandelbrot Explorer**: GPU-accelerated Mandelbrot set visualization
- **Game Theory Simulator**: Watch strategies evolve in real-time
- **GPU Stress Testing**: Various methods to heat up your GPU
- **Performance Metrics**: Live GPU temperature and utilization monitoring

## Quick Start

1. Start the visualization server:

```bash
python viz_potato.py
```

2. Open your browser to `http://localhost:8050`

3. Run any simulation:

```bash
python burn_potato.py [option]
```

### Available Options

1. Basic GPU Stress Test
2. Game Theory Evolution
3. Advanced Game Theory (GPU-heavy)
4. Matrix Multiplication Benchmark
5. Mandelbrot Set Generator
6. GPU Noise Analysis
7. CNN Forward Pass Test

## Bounded CUDA benchmarks

The benchmark CLI runs separately from the dashboard and prints one JSON record
to stdout, suitable for comparisons between drivers, devices, or deployments.

```bash
python gpu_benchmarks.py --iterations 30 gemm --size 4096 --dtype fp16
python gpu_benchmarks.py vram-copy --mib 128
python gpu_benchmarks.py --device 0 host-transfer --direction h2d --mib 64
python gpu_benchmarks.py --device 0 host-transfer --direction d2h --mib 64
python gpu_benchmarks.py prefill --sequence 1024 --dtype fp16
python gpu_benchmarks.py decode --sequence 4096 --batch 4
python gpu_benchmarks.py train-step --width 512 --batch 64
```

- **GEMM:** square matrix multiplication in FP32, FP16, or BF16, reporting TFLOP/s.
- **VRAM copy:** effective device-copy GB/s (one read plus one write). Pick a
  buffer larger than the GPU's cache to approximate device-memory bandwidth.
- **Host transfer:** one-way GB/s between pinned host memory and the selected GPU.
- **Prefill:** causal attention over a synthetic prompt, reported in query tokens/s.
- **Decode:** one query token per sequence over a fixed synthetic KV cache,
  reported in query tokens/s. Does not generate text or grow the cache.
- **Train step:** FP32 MLP forward pass, backward pass, and SGD update on a
  synthetic batch, reported in samples/s.

The two attention jobs use [PyTorch SDPA](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)
with automatic backend selection and require PyTorch 2.0+. No model weights are downloaded.

The report includes device/runtime details and median/p95 CUDA-event latency.
The preflight memory budget cannot exceed 25% of currently free VRAM. Prefill,
decode, and train-step also reject estimates over 1 GiB and report estimated
working-set and peak PyTorch allocation bytes. These are not hard VRAM limits;
CUDA and individual kernels can allocate extra workspace.
Warmup, iterations, and launch time are bounded; the time limit does not interrupt
a GPU operation already in flight, and allocation/setup is outside timing.
No dashboard, external service, or model download is required. These are
microbenchmarks, not end-to-end model serving throughput tests. Run them only on
devices you control and avoid GPUs serving other workloads.

## Requirements

- Python 3.8+
- PyTorch with CUDA support
- Plotly & Dash
- NumPy
- A CUDA-capable GPU (the more powerful, the better)

## Fun Facts

- The Mandelbrot visualization uses complex number operations on the GPU
- The Game Theory simulator implements evolutionary dynamics
- All visualizations update in real-time without saving files
- Your GPU might actually get warm (hence the potato) 🔥

## Safety Note

This project is designed for fun and educational purposes. While it won't damage your GPU (modern GPUs have thermal protection), it will make it work hard. Monitor your temperatures!
