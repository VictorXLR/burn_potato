import contextlib
import io
import json
import subprocess
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import gpu_benchmarks as bench


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.parser = bench.build_parser()

    def test_allocation_counts_device_buffers(self):
        cases = [
            (["gemm", "--size", "64", "--dtype", "fp16"], 3 * 64**2 * 2),
            (["vram-copy", "--mib", "8"], 16 * bench.MIB),
            (["host-transfer", "--mib", "8"], 8 * bench.MIB),
        ]
        for args, expected in cases:
            with self.subTest(args=args):
                self.assertEqual(bench.allocation_bytes(self.parser.parse_args(args)), expected)

    def test_time_budget_and_event_synchronization(self):
        start, stop, stream = Mock(), Mock(), Mock()
        start.elapsed_time.return_value = 2.5
        cuda = Mock()
        cuda.Event.side_effect = [start, stop]
        cuda.current_stream.return_value = stream
        kernel = Mock()
        clock = Mock(side_effect=[0, 0.1, 0.2, 1.0])
        self.assertEqual(bench.measure(cuda, kernel, 1, 4, 1, clock), [2.5])
        self.assertEqual(kernel.call_count, 2)
        stream.synchronize.assert_called_once()
        stop.synchronize.assert_called_once()

    def test_summary_uses_median_and_nearest_rank(self):
        summary = bench.summarize([10, 1, 3, 2], 10_000_000, "GB/s", 1e9)
        self.assertEqual(summary, {
            "iterations_completed": 4,
            "median_ms": 2.5,
            "p95_ms": 10,
            "rate_at_median": 4,
            "rate_unit": "GB/s",
        })

    def test_memory_guard_precedes_allocations(self):
        cuda = SimpleNamespace(
            is_available=lambda: True, device_count=lambda: 1,
            device=lambda _: contextlib.nullcontext(),
            mem_get_info=lambda _: (32 * bench.MIB, 64 * bench.MIB),
        )
        torch = SimpleNamespace(cuda=cuda, device=lambda *_: "cuda:0",
                                inference_mode=contextlib.nullcontext)
        with patch.object(bench, "prepare") as prepare:
            with self.assertRaisesRegex(ValueError, "25% of free VRAM"):
                bench.run(torch, self.parser.parse_args(["vram-copy", "--mib", "8"]))
            prepare.assert_not_called()

    def test_gemm_reports_device_rate_without_timing_allocations(self):
        stream, start, stop = Mock(), Mock(), Mock()
        start.elapsed_time.return_value = 1.0
        cuda = SimpleNamespace(
            is_available=lambda: True, device_count=lambda: 1,
            device=lambda _: contextlib.nullcontext(),
            mem_get_info=lambda _: (256 * bench.MIB, 512 * bench.MIB),
            current_stream=lambda: stream, get_device_name=lambda _: "mock GPU",
            Event=Mock(side_effect=[start, stop]),
        )
        left, right, output = object(), object(), object()
        torch = SimpleNamespace(
            cuda=cuda, device=lambda *_: "cuda:0",
            inference_mode=contextlib.nullcontext, randn=Mock(side_effect=[left, right]),
            empty_like=Mock(return_value=output), mm=Mock(), __version__="test",
            version=SimpleNamespace(cuda="test"), float32="f32", float16="f16", bfloat16="bf16",
            backends=SimpleNamespace(cuda=SimpleNamespace(matmul=SimpleNamespace(allow_tf32=False))),
        )
        args = self.parser.parse_args(["--warmup", "0", "--iterations", "2", "gemm", "--size", "64"])
        report = bench.run(torch, args)
        self.assertEqual(report["rate_unit"], "TFLOP/s")
        self.assertAlmostEqual(report["rate_at_median"], 2 * 64**3 / 0.001 / 1e12)
        self.assertEqual(report["iterations_completed"], 2)
        self.assertEqual(report["gpu_buffer_bytes"], 3 * 64**2 * 4)
        self.assertEqual(torch.mm.call_count, 2)
        torch.mm.assert_called_with(left, right, out=output)
        torch.empty_like.assert_called_once_with(left)

    def test_transfer_uses_pinned_host_and_respects_direction(self):
        for direction in ("h2d", "d2h"):
            with self.subTest(direction=direction):
                device, host = Mock(), Mock()
                torch = SimpleNamespace(empty=Mock(side_effect=[device, host]), uint8="uint8")
                options = self.parser.parse_args(["host-transfer", "--mib", "4", "--direction", direction])
                operation, count, unit, scale = bench.prepare(torch, "cuda:0", options)
                operation()
                self.assertEqual(torch.empty.call_args.kwargs,
                                 {"dtype": "uint8", "device": "cpu", "pin_memory": True})
                target, source = (device, host) if direction == "h2d" else (host, device)
                target.copy_.assert_called_once_with(source, non_blocking=True)
                self.assertEqual((count, unit, scale), (4 * bench.MIB, "GB/s", 1e9))

    def test_cli_validation_does_not_need_pytorch(self):
        result = subprocess.run([sys.executable, bench.__file__, "gemm", "--size", "9000"],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)
        self.assertIn("must be between", result.stderr)

    def test_cli_prints_one_json_record(self):
        with patch.dict(sys.modules, {"torch": Mock()}), patch.object(bench, "run", return_value={"ok": True}):
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                self.assertEqual(bench.main(["gemm"]), 0)
            self.assertEqual(json.loads(output.getvalue()), {"ok": True})


    def test_attention_uses_full_prompt_or_fixed_decode_cache(self):
        for name, query_length, causal in (("prefill", 48, True), ("decode", 1, False)):
            with self.subTest(name=name):
                q, k, v = object(), object(), object()
                sdpa = Mock()
                torch = SimpleNamespace(
                    float32="f32", float16="f16", bfloat16="bf16",
                    randn=Mock(side_effect=[q, k, v]),
                    nn=SimpleNamespace(functional=SimpleNamespace(scaled_dot_product_attention=sdpa)),
                )
                args = self.parser.parse_args([name, "--sequence", "48", "--batch", "2"])
                operation, count, unit, scale = bench.prepare(torch, "cuda:0", args)
                self.assertEqual([call.args[0] for call in torch.randn.call_args_list],
                                 [(2, 8, query_length, 64), (2, 8, 48, 64), (2, 8, 48, 64)])
                operation()
                sdpa.assert_called_once_with(q, k, v, dropout_p=0.0, is_causal=causal)
                self.assertEqual((count, unit, scale), (2 * query_length, "query tokens/s", 1))

    def test_prefill_guard_accounts_for_nonfused_attention_and_rejects_large_jobs(self):
        cuda = SimpleNamespace(
            is_available=lambda: True, device_count=lambda: 1,
            device=lambda _: contextlib.nullcontext(),
            mem_get_info=lambda _: (64 * 1024 * bench.MIB, 80 * 1024 * bench.MIB),
        )
        torch = SimpleNamespace(cuda=cuda, device=lambda *_: "cuda:0",
                                inference_mode=contextlib.nullcontext)
        options = self.parser.parse_args(["prefill", "--sequence", "8192"])
        self.assertGreater(bench.working_set_budget(options), bench.allocation_bytes(options))
        with patch.object(bench, "prepare") as prepare:
            with self.assertRaisesRegex(ValueError, "exceeds 1 GiB"):
                bench.run(torch, options)
            prepare.assert_not_called()

    def test_training_step_zeroes_gradients_and_updates_parameters(self):
        model, optimizer, prediction, loss = Mock(), Mock(), MagicMock(), Mock()
        model.return_value = prediction
        prediction.__sub__.return_value.square.return_value.mean.return_value = loss
        inputs, targets = object(), object()
        torch = SimpleNamespace(
            float32="f32", randn=Mock(return_value=inputs), randn_like=Mock(return_value=targets),
            nn=SimpleNamespace(Linear=Mock(), GELU=Mock(), Sequential=Mock(return_value=model)),
            optim=SimpleNamespace(SGD=Mock(return_value=optimizer)),
        )
        args = self.parser.parse_args(["train-step", "--batch", "2", "--width", "32"])
        operation, count, unit, scale = bench.prepare(torch, "cuda:0", args)
        operation()
        model.assert_called_once_with(inputs)
        prediction.__sub__.assert_called_once_with(targets)
        optimizer.zero_grad.assert_called_once_with(set_to_none=True)
        loss.backward.assert_called_once_with()
        optimizer.step.assert_called_once_with()
        self.assertEqual((count, unit, scale), (2, "samples/s", 1))

    def test_training_uses_grad_context_and_emits_memory_measurements(self):
        cuda = SimpleNamespace(
            is_available=lambda: True, device_count=lambda: 1,
            device=lambda _: contextlib.nullcontext(),
            mem_get_info=lambda _: (512 * bench.MIB, 1024 * bench.MIB),
            current_stream=lambda: Mock(), get_device_name=lambda _: "mock GPU",
            reset_peak_memory_stats=Mock(), max_memory_allocated=Mock(return_value=33_554_432),
        )
        torch = SimpleNamespace(
            cuda=cuda, device=lambda *_: "cuda:0",
            inference_mode=Mock(), enable_grad=Mock(side_effect=contextlib.nullcontext),
            version=SimpleNamespace(cuda="test"), __version__="test",
            backends=SimpleNamespace(cuda=SimpleNamespace(matmul=SimpleNamespace(allow_tf32=False))),
        )
        options = self.parser.parse_args(["train-step", "--batch", "2", "--width", "32"])
        operation = (Mock(), 2, "samples/s", 1)
        with patch.object(bench, "prepare", return_value=operation):
            with patch.object(bench, "measure", return_value=[2]):
                report = bench.run(torch, options)
        torch.enable_grad.assert_called_once_with()
        torch.inference_mode.assert_not_called()
        cuda.reset_peak_memory_stats.assert_called_once_with("cuda:0")
        self.assertEqual(report["cuda_peak_allocated_bytes"], 33_554_432)
        self.assertGreater(report["working_set_budget_bytes"], report["gpu_buffer_bytes"])
        self.assertEqual(report["rate_at_median"], 1000)


if __name__ == "__main__":
    unittest.main()
