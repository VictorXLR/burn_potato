"""Every built-in experiment must start, publish output and stop cleanly on CPU."""

import time

import pytest
import torch

from potato import registry
from potato.hub import Hub
from potato.runner import Runner

# Small problem sizes so the whole suite runs in seconds on a laptop CPU.
SMALL = {
    "burn": {"size": 256, "memory_mb": 16},
    "matmul_bench": {"sizes": "64,128", "iters": 2},
    "bandwidth": {"sizes_mb": "1,4"},
    "cnn_bench": {"batch_sizes": "2,4", "image_size": 16, "width": 8, "depth": 2, "iters": 2},
    "potato_score": {},
    "mandelbrot": {"width": 128, "max_iter": 32},
    "julia": {"width": 128, "max_iter": 32},
    "attractor": {"particles": 10_000, "size": 128},
    "replicator": {},
    "evolve_cooperation": {"agents": 32, "rounds": 5},
    "spatial_dilemma": {"size": 31},
    "life": {"size": 64},
    "reaction_diffusion": {"size": 64, "steps_per_frame": 4},
    "nbody": {"bodies": 256, "size": 128},
    "noise_stats": {"samples": 100_000},
}

FINITE = {"matmul_bench", "bandwidth", "cnn_bench", "potato_score"}


@pytest.fixture(scope="module")
def experiments():
    return registry.discover()


def test_all_builtins_are_covered(experiments):
    builtin = {n for n, e in experiments.items() if e.source == "builtin"}
    assert builtin == set(SMALL), "add new experiments to SMALL so they get smoke-tested"
    assert not registry.LOAD_ERRORS


@pytest.mark.parametrize("name", sorted(SMALL))
def test_experiment_runs(name, tmp_path, experiments):
    hub = Hub()
    runner = Runner(hub, torch.device("cpu"), results_dir=tmp_path, max_fps=1000)
    run = runner.start(name, SMALL[name])
    run.thread.join(timeout=90 if name == "potato_score" else 1.5)
    if name in FINITE:
        assert not run.thread.is_alive(), f"{name} did not finish"
    else:
        # Poke interactive experiments with a click and a wheel event before stopping.
        runner.send_event(run.id, {"type": "click", "x": 0.4, "y": 0.6, "button": 0})
        runner.send_event(run.id, {"type": "wheel", "x": 0.5, "y": 0.5, "delta": -1})
        time.sleep(0.5)
        runner.stop(run.id)
        run.thread.join(timeout=30)
    assert not run.thread.is_alive(), f"{name} ignored stop"
    assert run.status in ("finished", "stopped"), run.error
    kinds = {item["kind"] for item in hub.snapshot([run.id])}
    assert kinds - {"log"}, f"{name} published nothing but logs"
    if name in FINITE:
        assert run.result_file and (tmp_path / run.result_file).exists()


def test_live_param_update_and_validation(experiments):
    runner = Runner(Hub(), torch.device("cpu"))
    run = runner.start("life", {"size": 32})
    try:
        runner.update_params(run.id, {"rule": "B36/S23", "steps_per_frame": "5"})
        assert run.params["steps_per_frame"] == 5
        with pytest.raises(ValueError):
            runner.update_params(run.id, {"size": 64})  # not live
        with pytest.raises(ValueError):
            runner.update_params(run.id, {"nope": 1})
    finally:
        runner.stop(run.id)
        run.thread.join(5)


def test_param_coercion_clamps_and_rejects():
    exp = registry.get("mandelbrot")
    params = exp.resolve_params({"max_iter": "999999", "auto_zoom": "false"})
    assert params["max_iter"] == 8000 and params["auto_zoom"] is False
    with pytest.raises(ValueError):
        exp.resolve_params({"formula": "nonsense"})
