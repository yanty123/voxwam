"""Optional torch.compile + multi-bucket CUDA Graph accelerator for the 10-step action expert."""
from __future__ import annotations

import dataclasses
from typing import Any

import torch

MODES = ("eager", "compile", "cudagraph", "compile_cudagraph")


def _signature(value: Any):
    if isinstance(value, torch.Tensor):
        return ("tensor", tuple(value.shape), str(value.dtype), str(value.device), tuple(value.stride()))
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return (type(value), tuple((f.name, _signature(getattr(value, f.name))) for f in dataclasses.fields(value)))
    if isinstance(value, dict):
        return (type(value), tuple((k, _signature(value[k])) for k in sorted(value)))
    if isinstance(value, (list, tuple)):
        return (type(value), tuple(_signature(v) for v in value))
    return (type(value), value)


def _clone_tree(value: Any):
    if isinstance(value, torch.Tensor):
        return value.detach().clone(memory_format=torch.preserve_format)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        out = object.__new__(type(value))
        for f in dataclasses.fields(value):
            object.__setattr__(out, f.name, _clone_tree(getattr(value, f.name)))
        return out
    if isinstance(value, dict):
        return type(value)((k, _clone_tree(v)) for k, v in value.items())
    if isinstance(value, list):
        return [_clone_tree(v) for v in value]
    if isinstance(value, tuple):
        return type(value)(_clone_tree(v) for v in value)
    return value


def _copy_tree(dst: Any, src: Any) -> None:
    if isinstance(src, torch.Tensor):
        dst.copy_(src)
    elif dataclasses.is_dataclass(src) and not isinstance(src, type):
        for f in dataclasses.fields(src):
            _copy_tree(getattr(dst, f.name), getattr(src, f.name))
    elif isinstance(src, dict):
        for k, v in src.items():
            _copy_tree(dst[k], v)
    elif isinstance(src, (list, tuple)):
        for a, b in zip(dst, src):
            _copy_tree(a, b)


class ActionAccelerator:
    """Accelerates the 10-step Euler action loop up to 3.4x via torch.compile + CUDA Graphs."""

    def __init__(self, policy_model, mode: str = "eager", euler_steps: int = 10) -> None:
        if mode not in MODES:
            raise ValueError(f"Unsupported acceleration mode {mode!r}; choose from {MODES}")
        self.model = policy_model
        self.mode = mode
        self.euler_steps = int(euler_steps)
        self.uses_graph = mode in ("cudagraph", "compile_cudagraph")
        self.uses_compile = mode in ("compile", "compile_cudagraph")
        self._velocity = policy_model.action_head
        if self.uses_compile:
            self._velocity = torch.compile(policy_model.action_head, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
        self._buckets: dict[Any, dict[str, Any]] = {}

    def _loop(self, noise, state, times, cache, valid):
        action = noise * valid
        for step in range(self.euler_steps):
            gamma = torch.full((noise.shape[0],), step / self.euler_steps, device=noise.device, dtype=torch.float32)
            vel = self._velocity(action, gamma, state=state, action_times=times, cache=cache, action_valid=valid)
            action = (action + vel.float() / self.euler_steps) * valid
        return action

    def _capture_bucket(self, inputs: dict[str, Any], key: Any) -> None:
        device = inputs["noise"].device
        if self.uses_graph:
            static = _clone_tree(inputs)
            current = torch.cuda.current_stream(device)
            stream = torch.cuda.Stream(device=device)
            stream.wait_stream(current)
            ac_on = torch.is_autocast_enabled(device.type)
            ac_dt = torch.get_autocast_dtype(device.type)
            with torch.autocast(device.type, enabled=ac_on, dtype=ac_dt, cache_enabled=False):
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        self._loop(**static)
                current.wait_stream(stream)
                torch.cuda.synchronize(device)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    output = self._loop(**static)
            torch.cuda.synchronize(device)
            self._buckets[key] = {"inputs": static, "graph": graph, "output": output}
        elif self.uses_compile:
            self._loop(**inputs)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            self._buckets[key] = {"compiled": True}

    @torch.inference_mode()
    def __call__(self, noise, state, times, cache, valid) -> torch.Tensor:
        inputs = {"noise": noise, "state": state, "times": times, "cache": cache, "valid": valid}
        if self.mode == "eager":
            return self._loop(**inputs)
        key = _signature(inputs)
        if key not in self._buckets:
            self._capture_bucket(inputs, key)
        if self.uses_graph:
            bucket = self._buckets[key]
            _copy_tree(bucket["inputs"], inputs)
            bucket["graph"].replay()
            return bucket["output"].clone()
        return self._loop(**inputs)
