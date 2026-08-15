"""
ConvNeXt-Small Production Inference Benchmarking Engine (Module 6).

Provides:
- Steady-state inference latency measurement separate from metric calculation
- Proper CUDA warm-up phase (10 batches) and CUDA synchronization
- High-precision latency statistics: mean, median (p50), p95 (batch and per-image)
- Throughput calculation (images/sec)
- GPU memory monitoring: allocated, reserved, peak allocated, peak reserved VRAM
- CPU benchmark compatibility with explicit `cuda_available = false` tracking
- JSON report generation for benchmark artifacts
"""

import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


def run_inference_benchmark(
    model: nn.Module,
    device: torch.device,
    batch_size: int = 32,
    image_size: int = 224,
    channels: int = 3,
    num_warmup: int = 10,
    num_measured: int = 50,
    dataloader: Optional[DataLoader] = None,
    output_json_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """
    Benchmark inference latency and GPU memory under model.eval() and torch.no_grad().

    Protocol:
    1. Verify model is in eval() mode.
    2. Warmup phase: run num_warmup batches to trigger JIT / CUDA engine initialization.
    3. Reset peak CUDA memory statistics.
    4. Measured phase: run num_measured iterations with high-resolution timing.
    5. Synchronize CUDA before and after every measured forward pass.
    6. Compute mean, median (p50), and p95 latencies and throughput.
    7. Collect GPU VRAM allocations and save JSON report.
    """
    model.eval()
    is_cuda = device.type == "cuda" and torch.cuda.is_available()

    # Pre-generate synthetic batch if dataloader is not provided or runs out of batches
    dummy_batch = torch.randn(batch_size, channels, image_size, image_size, device=device)

    # 1. Warmup Phase (10 batches)
    with torch.no_grad():
        if dataloader is not None:
            loader_iter = iter(dataloader)
            for _ in range(num_warmup):
                try:
                    batch, _ = next(loader_iter)
                    batch = batch.to(device, non_blocking=True)
                except StopIteration:
                    loader_iter = iter(dataloader)
                    batch, _ = next(loader_iter)
                    batch = batch.to(device, non_blocking=True)
                _ = model(batch)
        else:
            for _ in range(num_warmup):
                _ = model(dummy_batch)

        if is_cuda:
            torch.cuda.synchronize(device)

    # 2. Reset GPU Peak Memory Stats
    if is_cuda:
        torch.cuda.reset_peak_memory_stats(device)

    # 3. Measured Phase (50 batches)
    batch_latencies_ms: List[float] = []
    total_images_processed = 0

    with torch.no_grad():
        if dataloader is not None:
            loader_iter = iter(dataloader)
            for _ in range(num_measured):
                try:
                    batch, _ = next(loader_iter)
                except StopIteration:
                    loader_iter = iter(dataloader)
                    batch, _ = next(loader_iter)

                cur_batch_size = batch.size(0)
                batch = batch.to(device, non_blocking=True)

                if is_cuda:
                    torch.cuda.synchronize(device)

                t0 = time.perf_counter()
                _ = model(batch)
                if is_cuda:
                    torch.cuda.synchronize(device)
                t1 = time.perf_counter()

                latency_ms = (t1 - t0) * 1000.0
                batch_latencies_ms.append(latency_ms)
                total_images_processed += cur_batch_size
        else:
            for _ in range(num_measured):
                if is_cuda:
                    torch.cuda.synchronize(device)

                t0 = time.perf_counter()
                _ = model(dummy_batch)
                if is_cuda:
                    torch.cuda.synchronize(device)
                t1 = time.perf_counter()

                latency_ms = (t1 - t0) * 1000.0
                batch_latencies_ms.append(latency_ms)
                total_images_processed += batch_size

    # 4. Compute Statistics
    mean_batch_lat = float(np.mean(batch_latencies_ms))
    p50_batch_lat = float(np.median(batch_latencies_ms))
    p95_batch_lat = float(np.percentile(batch_latencies_ms, 95))
    min_batch_lat = float(np.min(batch_latencies_ms))
    max_batch_lat = float(np.max(batch_latencies_ms))

    eff_batch_size = batch_size if dataloader is None else (total_images_processed / num_measured)
    mean_per_img_lat = mean_batch_lat / max(1.0, eff_batch_size)
    p50_per_img_lat = p50_batch_lat / max(1.0, eff_batch_size)
    p95_per_img_lat = p95_batch_lat / max(1.0, eff_batch_size)

    total_time_sec = sum(batch_latencies_ms) / 1000.0
    throughput = float(total_images_processed / total_time_sec) if total_time_sec > 0 else 0.0

    # 5. GPU Memory Statistics
    if is_cuda:
        gpu_name = torch.cuda.get_device_name(device)
        cuda_runtime = str(torch.version.cuda)
        alloc_mb = round(torch.cuda.memory_allocated(device) / (1024**2), 2)
        res_mb = round(torch.cuda.memory_reserved(device) / (1024**2), 2)
        peak_alloc_mb = round(torch.cuda.max_memory_allocated(device) / (1024**2), 2)
        peak_res_mb = round(torch.cuda.max_memory_reserved(device) / (1024**2), 2)
    else:
        gpu_name = "N/A"
        cuda_runtime = "N/A"
        alloc_mb = 0.0
        res_mb = 0.0
        peak_alloc_mb = 0.0
        peak_res_mb = 0.0

    benchmark_report = {
        "device": device.type,
        "cuda_available": bool(is_cuda),
        "gpu_name": gpu_name,
        "cuda_runtime": cuda_runtime,
        "batch_size": int(batch_size),
        "num_warmup_batches": int(num_warmup),
        "num_measured_batches": int(num_measured),
        "total_images_benchmarked": int(total_images_processed),
        "mean_batch_latency_ms": round(mean_batch_lat, 4),
        "median_batch_latency_ms": round(p50_batch_lat, 4),
        "p95_batch_latency_ms": round(p95_batch_lat, 4),
        "min_batch_latency_ms": round(min_batch_lat, 4),
        "max_batch_latency_ms": round(max_batch_lat, 4),
        "mean_per_image_latency_ms": round(mean_per_img_lat, 4),
        "median_per_image_latency_ms": round(p50_per_img_lat, 4),
        "p95_per_image_latency_ms": round(p95_per_img_lat, 4),
        "throughput_images_per_sec": round(throughput, 2),
        "memory_allocated_mb": alloc_mb,
        "memory_reserved_mb": res_mb,
        "peak_memory_allocated_mb": peak_alloc_mb,
        "peak_memory_reserved_mb": peak_res_mb,
    }

    if output_json_path is not None:
        out_p = Path(output_json_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with open(out_p, "w", encoding="utf-8") as f:
            json.dump(benchmark_report, f, indent=4)

    return benchmark_report
