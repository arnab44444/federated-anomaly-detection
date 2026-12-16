import time
import os
import torch
import numpy as np

def benchmark_model_efficiency(model, sample_input, device='cpu', num_runs=200, warmup=20):
    """
    Comprehensive Edge Efficiency & Latency Benchmark.
    Measures:
    1. Parameter count (Total & Trainable)
    2. Estimated memory footprint (MB/KB)
    3. Per-sample/window inference latency (mean, std, p95) on specified device
    """
    model = model.to(device)
    model.eval()
    
    # 1. Parameter metrics
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    model_size_kb = (total_params * 4) / 1024.0 # Float32 is 4 bytes
    
    # Prepare sample input
    if isinstance(sample_input, tuple) or isinstance(sample_input, list):
        sample_input = [x.to(device) if torch.is_tensor(x) else x for x in sample_input]
    else:
        sample_input = sample_input.to(device)
        
    # Warmup runs
    with torch.no_grad():
        for _ in range(warmup):
            if isinstance(sample_input, list):
                _ = model(*sample_input)
            else:
                _ = model(sample_input)
                
    # Timed runs
    latencies = []
    with torch.no_grad():
        for _ in range(num_runs):
            if device.startswith('cuda') and torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            
            if isinstance(sample_input, list):
                _ = model(*sample_input)
            else:
                _ = model(sample_input)
                
            if device.startswith('cuda') and torch.cuda.is_available():
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            latencies.append((t1 - t0) * 1000.0) # in milliseconds
            
    latencies = np.array(latencies)
    
    return {
        'total_params': total_params,
        'trainable_params': trainable_params,
        'model_size_kb': float(model_size_kb),
        'device': str(device),
        'mean_latency_ms': float(np.mean(latencies)),
        'std_latency_ms': float(np.std(latencies)),
        'p95_latency_ms': float(np.percentile(latencies, 95)),
        'throughput_samples_per_sec': float(1000.0 / np.mean(latencies))
    }
