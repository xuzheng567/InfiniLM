"""External numerical oracle / microbenchmark for the packed GPTQ plugin.

Freeze this file outside the Agent's writable candidate before evaluating edits.
PyTorch is an independent test oracle, never the InfiniLM execution path.
"""

import argparse
import ctypes
import json
import statistics

import torch


def load(path):
    library = ctypes.CDLL(str(path))
    kernel = library.infinilm_metax_gptq_v1
    kernel.argtypes = (
        [ctypes.c_void_p] * 6 + [ctypes.c_int] * 4 + [ctypes.c_float, ctypes.c_void_p]
    )
    kernel.restype = ctypes.c_int
    return kernel


def pack(values, axis):
    pieces = torch.unbind(values.to(torch.int64), dim=axis)
    return (
        sum(value << (4 * i) for i, value in enumerate(pieces))
        .to(torch.int32)
        .contiguous()
    )


def inputs(m, k, n, group, bias=False):
    group = k if group == -1 else group
    q = torch.randint(0, 16, (k // 8, 8, n), device="cuda", dtype=torch.int32)
    zero = torch.randint(0, 16, (k // group, n), device="cuda", dtype=torch.int32)
    scales = (torch.rand(k // group, n, device="cuda") * 0.015 + 0.001).half()
    a = torch.randn(m, k, device="cuda").half()
    b = torch.randn(n, device="cuda").half() if bias else None
    return (
        (
            a,
            pack(q, 1),
            pack(zero.reshape(k // group, n // 8, 8), 2),
            scales,
            b,
            torch.empty(m, n, device="cuda", dtype=torch.float16),
        ),
        q,
        zero,
    )


def invoke(kernel, tensors, group, alpha):
    a, w, z, s, b, out = tensors
    m, k = a.shape
    n = out.shape[1]
    status = kernel(
        a.data_ptr(),
        w.data_ptr(),
        z.data_ptr(),
        s.data_ptr(),
        b.data_ptr() if b is not None else None,
        out.data_ptr(),
        m,
        k,
        n,
        k if group == -1 else group,
        alpha,
        torch.cuda.current_stream().cuda_stream,
    )
    if status:
        raise RuntimeError(f"GPTQ kernel status {status}")


def correctness(kernel):
    rows = []
    shapes = [
        (1, 128, 64, 32),
        (7, 256, 128, 64),
        (3, 128, 64, 128),
        (2, 128, 64, -1),
        (1, 5120, 2048, 32),
        (16, 5120, 6144, 32),
        (1, 5120, 17408, 32),
        (1, 17408, 5120, 32),
    ]
    # Include alpha/bias and a non-default runtime stream.
    with torch.cuda.stream(torch.cuda.Stream()):
        for seed, (m, k, n, group) in enumerate(shapes):
            torch.manual_seed(100 + seed)
            tensors, q, zero = inputs(m, k, n, group, bias=bool(seed % 2))
            a, _, _, scales, bias, out = tensors
            g = k if group == -1 else group
            weight = (
                q.reshape(k, n).float() - (zero.float() + 1).repeat_interleave(g, 0)
            ) * scales.float().repeat_interleave(g, 0)
            alpha = 0.75 if seed % 2 else 1.0
            reference = (a.float() @ weight) * alpha
            if bias is not None:
                reference += bias.float()
            invoke(kernel, tensors, group, alpha)
            torch.cuda.current_stream().synchronize()
            torch.testing.assert_close(out.float(), reference, rtol=0.01, atol=0.015)
            rows.append(
                {
                    "shape": [m, k, n],
                    "group": group,
                    "max_abs_error": (out.float() - reference).abs().max().item(),
                }
            )
    return {"correct": True, "cases": rows}


def benchmark(kernel):
    rows = []
    # Independent timings; not an end-to-end model speedup claim.
    for shape in [
        (1, 5120, 2048),
        (1, 5120, 6144),
        (1, 5120, 17408),
        (1, 17408, 5120),
        (16, 5120, 6144),
        (838, 5120, 6144),
        (838, 17408, 5120),
    ]:
        tensors, _, _ = inputs(*shape, 32)
        for _ in range(5):
            invoke(kernel, tensors, 32, 1.0)
        torch.cuda.synchronize()
        samples = []
        for _ in range(5):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
                enable_timing=True
            )
            start.record()
            for _ in range(20):
                invoke(kernel, tensors, 32, 1.0)
            end.record()
            end.synchronize()
            samples.append(start.elapsed_time(end) / 20)
        rows.append(
            {
                "shape": list(shape),
                "samples_ms": samples,
                "median_ms": statistics.median(samples),
            }
        )
    return {"cases": rows, "latency_ms": sum(row["median_ms"] for row in rows)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", required=True)
    parser.add_argument("--mode", choices=["correctness", "benchmark"], required=True)
    args = parser.parse_args()
    kernel = load(args.library)
    print(
        json.dumps(
            correctness(kernel) if args.mode == "correctness" else benchmark(kernel)
        )
    )


if __name__ == "__main__":
    main()
