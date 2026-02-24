"""
FlashInfer-Bench Modal Cloud Benchmark Runner.

Automatically packs the solution from source files and runs benchmarks
on NVIDIA B200 GPUs via Modal.

Setup (one-time):
    modal setup
    modal volume create flashinfer-trace
    modal volume put flashinfer-trace /path/to/flashinfer-trace/
"""

import sys
from pathlib import Path

# Add project root to path for imports
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import modal
from flashinfer_bench import Benchmark, BenchmarkConfig, Solution, TraceSet

app = modal.App("flashinfer-bench")

trace_volume = modal.Volume.from_name("flashinfer-trace", create_if_missing=True)
TRACE_SET_PATH = "/data/flashinfer-trace"

image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.8.0-devel-ubuntu22.04",
        add_python="3.12"
    )
    .pip_install("flashinfer-bench", "torch", "triton", "numpy")
)


@app.function(image=image, gpu="B200:1", timeout=3600, volumes={TRACE_SET_PATH: trace_volume})
def run_benchmark(solution_json: str, config: BenchmarkConfig = None) -> dict:
    """Run benchmark on Modal B200 and return results."""
    # Deserialize Solution on the remote side to avoid Pydantic private attr issues
    solution = Solution.model_validate_json(solution_json)

    if config is None:
        config = BenchmarkConfig(warmup_runs=3, iterations=100, num_trials=5)

    print(f"Loading trace set from: {TRACE_SET_PATH}")
    import os
    if os.path.exists(TRACE_SET_PATH):
        print(f"Directory contents: {os.listdir(TRACE_SET_PATH)}")
        for subdir in ['flashinfer-trace', 'mlsys26-contest']:
            full_path = os.path.join(TRACE_SET_PATH, subdir)
            if os.path.exists(full_path):
                print(f"\nContents of {full_path}: {os.listdir(full_path)[:5]}")
                defs_path = os.path.join(full_path, "definitions")
                if os.path.exists(defs_path):
                    print(f"  -> Has definitions/: {os.listdir(defs_path)}")
    else:
        print(f"PATH DOES NOT EXIST: {TRACE_SET_PATH}")

    # Try the nested flashinfer-trace path
    actual_path = os.path.join(TRACE_SET_PATH, "flashinfer-trace") if os.path.exists(os.path.join(TRACE_SET_PATH, "flashinfer-trace", "definitions")) else TRACE_SET_PATH
    print(f"\nUsing path: {actual_path}")
    trace_set = TraceSet.from_path(actual_path)

    print(f"Available definitions: {list(trace_set.definitions.keys())}")

    if solution.definition not in trace_set.definitions:
        raise ValueError(f"Definition '{solution.definition}' not found. Available: {list(trace_set.definitions.keys())}")

    definition = trace_set.definitions[solution.definition]
    workloads = trace_set.workloads.get(solution.definition, [])

    if not workloads:
        raise ValueError(f"No workloads found for definition '{solution.definition}'")

    bench_trace_set = TraceSet(
        root=trace_set.root,
        definitions={definition.name: definition},
        solutions={definition.name: [solution]},
        workloads={definition.name: workloads},
        traces={definition.name: []},
    )

    benchmark = Benchmark(bench_trace_set, config)
    result_trace_set = benchmark.run_all(dump_traces=True)

    traces = result_trace_set.traces.get(definition.name, [])

    # Dump first error trace fully for debugging
    for trace in traces:
        if trace.evaluation and trace.evaluation.status.value != "success":
            print(f"\n=== FIRST ERROR TRACE DUMP ===")
            print(trace.evaluation.model_dump_json(indent=2)[:2000])
            print(f"=== END DUMP ===\n")
            break
    results = {definition.name: {}}

    for trace in traces:
        if trace.evaluation:
            entry = {
                "status": trace.evaluation.status.value,
                "solution": trace.solution,
            }
            for err_field in ['error', 'error_message', 'message', 'stderr']:
                if hasattr(trace.evaluation, err_field):
                    val = getattr(trace.evaluation, err_field)
                    if val:
                        entry["error"] = str(val)
                        break
            if trace.evaluation.status.value != "success" and "error" not in entry:
                entry["error"] = str(trace.evaluation.model_dump())
            if trace.evaluation.performance:
                entry["latency_ms"] = trace.evaluation.performance.latency_ms
                entry["reference_latency_ms"] = trace.evaluation.performance.reference_latency_ms
                entry["speedup_factor"] = trace.evaluation.performance.speedup_factor
            if trace.evaluation.correctness:
                entry["max_abs_error"] = trace.evaluation.correctness.max_absolute_error
                entry["max_rel_error"] = trace.evaluation.correctness.max_relative_error
            results[definition.name][trace.workload.uuid] = entry

    return results


def print_results(results: dict):
    """Print benchmark results in a formatted way."""
    for def_name, traces in results.items():
        print(f"\n{def_name}:")
        for workload_uuid, result in traces.items():
            status = result.get("status")
            print(f"  Workload {workload_uuid[:8]}...: {status}", end="")

            if result.get("error"):
                print(f"\n    Error: {result['error'][:500]}", end="")

            if result.get("latency_ms") is not None:
                print(f" | {result['latency_ms']:.3f} ms", end="")

            if result.get("speedup_factor") is not None:
                print(f" | {result['speedup_factor']:.2f}x speedup", end="")

            if result.get("max_abs_error") is not None:
                abs_err = result["max_abs_error"]
                rel_err = result.get("max_rel_error", 0)
                print(f" | abs_err={abs_err:.2e}, rel_err={rel_err:.2e}", end="")

            print()


@app.local_entrypoint()
def main():
    """Load pre-packed solution and run benchmark on Modal."""
    solution_path = PROJECT_ROOT / "solution.json"

    if not solution_path.exists():
        print("Error: solution.json not found!")
        print("Run 'python pack_solution_custom.py' first to pack your solution.")
        return

    print("Loading solution from solution.json...")
    solution_json = solution_path.read_text()
    solution = Solution.model_validate_json(solution_json)
    print(f"Loaded: {solution.name} ({solution.definition})")

    print("\nRunning benchmark on Modal B200...")
    # Pass raw JSON string instead of Solution object to avoid
    # Pydantic private attribute serialization issues with Modal
    results = run_benchmark.remote(solution_json)

    if not results:
        print("No results returned!")
        return

    print_results(results)
