"""
Parallel execution and reproducibility
======================================

Compare sequential and parallel training for the Weka-inspired RandomForest
and the default RFMSU implementation. Both use the same fixed train/test split,
100 trees and random seed. RFMSU uses weighted bootstrap and node-level
rediscretization, following the Weka-inspired experimental configuration.

Joblib's process-based (loky) and thread-based (threading) backends are tested
with up to four workers, subject to the available CPUs. Discretization-level
parallelism is disabled to isolate forest-level parallelism.

Wall-clock times include fit overhead; the first fit may start worker processes
and subsequent fits may reuse them. Report the median and range of three fits.
Timings are illustrative and depend on the machine, workload and software.
No speedup is required for a successful run. Predictions, probabilities and
bootstrap samples are checked against the corresponding sequential forest.
"""

from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
from joblib import cpu_count
from sklearn.datasets import load_wine
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from rfmsu import RFMSUClassifier, CYTHON_AVAILABLE
from rfmsu.sklearn import RandomForest


N_TREES = 100
N_REPEATS = 3
SEED = 1
SPLIT_SEED = 42
RTOL = 1e-10
ATOL = 1e-12


MODEL_NAMES = ("RF (Weka-inspired)", "RFMSU")
BACKENDS = ("loky", "threading")
COLORS = {"loky": "#356b9a", "threading": "#ce792a"}


def make_model(name, n_jobs, backend):
    params = dict(
        numIterations=N_TREES,
        kValue=0,
        minNum=1.0,
        maxDepth=0,
        bagSizePercent=100,
        breakTiesRandomly=False,
        seed=SEED,
        random_state=None,
        n_jobs=n_jobs,
        parallel_backend=backend,
        debug=False,
        majority_vote=False,
        calcOutOfBag=False,
        computeAttributeImportance=False,
    )
    if name == "RFMSU":
        return RFMSUClassifier(
            **params,
            bootstrap_mode="weighted",
            rediscretize_msu_per_node=True,
            use_joblib_discretization=False,
            discretization_n_jobs=1,
        )
    return RandomForest(**params)


def fitted_state(model, X_test):
    return {
        "classes": model.classes_.copy(),
        "predictions": model.predict(X_test),
        "probabilities": model.predict_proba(X_test),
        "indices": [x.copy() for x in model.bootstrap_indices_],
        "counts": [x.copy() for x in model.bootstrap_counts_],
    }


def same_arrays(left, right):
    return len(left) == len(right) and all(
        np.array_equal(a, b) for a, b in zip(left, right)
    )


def compare_states(reference, current):
    classes_equal = np.array_equal(reference["classes"], current["classes"])
    predictions_equal = np.array_equal(
        reference["predictions"], current["predictions"],
    )
    p_ref = reference["probabilities"]
    p = current["probabilities"]
    probabilities_equal = classes_equal and np.allclose(
        p_ref, p, rtol=RTOL, atol=ATOL,
    )
    max_difference = float(np.max(np.abs(p_ref - p)))
    bootstrap_equal = (
        same_arrays(reference["indices"], current["indices"])
        and same_arrays(reference["counts"], current["counts"])
    )
    return predictions_equal, probabilities_equal, bootstrap_equal, max_difference


def benchmark(name, configurations, X_train, X_test, y_train, y_test):
    results = {}
    reference = None
    for n_jobs, backend in configurations:
        times = []
        predictions_equal = True
        probabilities_equal = True
        bootstrap_equal = True
        max_difference = 0.0

        for _ in range(N_REPEATS):
            model = make_model(name, n_jobs, backend)
            start = perf_counter()
            model.fit(X_train, y_train)
            times.append(perf_counter() - start)

            state = fitted_state(model, X_test)
            if reference is None:
                reference = state
            equal = compare_states(reference, state)
            predictions_equal &= equal[0]
            probabilities_equal &= equal[1]
            bootstrap_equal &= equal[2]
            max_difference = max(max_difference, equal[3])

        median = float(np.median(times))
        if n_jobs == 1:
            serial_median = median
        speedup = serial_median / median
        efficiency = speedup / n_jobs
        label = "sequential" if n_jobs == 1 else backend

        results[(n_jobs, backend)] = {
            "median": median,
            "min": min(times),
            "max": max(times),
            "speedup": speedup,
            "efficiency": efficiency,
            "predictions_equal": predictions_equal,
            "probabilities_equal": probabilities_equal,
            "bootstrap_equal": bootstrap_equal,
            "max_difference": max_difference,
        }

        print(f"\n  n_jobs={n_jobs}, backend={label}")
        print(f"    Fit times (s): {np.round(times, 3)}")
        print(f"    Median fit time (s): {median:.3f}")
        print(f"    Speedup: {speedup:.3f}x")
        print(f"    Efficiency: {100 * efficiency:.1f}%")
        print(f"    Accuracy: {accuracy_score(y_test, state['predictions']):.3f}")
        bacc = balanced_accuracy_score(y_test, state["predictions"])
        print(f"    Balanced accuracy: {bacc:.3f}")
        print(f"    Identical predictions: {predictions_equal}")
        print(f"    Equivalent probabilities: {probabilities_equal}")
        print(f"    Identical bootstrap samples: {bootstrap_equal}")
        print(f"    Maximum probability difference: {max_difference:.3e}")

    return results


def plot_results(results, workers):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    for row, (name, records) in enumerate(results.items()):
        backends = BACKENDS if len(workers) > 1 else ("loky",)
        for backend in backends:
            label = backend if len(workers) > 1 else "Sequential"
            # Both curves share the same sequential reference.
            entries = [
                records[(n, "loky" if n == 1 else backend)] for n in workers
            ]
            medians = np.array([entry["median"] for entry in entries])
            lower = medians - np.array([entry["min"] for entry in entries])
            upper = np.array([entry["max"] for entry in entries]) - medians
            axes[row, 0].errorbar(
                workers, medians, yerr=[lower, upper],
                color=COLORS[backend], marker="o", capsize=3, label=label,
            )
            axes[row, 1].plot(
                workers, [entry["speedup"] for entry in entries],
                color=COLORS[backend], marker="o", label=label,
            )

        if len(workers) > 1:
            axes[row, 1].plot(
                workers, workers, "--", color="gray", label="Ideal speedup",
            )
        axes[row, 0].set_ylabel(f"{name}\nFit time (s)")
        axes[row, 1].set_ylabel("Speedup (x)")
        for ax in axes[row]:
            ax.set_xlabel("Number of workers")
            ax.set_xticks(workers)
            ax.set_ylim(bottom=0)
            ax.grid(axis="y", alpha=0.25)
            ax.legend(loc="best")

    axes[0, 0].set_title("Median fit time (min-max range)")
    axes[0, 1].set_title("Speedup relative to sequential training")
    fig.suptitle("Forest-level parallel execution on Wine")
    if plt.get_backend().lower() != "agg":
        plt.show()


def main():
    X, y = load_wine(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=SPLIT_SEED,
    )
    available = cpu_count()
    workers = [n for n in (1, 2, 4) if n <= available]
    configurations = [(1, "loky")]
    configurations.extend(
        (n, backend) for backend in BACKENDS for n in workers if n > 1
    )
    print("Dataset: Wine")
    print("RFMSU implementation:", RFMSUClassifier.__name__)
    print("Cython available:", CYTHON_AVAILABLE)
    print(f"Training samples: {len(y_train)}")
    print(f"Test samples: {len(y_test)}")
    print(f"Features: {X.shape[1]}")
    print(f"Candidate features: {int(np.log2(X.shape[1])) + 1}")
    print(f"Trees per forest: {N_TREES}")
    print(f"Repeated fits per configuration: {N_REPEATS}")
    print(f"Available CPUs (joblib): {available}")
    print(f"Worker counts: {workers}")
    if len(workers) < 3:
        print("Some worker counts were skipped due to CPU availability.")

    results = {}
    # Limit native thread pools in the parent and threaded fits. The shell
    # environment can also limit OpenMP and BLAS threads in loky workers.
    with threadpool_limits(limits=1):
        for name in MODEL_NAMES:
            print("\n" + "=" * 65)
            print(name)
            results[name] = benchmark(
                name, configurations, X_train, X_test, y_train, y_test,
            )

    reproducible = all(
        entry["predictions_equal"]
        and entry["probabilities_equal"]
        and entry["bootstrap_equal"]
        for records in results.values()
        for entry in records.values()
    )
    print("\n" + "=" * 65)
    print(f"All tested configurations reproducible: {reproducible}")
    if not reproducible:
        raise RuntimeError(
            "Inspect the configurations that differ from sequential training."
        )
    plot_results(results, workers)


if __name__ == "__main__":
    main()
