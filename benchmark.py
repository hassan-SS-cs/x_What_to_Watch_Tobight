# Measures the 3 methods for the report (5 runs each, we take the median)
# Run:  python benchmark.py          -> results/results.json and results/times.png
#       python benchmark.py Colab    -> results/results_Colab.json and results/times_Colab.png

import os
import sys
import json
import platform
import statistics

import recommender as rec

RUNS = 5

if __name__ == "__main__":
    name = "_" + sys.argv[1] if len(sys.argv) > 1 else ""
    data = rec.load_data()
    my = rec.demo_profile(data)
    engine = rec.Recommender(data)
    engine.start_pool()
    print(f"{data.n_users:,} users, {data.n_ratings:,} ratings, {engine.workers} workers")
    print(f"process pool started in {engine.pool_time:.2f} s")

    engine.run("Serial", my)   # warm up (first read of the files)

    results = {}
    serial_answer = None
    for m in rec.METHODS:
        answers = [engine.run(m, my) for _ in range(RUNS)]
        times = [a["time"] for a in answers]
        if serial_answer is None:
            serial_answer = answers[0]
        results[m] = {"time_s": statistics.median(times), "all_times_s": times,
                      "workers": answers[0]["workers"],
                      "same_as_serial": rec.same_answer(serial_answer, answers[0])}
        print(f"{m:9} {results[m]['time_s']:.3f} s   same answer: {results[m]['same_as_serial']}")
    engine.close()

    for m in rec.METHODS:
        results[m]["speedup"] = results["Serial"]["time_s"] / results[m]["time_s"]

    out = {
        "machine": {"python": platform.python_version(), "os": platform.platform(terse=True),
                    "processor": platform.processor(), "logical_cpus": os.cpu_count()},
        "dataset": {"users": data.n_users, "ratings": data.n_ratings, "movies": len(data.movies)},
        "pool_start_s": engine.pool_time,
        "repeats": RUNS,
        "results": results,
    }
    os.makedirs("results", exist_ok=True)
    with open(f"results/results{name}.json", "w") as f:
        json.dump(out, f, indent=2)

    # bar chart for the report
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 12})
    fig, ax = plt.subplots(figsize=(5.2, 3), dpi=200)
    bars = ax.bar(rec.METHODS, [results[m]["time_s"] for m in rec.METHODS],
                  color=["#8c8c8c", "#e8a33d", "#2e74b5"], width=0.55)
    for bar, m in zip(bars, rec.METHODS):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                f"{results[m]['time_s']:.2f} s\n({results[m]['speedup']:.1f}x)", ha="center", va="bottom")
    ax.set_ylabel("Seconds (less is better)")
    ax.set_ylim(0, max(r["time_s"] for r in results.values()) * 1.3)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(f"results/times{name}.png")
    print(f"saved results/results{name}.json and results/times{name}.png")
