# What to Watch Tonight?

A movie recommender built for the **Parallel & Distributed Computing** practical project at Umm Al-Qura University.

You rate a few movies you like. The program finds the 50 users in **MovieLens 32M** whose taste is closest to yours ("taste twins") and recommends the movies they liked. To do that, every request has to read all **32 million ratings**, so the search is solved in three ways and timed:

| Method | How it runs |
|---|---|
| Serial | one process, one thread |
| Threads | one thread per logical CPU (`ThreadPoolExecutor`), limited by the GIL |
| Parallel | one process per logical CPU (`ProcessPoolExecutor`) |

All three run the same function (`search_users`). The users are split into chunks, each worker keeps its own top 50, and the main program merges them. The data is only read, so no locks are needed.

## Results

Median of 5 runs, one recommendation request:

| Method | PC time | PC speedup | Colab time | Colab speedup |
|---|---|---|---|---|
| Serial | 2.371 s | 1.00x | 5.566 s | 1.00x |
| Threads | 2.489 s | 0.95x | 6.838 s | 0.81x |
| Parallel | 0.460 s | 5.16x | 5.428 s | 1.03x |

- **PC:** AMD Ryzen 5 7500F (6 cores, 12 logical CPUs), Windows 11, Python 3.13.
- **Google Colab:** 2 logical CPUs (one physical core), Python 3.13.
- All three methods gave the same recommendations on both machines.

![PC vs Colab](results/pc_vs_colab.png)

## Dataset

[MovieLens 32M](https://grouplens.org/datasets/movielens/32m/) by GroupLens Research: 32,000,204 ratings, 200,948 users, 87,585 movies. The program downloads it the first time it runs (239 MB) and saves a faster binary copy in `data/` (not in this repository).

## How to run

```
pip install -r requirements.txt
python app.py          # the window: search movies, press Demo, then "Compare all 3"
python benchmark.py    # times the 3 methods -> results/results.json and results/times.png
```

On Google Colab: upload `What_to_Watch_Tonight_Colab.ipynb` and choose Runtime > Run all.

## Files

| File | What it does |
|---|---|
| `recommender.py` | loads the data, the search and the 3 methods |
| `app.py` | the tkinter window |
| `benchmark.py` | measures the 3 methods |
| `What_to_Watch_Tonight_Colab.ipynb` | runs the benchmark on Google Colab |
| `results/` | our measured results and charts |

## Team

- Hassan Saleh Allhaibi
- Maher Al-Ghamdi

Supervised by Dr. Tarik K. Alafif.
