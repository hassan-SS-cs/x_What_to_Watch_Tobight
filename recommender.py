# What to Watch Tonight - movie recommender
# Finds the users with the most similar taste to you ("taste twins") in MovieLens 32M
# and recommends the movies they liked.
# The search is done in 3 ways: Serial, Threads and Parallel (processes).

import os
import math
import heapq
import time
import zipfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor

import numpy as np

URL = "https://files.grouplens.org/datasets/movielens/ml-32m.zip"
FOLDER = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(FOLDER, "data")
CSV_DIR = os.path.join(DATA_DIR, "ml-32m")
CACHE_DIR = os.path.join(DATA_DIR, "cache")

N_TWINS = 50      # how many similar users we keep
N_RECS = 15       # how many movies we show
BLOCK = 4096      # users read from the files at a time (keeps memory use small)
METHODS = ["Serial", "Threads", "Parallel"]


# ---------------- loading the data ----------------

def download_data(status=print):
    if os.path.exists(os.path.join(CSV_DIR, "ratings.csv")):
        return
    os.makedirs(DATA_DIR, exist_ok=True)
    zip_path = os.path.join(DATA_DIR, "ml-32m.zip")
    if not os.path.exists(zip_path):
        status("Downloading MovieLens 32M (239 MB) ...")
        urllib.request.urlretrieve(URL, zip_path)
    status("Unzipping ...")
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(DATA_DIR)


def build_cache(status=print):
    # Reading 32M rows from csv is slow, so we do it once and save numpy files.
    # Ratings are sorted by user, so user u's ratings are at user_ptr[u] .. user_ptr[u+1]
    import pandas as pd
    download_data(status)
    status("Reading ratings.csv (first time only, takes a while) ...")
    df = pd.read_csv(os.path.join(CSV_DIR, "ratings.csv"), usecols=["userId", "movieId", "rating"],
                     dtype={"userId": np.int32, "movieId": np.int32, "rating": np.float32})
    movies = pd.read_csv(os.path.join(CSV_DIR, "movies.csv"))

    # movie ids have gaps, so give every movie an index 0..n-1
    movie_ids = np.sort(movies["movieId"].unique())
    df["midx"] = np.searchsorted(movie_ids, df["movieId"].to_numpy()).astype(np.int32)
    df = df.sort_values(["userId", "midx"], kind="stable")

    _, counts = np.unique(df["userId"].to_numpy(), return_counts=True)
    user_ptr = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    ratings = df["rating"].to_numpy(np.float32)

    # subtract each user's average rating (some users give 5 to everything)
    avg = np.add.reduceat(ratings, user_ptr[:-1]) / counts
    centered = ratings - np.repeat(avg, counts)
    norm = np.sqrt(np.add.reduceat(centered.astype(np.float64) ** 2, user_ptr[:-1]))

    os.makedirs(CACHE_DIR, exist_ok=True)
    np.save(os.path.join(CACHE_DIR, "user_ptr.npy"), user_ptr)
    np.save(os.path.join(CACHE_DIR, "movie_idx.npy"), df["midx"].to_numpy(np.int32))
    np.save(os.path.join(CACHE_DIR, "centered.npy"), centered.astype(np.float32))
    np.save(os.path.join(CACHE_DIR, "user_norm.npy"), norm.astype(np.float32))

    movies = movies.set_index("movieId").reindex(movie_ids).reset_index()
    movies["n_ratings"] = np.bincount(df["midx"].to_numpy(), minlength=len(movie_ids))
    movies.to_csv(os.path.join(CACHE_DIR, "movies_meta.csv"), index=False)


class Data:
    def __init__(self):
        # mmap_mode="r": the file is not copied into memory, every process can read it
        def load(name):
            return np.load(os.path.join(CACHE_DIR, name), mmap_mode="r")
        self.user_ptr = load("user_ptr.npy")
        self.movie_idx = load("movie_idx.npy")
        self.centered = load("centered.npy")
        self.user_norm = load("user_norm.npy")
        self.n_users = len(self.user_ptr) - 1
        self.n_ratings = int(self.user_ptr[-1])
        self.movies = None

    def load_movies(self):
        import pandas as pd
        self.movies = pd.read_csv(os.path.join(CACHE_DIR, "movies_meta.csv"))


def load_data(status=print):
    if not os.path.exists(os.path.join(CACHE_DIR, "movies_meta.csv")):
        build_cache(status)
    data = Data()
    data.load_movies()
    return data


# ---------------- the search ----------------

def my_weights(my_ratings):
    # my_ratings = {movie index: stars}. 5 stars -> +2, 1 star -> -2
    w = {m: r - 3.0 for m, r in my_ratings.items()}
    if all(v == 0 for v in w.values()):
        w = {m: 1.0 for m in w}
    return w, math.sqrt(sum(v * v for v in w.values()))


def search_users(data, start, end, w, w_norm):
    # This is the slow part. It goes over every rating of users start..end-1
    # and computes how similar each user is to you (cosine similarity).
    # Returns the best 50 users of this range.
    best = []
    need = min(2, len(w))                   # must have rated at least 2 of your movies
    get = w.get                             # a bit faster than w.get inside the loop
    for s in range(start, end, BLOCK):
        e = min(s + BLOCK, end)
        ptr = data.user_ptr[s:e + 1].tolist()
        first = ptr[0]
        movies = data.movie_idx[first:ptr[-1]].tolist()
        values = data.centered[first:ptr[-1]].tolist()
        norms = data.user_norm[s:e].tolist()
        for j in range(e - s):
            dot = 0.0
            common = 0
            for i in range(ptr[j] - first, ptr[j + 1] - first):
                x = get(movies[i])
                if x is not None:
                    dot += x * values[i]
                    common += 1
            if common >= need and dot > 0 and norms[j] > 0:
                item = (dot / (w_norm * norms[j]), -(s + j))
                if len(best) < N_TWINS:
                    heapq.heappush(best, item)
                elif item > best[0]:
                    heapq.heapreplace(best, item)
    return best


def merge(parts):
    # every worker sends its own top 50, here we keep the top 50 of all of them
    all_items = [item for part in parts for item in part]
    return [(sim, -u) for sim, u in heapq.nlargest(N_TWINS, all_items)]


def recommend(data, twins, my_ratings):
    # movies the twins rated and you did not, weighted by how similar each twin is
    score, rated, liked = {}, {}, {}
    for sim, u in twins:
        a, b = int(data.user_ptr[u]), int(data.user_ptr[u + 1])
        for m, c in zip(data.movie_idx[a:b].tolist(), data.centered[a:b].tolist()):
            if m in my_ratings:
                continue
            score[m] = score.get(m, 0.0) + sim * c
            rated[m] = rated.get(m, 0) + 1
            if c > 0:                   # "liked" = rated it higher than their own average
                liked[m] = liked.get(m, 0) + 1
    # skip movies only 1 or 2 twins rated, one person's opinion is not enough
    good = [(s, m) for m, s in score.items() if rated[m] >= 3 and s > 0]
    good.sort(key=lambda x: (-x[0], x[1]))
    return [{"movie": m, "liked": liked.get(m, 0), "rated": rated[m]} for s, m in good[:N_RECS]]


def split(n, parts):
    edges = np.linspace(0, n, parts + 1).astype(int)
    return [(int(edges[i]), int(edges[i + 1])) for i in range(parts) if edges[i] < edges[i + 1]]


# each worker process opens the data once when it starts
worker_data = None


def start_worker():
    global worker_data
    worker_data = Data()


def worker_job(job):
    return search_users(worker_data, *job)


def ping(_):
    return os.getpid()


class Recommender:
    def __init__(self, data, workers=None):
        self.data = data
        self.workers = workers or os.cpu_count()
        self.pool = None
        self.pool_time = 0

    def start_pool(self):
        # start the processes once (when the app opens), not on every click
        if self.pool is None:
            t = time.perf_counter()
            self.pool = ProcessPoolExecutor(self.workers, initializer=start_worker)
            list(self.pool.map(ping, range(self.workers * 2)))
            self.pool_time = time.perf_counter() - t

    def close(self):
        if self.pool:
            self.pool.shutdown(cancel_futures=True)
            self.pool = None

    def run(self, method, my_ratings):
        w, w_norm = my_weights(my_ratings)
        n = self.data.n_users
        t = time.perf_counter()

        if method == "Serial":
            parts = [search_users(self.data, 0, n, w, w_norm)]

        elif method == "Threads":
            jobs = split(n, self.workers * 4)
            with ThreadPoolExecutor(self.workers) as ex:
                parts = list(ex.map(lambda job: search_users(self.data, job[0], job[1], w, w_norm), jobs))

        else:  # Parallel
            self.start_pool()
            jobs = [(s, e, w, w_norm) for s, e in split(n, self.workers * 4)]
            parts = list(self.pool.map(worker_job, jobs))

        twins = merge(parts)
        recs = recommend(self.data, twins, my_ratings)
        return {"method": method, "time": time.perf_counter() - t, "twins": twins, "recs": recs,
                "workers": 1 if method == "Serial" else self.workers}


def same_answer(a, b):
    return ([(u, round(s, 9)) for s, u in a["twins"]] == [(u, round(s, 9)) for s, u in b["twins"]]
            and [r["movie"] for r in a["recs"]] == [r["movie"] for r in b["recs"]])


DEMO = {"Toy Story (1995)": 5, "Shrek (2001)": 5, "Finding Nemo (2003)": 5,
        "Up (2009)": 4.5, "Lion King, The (1994)": 4.5, "Matrix, The (1999)": 4}


def demo_profile(data):
    titles = data.movies["title"]
    return {int(titles.index[titles == t][0]): r for t, r in DEMO.items() if (titles == t).any()}
