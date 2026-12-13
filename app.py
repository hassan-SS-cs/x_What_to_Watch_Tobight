# What to Watch Tonight - the window (tkinter)
# Run:  python app.py

import os
import queue
import threading
import tkinter as tk
from tkinter import ttk, messagebox

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

import recommender as rec

COLORS = {"Serial": "#8c8c8c", "Threads": "#e8a33d", "Parallel": "#2e74b5"}
PAGE = 100   # movies shown per page in the search list


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("What to Watch Tonight?")
        self.geometry("1150x720")
        self.data = None
        self.engine = None
        self.my = {}          # movie index -> stars
        self.found = []       # all movie indexes that match the search
        self.page = 0
        self.times = {}
        self.answers = {}
        self.msgs = queue.Queue()
        self.make_window()
        self.after(100, self.check_msgs)
        self.in_background(self.load)

    def make_window(self):
        tk.Label(self, text="What to Watch Tonight?", font=("Segoe UI", 18, "bold"),
                 bg="#1f3a5f", fg="white", pady=8).pack(fill="x")
        self.status = tk.Label(self, text="Loading ...", anchor="w", padx=8)
        self.status.pack(fill="x", side="bottom")

        left = ttk.Frame(self, padding=10)
        left.pack(side="left", fill="y")
        right = ttk.Frame(self, padding=10)
        right.pack(side="left", fill="both", expand=True)

        # left side: choose your movies
        ttk.Label(left, text="1. Search a movie you like", font=("Segoe UI", 11, "bold")).pack(anchor="w")
        self.search = tk.StringVar()
        box = ttk.Entry(left, textvariable=self.search, width=45)
        box.pack(fill="x", pady=4)
        box.bind("<KeyRelease>", lambda e: self.do_search())
        self.result_list = tk.Listbox(left, height=10, width=50)
        self.result_list.pack(fill="x")

        pages = ttk.Frame(left)
        pages.pack(fill="x", pady=(4, 0))
        self.prev_btn = ttk.Button(pages, text="< Prev", width=8, command=lambda: self.show_page(self.page - 1))
        self.prev_btn.pack(side="left")
        self.next_btn = ttk.Button(pages, text="Next >", width=8, command=lambda: self.show_page(self.page + 1))
        self.next_btn.pack(side="right")
        self.page_label = ttk.Label(pages, text="", anchor="center")
        self.page_label.pack(side="left", fill="x", expand=True)

        row = ttk.Frame(left)
        row.pack(fill="x", pady=6)
        ttk.Label(row, text="Stars:").pack(side="left")
        self.stars = ttk.Combobox(row, values=["5", "4", "3", "2", "1"], width=4, state="readonly")
        self.stars.set("5")
        self.stars.pack(side="left", padx=4)
        ttk.Button(row, text="Add", command=self.add).pack(side="left")
        ttk.Button(row, text="Demo", command=self.demo).pack(side="right")

        ttk.Label(left, text="Your movies", font=("Segoe UI", 11, "bold")).pack(anchor="w", pady=(10, 0))
        self.my_list = tk.Listbox(left, height=8, width=50)
        self.my_list.pack(fill="x", pady=4)
        row2 = ttk.Frame(left)
        row2.pack(fill="x")
        ttk.Button(row2, text="Remove selected", command=self.remove).pack(side="left")
        ttk.Button(row2, text="Clear all", command=self.clear_my).pack(side="left", padx=6)

        # right side: run the methods
        ttk.Label(right, text="2. Choose a method", font=("Segoe UI", 11, "bold")).pack(anchor="w")
        buttons = ttk.Frame(right)
        buttons.pack(fill="x", pady=4)
        self.btns = []
        for m in rec.METHODS:
            b = ttk.Button(buttons, text=m, command=lambda m=m: self.go([m]))
            b.pack(side="left", padx=(0, 6))
            self.btns.append(b)
        b = ttk.Button(buttons, text="Compare all 3", command=lambda: self.go(rec.METHODS))
        b.pack(side="left", padx=12)
        self.btns.append(b)
        b = ttk.Button(buttons, text="Clear", command=self.clear)
        b.pack(side="left")
        self.btns.append(b)
        ttk.Label(buttons, text="Workers:").pack(side="left", padx=(20, 4))
        self.workers = tk.IntVar(value=os.cpu_count())
        ttk.Spinbox(buttons, from_=1, to=os.cpu_count(), textvariable=self.workers, width=4).pack(side="left")

        ttk.Label(right, text="3. Recommended for you", font=("Segoe UI", 11, "bold")).pack(anchor="w", pady=(10, 0))
        self.rec_list = tk.Listbox(right, height=11)
        self.rec_list.pack(fill="x", pady=4)

        self.fig = Figure(figsize=(6, 2.1), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.fig, master=right)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.info = tk.Label(right, text="", font=("Segoe UI", 10, "bold"), fg="#2e7d32")
        self.info.pack(anchor="w")
        self.draw_chart()

    # long work runs in a thread so the window does not freeze
    def in_background(self, func, *args):
        for b in self.btns:
            b.config(state="disabled")

        def work():
            try:
                func(*args)
            except Exception as e:
                self.msgs.put(("error", str(e)))
            self.msgs.put(("done", None))
        threading.Thread(target=work, daemon=True).start()

    def check_msgs(self):
        while not self.msgs.empty():
            kind, value = self.msgs.get()
            if kind == "status":
                self.status.config(text=value)
            elif kind == "answer":
                self.show(value)
            elif kind == "error":
                messagebox.showerror("Error", value)
            elif kind == "loaded":
                self.do_search()
            elif kind == "done":
                for b in self.btns:
                    b.config(state="normal")
        self.after(100, self.check_msgs)

    def say(self, text):
        self.msgs.put(("status", text))

    def load(self):
        self.data = rec.load_data(self.say)
        # most rated movies first, so the famous ones are on page 1
        self.sorted_movies = self.data.movies.sort_values("n_ratings", ascending=False)
        self.msgs.put(("loaded", None))
        self.engine = rec.Recommender(self.data)
        self.say("Starting the worker processes ...")
        self.engine.start_pool()
        self.say(f"Ready: {self.data.n_users:,} users, {self.data.n_ratings:,} ratings, "
                 f"{self.engine.workers} processes (started in {self.engine.pool_time:.2f} s)")

    def do_search(self):
        if self.data is None:
            return
        movies = self.sorted_movies
        text = self.search.get().strip().lower()
        if text:
            movies = movies[movies["title"].str.lower().str.contains(text, regex=False)]
        self.found = list(movies.index)
        self.show_page(0)

    def show_page(self, page):
        last_page = max(0, (len(self.found) - 1) // PAGE)
        self.page = min(max(page, 0), last_page)
        start = self.page * PAGE
        shown = self.found[start:start + PAGE]
        self.result_list.delete(0, "end")
        for m in shown:
            self.result_list.insert("end", self.data.movies.title[m])
        if shown:
            self.page_label.config(text=f"Showing {start + 1}-{start + len(shown)} of {len(self.found):,} movies")
        else:
            self.page_label.config(text="No movies found")
        self.prev_btn.config(state="normal" if self.page > 0 else "disabled")
        self.next_btn.config(state="normal" if self.page < last_page else "disabled")

    def add(self):
        sel = self.result_list.curselection()
        if sel:
            self.my[self.found[self.page * PAGE + sel[0]]] = float(self.stars.get())
            self.update_my_list()

    def demo(self):
        if self.data is not None:
            self.my = rec.demo_profile(self.data)
            self.update_my_list()

    def remove(self):
        sel = self.my_list.curselection()
        if sel:
            del self.my[list(self.my)[sel[0]]]
            self.update_my_list()

    def clear_my(self):
        self.my = {}
        self.update_my_list()

    def update_my_list(self):
        self.my_list.delete(0, "end")
        for m, stars in self.my.items():
            self.my_list.insert("end", f"{self.data.movies.title[m]}   ({stars:g} stars)")
        self.clear()   # your movies changed, so the old results are not valid

    def go(self, methods):
        if self.data is None:
            return
        if not self.my:
            messagebox.showinfo("No movies", "Add some movies first, or press Demo.")
            return
        try:
            workers = min(max(int(self.workers.get()), 1), os.cpu_count())
        except (tk.TclError, ValueError):
            workers = os.cpu_count()
        self.workers.set(workers)
        if workers != self.engine.workers:
            self.clear()     # old times used a different number of workers
        self.in_background(self.run_methods, methods, dict(self.my), workers)

    def run_methods(self, methods, my, workers):
        if workers != self.engine.workers:
            self.say(f"Starting {workers} worker processes ...")
            self.engine.close()
            self.engine.workers = workers
            self.engine.start_pool()
        for m in methods:
            self.say(f"Running {m} ...")
            self.msgs.put(("answer", self.engine.run(m, my)))
        self.say("Done")

    def clear(self):
        self.times, self.answers = {}, {}
        self.rec_list.delete(0, "end")
        self.draw_chart()

    def show(self, answer):
        m = answer["method"]
        self.times[m] = answer["time"]
        self.answers[m] = answer
        self.rec_list.delete(0, "end")
        for i, r in enumerate(answer["recs"], 1):
            title = self.data.movies.title[r["movie"]]
            self.rec_list.insert("end", f"{i:2d}. {title}    ({r['rated']} of your {rec.N_TWINS} twins watched it, "
                                        f"{r['liked']} liked it)")
        self.draw_chart()

    def draw_chart(self):
        self.ax.clear()
        names = rec.METHODS
        values = [self.times.get(m, 0) for m in names]
        self.ax.barh(names, values, color=[COLORS[m] for m in names])
        self.ax.invert_yaxis()
        serial = self.times.get("Serial")
        for i, m in enumerate(names):
            if m in self.times:
                label = f" {self.times[m]:.2f} s"
                if serial and m != "Serial":
                    label += f"  ({serial / self.times[m]:.1f}x)"
                self.ax.text(self.times[m], i, label, va="center")
        self.ax.set_xlim(0, max(values + [0.1]) * 1.4)
        self.ax.set_xlabel("seconds")
        self.fig.tight_layout()
        self.canvas.draw_idle()

        text = ""
        if len(self.answers) == 3:
            same = all(rec.same_answer(self.answers["Serial"], self.answers[m]) for m in ["Threads", "Parallel"])
            text = "All 3 methods gave the same recommendations" if same else "Results are different!"
        self.info.config(text=text)

    def destroy(self):
        if self.engine:
            self.engine.close()
        super().destroy()


if __name__ == "__main__":   # needed on Windows for multiprocessing
    App().mainloop()
