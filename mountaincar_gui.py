"""
mountaincar_gui.py
==================
A desktop GUI for the MountainCar Reinforcement Learning lab.

It puts a graphical front-end on the three algorithms from the notebooks
(Q-Learning, REINFORCE, A2C). With it you can:

    * pick an algorithm,
    * TRAIN it and watch the reward graph climb live,
    * WATCH the trained car drive up the hill (live animation),
    * SAVE / LOAD a trained model,
    * load the bundled "pretrained_q_learning.npy" for an instant demo.

Run it with:   python mountaincar_gui.py

Requires: gymnasium[classic-control], numpy, matplotlib  (and torch for the
neural-net algorithms REINFORCE / A2C). Tkinter ships with standard Python.
"""

from __future__ import annotations

import os
import queue
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
import gymnasium as gym

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

import rl_core as core


# Visual theme
BG = "#0f1320"
PANEL = "#171c2e"
ACCENT = "#5b8cff"
TEXT = "#e8ecf6"
MUTED = "#9aa3bd"
GOOD = "#37d391"
WARN = "#ffb454"

WATCH_FPS = 60          # animation speed for "Watch" mode
TRAIN_POLL_MS = 60      # how often the GUI drains training results


class MountainCarGUI:
    def __init__(self, root: tk.Tk):
        self.root = root
        root.title("MountainCar RL — Q-Learning / REINFORCE / A2C")
        root.configure(bg=BG)
        root.geometry("1180x720")
        root.minsize(980, 620)

        # ---- environment + agent state ----
        self.env = gym.make(core.ENV_ID)
        self.agent = None
        self.algo = tk.StringVar(value="Q-Learning")

        # ---- training state ----
        self.result_q: "queue.Queue" = queue.Queue()
        self.stop_event = threading.Event()
        self.train_thread: threading.Thread | None = None
        self.rewards_history: list[float] = []
        self.success_window: list[int] = []
        self.best_reward = -np.inf
        self.watching = False

        self._build_styles()
        self._build_layout()
        self._new_agent()           # create the starting agent
        self._draw_scene_static()   # draw hill + flag

    # ------------------------------------------------------------------ #
    #  UI construction
    # ------------------------------------------------------------------ #
    def _build_styles(self):
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("TFrame", background=PANEL)
        style.configure("TLabel", background=PANEL, foreground=TEXT, font=("Segoe UI", 10))
        style.configure("Hdr.TLabel", background=PANEL, foreground=ACCENT,
                        font=("Segoe UI Semibold", 13))
        style.configure("Stat.TLabel", background=PANEL, foreground=MUTED, font=("Consolas", 11))
        style.configure("TButton", font=("Segoe UI", 10), padding=6)
        style.configure("Accent.TButton", font=("Segoe UI Semibold", 10))
        style.configure("TMenubutton", font=("Segoe UI", 10), padding=4)
        style.configure("TSpinbox", padding=4)

    def _build_layout(self):
        # Left control panel
        left = ttk.Frame(self.root, padding=14)
        left.pack(side="left", fill="y")
        left.configure(width=300)

        ttk.Label(left, text="MountainCar RL", style="Hdr.TLabel").pack(anchor="w")
        ttk.Label(left, text="Teach a weak-engine car to reach the flag.",
                  foreground=MUTED).pack(anchor="w", pady=(0, 12))

        ttk.Label(left, text="Algorithm").pack(anchor="w")
        algos = list(core.ALGORITHMS)
        self.algo_menu = ttk.OptionMenu(left, self.algo, algos[0], *algos,
                                        command=lambda _=None: self._new_agent())
        self.algo_menu.pack(fill="x", pady=(2, 4))
        self.torch_note = ttk.Label(left, text="", foreground=WARN, wraplength=260,
                                    font=("Segoe UI", 9))
        self.torch_note.pack(anchor="w")
        if not core.TORCH_AVAILABLE:
            self.torch_note.config(
                text="PyTorch not found — only Q-Learning is available. "
                     "Install it with: pip install torch")

        ttk.Label(left, text="Training episodes").pack(anchor="w", pady=(10, 0))
        self.episodes_var = tk.IntVar(value=5000)
        ttk.Spinbox(left, from_=100, to=20000, increment=500,
                    textvariable=self.episodes_var, width=10).pack(fill="x", pady=(2, 2))
        ttk.Label(left, text="Q-Learning solves around 5000–7000.\n"
                             "REINFORCE / A2C need a few thousand more.",
                  foreground=MUTED, font=("Segoe UI", 9)).pack(anchor="w")

        # Action buttons
        btns = ttk.Frame(left)
        btns.pack(fill="x", pady=(14, 6))
        self.train_btn = ttk.Button(btns, text="▶  Train", style="Accent.TButton",
                                    command=self.start_training)
        self.train_btn.pack(fill="x", pady=3)
        self.stop_btn = ttk.Button(btns, text="■  Stop", command=self.stop_training,
                                   state="disabled")
        self.stop_btn.pack(fill="x", pady=3)
        self.watch_btn = ttk.Button(btns, text="🚗  Watch trained car",
                                    command=self.watch_episode)
        self.watch_btn.pack(fill="x", pady=3)

        sep = ttk.Frame(left, height=1)
        sep.pack(fill="x", pady=10)

        modelbtns = ttk.Frame(left)
        modelbtns.pack(fill="x")
        ttk.Button(modelbtns, text="Save model", command=self.save_model).pack(
            side="left", expand=True, fill="x", padx=(0, 3))
        ttk.Button(modelbtns, text="Load model", command=self.load_model).pack(
            side="left", expand=True, fill="x", padx=(3, 0))
        ttk.Button(left, text="Reset agent", command=self._new_agent).pack(
            fill="x", pady=(6, 0))

        # Stats panel
        statbox = ttk.Frame(left, padding=10)
        statbox.pack(fill="x", pady=(16, 0))
        ttk.Label(statbox, text="Status", style="Hdr.TLabel").pack(anchor="w")
        self.stat_vars = {k: tk.StringVar(value="—") for k in
                          ["Episode", "Last reward", "Best reward",
                           "Success (last 100)", "Info"]}
        for k, v in self.stat_vars.items():
            row = ttk.Frame(statbox)
            row.pack(fill="x", pady=1)
            ttk.Label(row, text=k, width=18, style="Stat.TLabel").pack(side="left")
            ttk.Label(row, textvariable=v, style="Stat.TLabel",
                      foreground=TEXT).pack(side="left")

        # Right: two stacked plots
        right = ttk.Frame(self.root, padding=8)
        right.pack(side="right", fill="both", expand=True)

        self.fig = Figure(figsize=(7.5, 6.8), facecolor=BG)
        self.ax_scene = self.fig.add_axes([0.08, 0.56, 0.88, 0.40])
        self.ax_reward = self.fig.add_axes([0.08, 0.08, 0.88, 0.36])
        for ax in (self.ax_scene, self.ax_reward):
            ax.set_facecolor(PANEL)
            for spine in ax.spines.values():
                spine.set_color(MUTED)
            ax.tick_params(colors=MUTED, labelsize=8)

        self.canvas = FigureCanvasTkAgg(self.fig, master=right)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

        self.banner = ttk.Label(right, text="Ready. Pick an algorithm and press Train, "
                                            "or Load the bundled Q-Learning model and Watch.",
                                foreground=MUTED, background=BG)
        self.banner.pack(fill="x", pady=(6, 0))

    # ------------------------------------------------------------------ #
    #  Scene drawing (the hill + the car)
    # ------------------------------------------------------------------ #
    def _draw_scene_static(self):
        ax = self.ax_scene
        ax.clear()
        ax.set_facecolor(PANEL)
        xs = np.linspace(-1.2, 0.6, 200)
        ax.plot(xs, core.hill_height(xs), color=MUTED, lw=2)
        # flag at the goal
        gx = core.GOAL_POSITION
        gy = core.hill_height(gx)
        ax.plot([gx, gx], [gy, gy + 0.18], color=GOOD, lw=2)
        ax.plot([gx, gx + 0.07], [gy + 0.18, gy + 0.14], color=GOOD, lw=2)
        ax.fill_between([gx, gx + 0.07], [gy + 0.18, gy + 0.14],
                        [gy + 0.14, gy + 0.10], color=GOOD, alpha=0.8)
        (self.car_dot,) = ax.plot([], [], "o", color=ACCENT, markersize=16)
        (self.car_trace,) = ax.plot([], [], color=ACCENT, lw=1, alpha=0.35)
        ax.set_xlim(-1.25, 0.65)
        ax.set_ylim(0, 1.1)
        ax.set_yticks([])
        ax.set_title("MountainCar", color=TEXT, fontsize=11)
        ax.set_xlabel("position", color=MUTED, fontsize=9)
        # start the car at the bottom
        self._place_car(-0.5)
        self._draw_reward_static()
        self.canvas.draw_idle()

    def _place_car(self, x, trace_xs=None):
        self.car_dot.set_data([x], [core.hill_height(x) + 0.04])
        if trace_xs is not None and len(trace_xs) > 1:
            tx = np.asarray(trace_xs)
            self.car_trace.set_data(tx, core.hill_height(tx) + 0.04)

    def _draw_reward_static(self):
        ax = self.ax_reward
        ax.clear()
        ax.set_facecolor(PANEL)
        for spine in ax.spines.values():
            spine.set_color(MUTED)
        ax.tick_params(colors=MUTED, labelsize=8)
        (self.reward_line,) = ax.plot([], [], color=ACCENT, lw=1, alpha=0.5,
                                      label="reward / episode")
        (self.reward_avg_line,) = ax.plot([], [], color=GOOD, lw=2,
                                          label="100-episode average")
        ax.set_xlabel("episode", color=MUTED, fontsize=9)
        ax.set_ylabel("original reward", color=MUTED, fontsize=9)
        ax.set_title("Training progress", color=TEXT, fontsize=11)
        ax.legend(loc="lower right", fontsize=8, facecolor=PANEL,
                  edgecolor=MUTED, labelcolor=TEXT)

    def _refresh_reward_plot(self):
        r = self.rewards_history
        if not r:
            return
        xs = np.arange(1, len(r) + 1)
        self.reward_line.set_data(xs, r)
        if len(r) >= 100:
            avg = np.convolve(r, np.ones(100) / 100, mode="valid")
            self.reward_avg_line.set_data(np.arange(100, len(r) + 1), avg)
        self.ax_reward.set_xlim(1, max(10, len(r)))
        lo, hi = min(r), max(r)
        pad = max(5.0, (hi - lo) * 0.1)
        self.ax_reward.set_ylim(lo - pad, hi + pad)

    # ------------------------------------------------------------------ #
    #  Agent lifecycle
    # ------------------------------------------------------------------ #
    def _new_agent(self):
        if self._is_busy():
            return
        name = self.algo.get()
        try:
            self.agent = core.make_agent(name, self.env.observation_space)
        except RuntimeError as e:
            messagebox.showerror("PyTorch required", str(e))
            self.algo.set("Q-Learning")
            self.agent = core.make_agent("Q-Learning", self.env.observation_space)
        self.rewards_history.clear()
        self.success_window.clear()
        self.best_reward = -np.inf
        for v in self.stat_vars.values():
            v.set("—")
        self._draw_scene_static()
        self._set_banner(f"{self.agent.name} agent ready (untrained).")

    # ------------------------------------------------------------------ #
    #  Training (background thread + polling)
    # ------------------------------------------------------------------ #
    def start_training(self):
        if self._is_busy():
            return
        episodes = int(self.episodes_var.get())
        self.stop_event.clear()
        self.train_btn.config(state="disabled")
        self.stop_btn.config(state="normal")
        self.watch_btn.config(state="disabled")
        self.algo_menu.config(state="disabled")
        self._set_banner(f"Training {self.agent.name} for up to {episodes} episodes…")

        def worker():
            for ep in range(episodes):
                if self.stop_event.is_set():
                    break
                res = self.agent.train_episode(self.env)
                self.result_q.put((ep + 1, res))
            self.result_q.put(("DONE", None))

        self.train_thread = threading.Thread(target=worker, daemon=True)
        self.train_thread.start()
        self.root.after(TRAIN_POLL_MS, self._poll_training)

    def _poll_training(self):
        latest = None
        drained = 0
        try:
            while True:
                ep, res = self.result_q.get_nowait()
                if ep == "DONE":
                    self._finish_training()
                    return
                self.rewards_history.append(res.reward)
                self.success_window.append(1 if res.success else 0)
                self.best_reward = max(self.best_reward, res.reward)
                latest = (ep, res)
                drained += 1
                if drained > 500:        # avoid starving the UI on fast agents
                    break
        except queue.Empty:
            pass

        if latest is not None:
            ep, res = latest
            self._refresh_reward_plot()
            self._place_car(res.positions[-1], trace_xs=res.positions)
            self.canvas.draw_idle()
            recent = self.success_window[-100:]
            self.stat_vars["Episode"].set(str(ep))
            self.stat_vars["Last reward"].set(f"{res.reward:.0f}")
            self.stat_vars["Best reward"].set(f"{self.best_reward:.0f}")
            self.stat_vars["Success (last 100)"].set(
                f"{100 * np.mean(recent):.0f}%" if recent else "—")
            self.stat_vars["Info"].set(res.info or ("flag!" if res.success else ""))

        self.root.after(TRAIN_POLL_MS, self._poll_training)

    def _finish_training(self):
        self.train_btn.config(state="normal")
        self.stop_btn.config(state="disabled")
        self.watch_btn.config(state="normal")
        self.algo_menu.config(state="normal")
        self._refresh_reward_plot()
        self.canvas.draw_idle()
        self._set_banner(f"Training finished. {self.agent.name} trained on "
                         f"{len(self.rewards_history)} episodes. Press Watch to see it drive.")

    def stop_training(self):
        self.stop_event.set()
        self._set_banner("Stopping after the current episode…")

    # ------------------------------------------------------------------ #
    #  Watch a greedy episode (live, frame by frame)
    # ------------------------------------------------------------------ #
    def watch_episode(self):
        if self._is_busy() or self.agent is None:
            return
        self.watching = True
        self.train_btn.config(state="disabled")
        self.watch_btn.config(state="disabled")
        self.algo_menu.config(state="disabled")

        self.watch_env = gym.make(core.ENV_ID)
        state, _ = self.watch_env.reset(seed=np.random.randint(0, 10000))
        self._watch_state = state
        self._watch_positions = [float(state[0])]
        self._watch_steps = 0
        self.car_trace.set_data([], [])
        self._set_banner("Watching the trained car… (greedy actions, no exploration)")
        self.root.after(int(1000 / WATCH_FPS), self._watch_step)

    def _watch_step(self):
        action = self.agent.act_greedy(self._watch_state)
        state, _, terminated, truncated, _ = self.watch_env.step(action)
        self._watch_state = state
        self._watch_steps += 1
        self._watch_positions.append(float(state[0]))
        self._place_car(float(state[0]), trace_xs=self._watch_positions)
        self.stat_vars["Episode"].set("watch")
        self.stat_vars["Info"].set(f"step {self._watch_steps} · {core.ACTION_NAMES[action]}")
        self.canvas.draw_idle()

        if terminated or truncated:
            self.watch_env.close()
            self.watching = False
            self.train_btn.config(state="normal")
            self.watch_btn.config(state="normal")
            self.algo_menu.config(state="normal")
            if terminated:
                self._set_banner(f"🏁 Reached the flag in {self._watch_steps} steps!")
            else:
                self._set_banner(f"Ran out of time at {self._watch_steps} steps "
                                 f"(needs more training).")
            return
        self.root.after(int(1000 / WATCH_FPS), self._watch_step)

    # ------------------------------------------------------------------ #
    #  Save / Load
    # ------------------------------------------------------------------ #
    def save_model(self):
        if self._is_busy() or self.agent is None:
            return
        ext = ".npy" if self.agent.name == "Q-Learning" else ".pth"
        path = filedialog.asksaveasfilename(
            defaultextension=ext,
            initialfile=f"{self.agent.name.lower().replace('-', '_')}_model{ext}",
            filetypes=[("Model files", f"*{ext}"), ("All files", "*.*")])
        if not path:
            return
        self.agent.save(path)
        self._set_banner(f"Saved {self.agent.name} model to {os.path.basename(path)}")

    def load_model(self):
        if self._is_busy() or self.agent is None:
            return
        ext = ".npy" if self.agent.name == "Q-Learning" else ".pth"
        path = filedialog.askopenfilename(
            filetypes=[("Model files", f"*{ext}"), ("All files", "*.*")])
        if not path:
            return
        try:
            self.agent.load(path)
        except Exception as e:
            messagebox.showerror("Could not load model",
                                 f"{e}\n\nMake sure the file matches the selected "
                                 f"algorithm ({self.agent.name}).")
            return
        self._set_banner(f"Loaded model into {self.agent.name}. Press Watch to see it.")

    # ------------------------------------------------------------------ #
    #  Helpers
    # ------------------------------------------------------------------ #
    def _is_busy(self):
        training = self.train_thread is not None and self.train_thread.is_alive()
        return training or self.watching

    def _set_banner(self, text):
        self.banner.config(text=text)

    def on_close(self):
        self.stop_event.set()
        try:
            self.env.close()
        except Exception:
            pass
        self.root.destroy()


def main():
    root = tk.Tk()
    app = MountainCarGUI(root)
    root.protocol("WM_DELETE_WINDOW", app.on_close)
    # Auto-load the bundled pretrained Q-table if present, for an instant demo.
    here = os.path.dirname(os.path.abspath(__file__))
    pre = os.path.join(here, "pretrained_q_learning.npy")
    if os.path.exists(pre):
        try:
            app.agent.load(pre)
            app._set_banner("Loaded bundled pretrained Q-Learning model — press "
                            "'Watch trained car' for an instant demo, or Train your own.")
        except Exception:
            pass
    root.mainloop()


if __name__ == "__main__":
    main()
