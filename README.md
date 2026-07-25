# MountainCar Reinforcement Learning — GUI

A desktop GUI front-end for your four MountainCar lab notebooks. Instead of
running notebook cells, you pick an algorithm, press **Train**, watch the reward
graph climb, and then **Watch** the car drive up the hill to the flag.

![preview](gui_preview.png)

---

## 1. What your four notebooks actually are

All four teach the **same** problem — `MountainCar-v0`: a weak-engine car in a
valley that must rock back and forth to build momentum and reach the flag on the
right hill. Each notebook solves it with a different algorithm:

| Notebook | Algorithm | Idea |
|---|---|---|
| `Q_Learning_MountainCar_Gymnasium.ipynb` | **Q-Learning** | Splits position & velocity into a 20×20 grid and learns a value table. No neural net. |
| `Updated_REINFORCE_…ipynb` | **REINFORCE** | A neural network learns a *policy* (action probabilities) directly. |
| `Teacher_A2C_…ipynb` | **A2C / Actor-Critic** | An *actor* picks actions and a *critic* judges them every step. |
| `RL_…Student_Lab_UPDATED.ipynb` | **The master lab** | Ties all of the above together (plus imitation learning) for comparison. |

This GUI re-implements the first three with the **same network shapes,
hyperparameters, and reward shaping** as the notebooks, so it's the same
algorithms — just with buttons and live graphs instead of cells.

## 2. How to run the original notebooks (the "run" part)

Easiest is **Google Colab** (nothing to install):
1. Go to https://colab.research.google.com → **File ▸ Upload notebook** → pick a `.ipynb`.
2. Run the first cell (it does `pip install gymnasium torch …`).
3. Run cells top to bottom with **Runtime ▸ Run all**.

Locally with **Jupyter**:
```bash
pip install jupyter "gymnasium[classic-control]" torch numpy matplotlib
jupyter notebook        # then open the .ipynb and Run All
```
Note: the notebook cells that use `render_mode="human"` only open a window on a
local machine, not in Colab. The GUI below replaces that — it draws the car
itself, so it works anywhere.

## 3. How to run the GUI (the "make a GUI" part)

The GUI runs **on your own computer** (not Colab — Colab can't open desktop
windows). You need Python 3.9+.

```bash
# 1. install dependencies
pip install -r requirements.txt

# 2. run it
python mountaincar_gui.py
```

`tkinter` (the window toolkit) ships with standard Python on Windows and macOS.
On Linux, if you get `ModuleNotFoundError: No module named 'tkinter'`, install it:
`sudo apt install python3-tk`.

### Files in this folder
- **`mountaincar_gui.py`** — the GUI app. Run this.
- **`rl_core.py`** — the RL engine (the three algorithms). The GUI imports it. Keep it in the same folder.
- **`pretrained_q_learning.npy`** — a Q-Learning agent I already trained for you (solves the task ~140 steps). The GUI auto-loads it on startup so you can demo instantly.
- **`requirements.txt`**, **`README.md`**, **`gui_preview.png`**.

## 4. Using the app

- **Instant demo:** when it opens, just press **🚗 Watch trained car** — the
  bundled Q-Learning model drives straight to the flag.
- **Train your own:** pick an **Algorithm**, set **episodes**, press **▶ Train**.
  The bottom graph (reward per episode + 100-episode average) updates live; the
  top scene shows the latest attempt. Press **Watch** when done.
- **Save / Load model** to keep a trained agent. (Q-Learning saves as `.npy`,
  REINFORCE/A2C save as `.pth`.)

### How long does training take?
- **Q-Learning** is fast (pure NumPy): ~5000–7000 episodes solves it, about a minute.
- **REINFORCE / A2C** use neural nets and need a few thousand episodes; on a plain
  CPU this can take several minutes (same as the notebooks, which suggest 4000+).
  They need PyTorch installed; if it isn't, the app still runs with Q-Learning only.

## 5. Troubleshooting
- *Window doesn't appear / `tkinter` error* → install Tk (see §3) and run locally, not in Colab.
- *`REINFORCE`/`A2C` greyed out or error* → `pip install torch`.
- *Car never reaches the flag* → train for more episodes; neural-net methods are slower to converge than Q-Learning.


## notes 
It's built in two layers: a brain (rl_core.py, the algorithms) and a face (mountaincar_gui.py, the window). The face never does any learning itself — it just calls into the brain and draws whatever comes back. Here's how each part works and how they connect.

The one idea that makes it all click: a shared interface
All three algorithms are wrapped in classes that expose the same three methods:

train_episode(env) — run one full episode of learning, return a result (reward, steps, whether it reached the flag, and the list of car positions along the way)
act_greedy(state) — pick the best action with no random exploration (used when watching)
save() / load()
Because a QLearningAgent, a ReinforceAgent, and an A2CAgent all look identical from the outside, the GUI doesn't need to know or care which one is selected. When you change the dropdown, it just builds a different object and keeps calling agent.train_episode(env) in a loop. That's the whole trick behind the algorithm selector.

What "learning" actually means inside each agent
The environment (MountainCar-v0) hands the agent a state = (position, velocity), accepts an action (0 = push left, 1 = nothing, 2 = push right), and returns a reward of −1 every step until the car reaches the flag at position 0.5. The agent's job is to reach it in as few steps as possible.

Q-Learning chops the continuous position and velocity into a 20×20 grid of bins, then keeps a table that says "in this bin, how good is each action?" After every step it nudges that number toward reward + (discounted value of the best next action). Early on it acts randomly (exploration) and gradually shifts to trusting the table.
REINFORCE uses a small neural network that turns a state into probabilities for the three actions. It plays a whole episode, then increases the probability of actions that led to good outcomes and decreases the bad ones.
A2C uses one network with two heads: an actor that picks actions and a critic that estimates how good the current state is. Every step it asks "was that action better than the critic expected?" and adjusts both. The neural-net methods also get small bonus rewards during training (for speed and for moving right) because raw −1-per-step gives them almost nothing to learn from.
The GUI engineering: why training doesn't freeze the window
This is the least obvious part. If the GUI looped through 7,000 episodes directly, the window would lock up solid — Python would be busy training and couldn't redraw anything until it finished. So training runs on a separate background thread, and the results travel back to the screen through a queue:

Pressing Train kicks off a worker thread that does nothing but compute episodes and drop the results into a thread-safe queue. Meanwhile a repeating timer on the main thread wakes up ~16 times a second, empties whatever's in the queue, and redraws. The two never touch each other directly — that handoff is the whole reason the window stays smooth while thousands of episodes run:



The Stop button just sets a flag (a threading.Event); the worker checks it at the top of each loop and exits cleanly, so nothing is ever force-killed.

Watching is a different mechanism
Training and watching look similar on screen but work differently under the hood. Watching doesn't use a thread at all — it runs one episode greedily (best action, no exploration) and animates it frame by frame using a self-rescheduling timer: each tick does a single env.step, moves the car, and schedules the next tick about 1/60th of a second later. One step is so fast it can't freeze the window, so this happily lives on the main thread. That timer chain is why the car glides smoothly instead of teleporting.

One more detail worth knowing: I draw the scene myself rather than using gym's built-in renderer. The hill is literally the curve y = sin(3·x) — the same shape gym uses — and the car is a dot placed at the car's current position on that curve. Doing it this way means no pygame and no display-window dependency, so it renders identically on Windows, macOS, and Linux.

The whole thing end to end
You pick an algorithm → make_agent builds the matching object → pressing Train spawns the worker, which loops train_episode and feeds results through the queue to the timer, which redraws the climbing reward curve and updates the stats → when it finishes, Watch replays a greedy episode and you see the car drive to the flag. Load swaps a saved model into the agent without retraining, which is how the bundled pre-trained Q-table gives you an instant demo.

If you want, I can walk through any single piece in more depth — for instance the exact Q-learning update math, or why the neural-net methods need the bonus rewards to learn at all.

