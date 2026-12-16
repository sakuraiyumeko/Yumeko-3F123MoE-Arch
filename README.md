# Taylor-JEPA

**English** · [中文](README.zh-CN.md)

> A zero-dependency C++17 cognitive playground: a Taylor-ordered world model (`f0`–`f3`),
> online LoRA, and an f1–f3 policy actor trained by gradients through dreams — rendered live in a Braille sub-pixel terminal.

## The idea

Two separations hold the whole thing together:

- **remember vs compute** — `f0` is non-parametric static memory (an external grid / DB, zero weights).
  `f1`–`f3` are parametric experts ordered by Taylor order: `f1` linear inertia · `f2` bounded forces
  (`tanh`) · `f3` jerk / singularity (`relu`, gate-taxed).
- **objective vs subjective** — the *world model* (f1~f3 + online LoRA) learns how the world moves;
  the *policy actor* (its own f1–f3 stack) learns what to do about it by backpropagating a goal loss
  through the learned dream. The two parameter sets never overlap.

## Architecture matrix

| Domain \ Order | f0 · static memory | f1 · 1st-order inertia | f2 · 2nd-order forces | f3 · 3rd-order jerk |
|---|---|---|---|---|
| **C · Pure predict** | ⬜ external spatial DB | ✅ | ✅ | ✅ |
| **A · Action** | ⬜ affordance table | ✅ prototype | ⬜ | ✅ prototype |
| **B · Language** | ⬜ knowledge base | ⬜ | ⬜ | ⬜ |

✅ shipped · ⬜ roadmap

## What is in the box

| file | role |
|---|---|
| `micro_autograd.hpp` | tiny dynamic-DAG autograd: `grad_enabled` inference switch, Adam, built-in TOML |
| `sandbox_env.hpp` | **the contract** — 7 virtuals + call sequence (+ legacy gene layout) |
| `taylor_agent.hpp` | the dual brain: f1~f3 world model + online LoRA + f1~f3 policy actor (gradient through dream) |
| `ga_rl.hpp` | retired GA/RL module (kept for reference, not called) |
| `flappy_sandbox.hpp` | sandbox 1 — Flappy Bird |
| `grid_sandbox.hpp` | sandbox 2 — f0 grid maze (context slicing, write-back, ray vision) |
| `plane_sandbox.hpp` | sandbox 3 — continuous 2D plane (sub-stepped physics, potential-difference reward) |
| `dummy_sandbox.hpp` | 57-line reference sandbox |
| `braille_canvas.hpp` | 2×4 sub-pixel Braille canvas + ANSI frame encoder |
| `flappy_ui.hpp` · `run_flappy.hpp` · `run_maze.hpp` · `run_plane.hpp` | sandbox loops and drawing |
| `main.cpp` | console init, sandbox menu, Windows Terminal relaunch |
| `i18n.hpp` | zh / en switch following the Windows display language |
| `config.toml` | hyper-parameters (code defaults exist) |

## Sandboxes

| | state | action | exercises |
|---|---|---|---|
| **Flappy Bird** | `[y, vy]` | 1 (flap) | f1/f2/f3 split + online LoRA under gravity change |
| **Grid Maze** | `[x, y, ray↑ → ↓ ←]` | 4 (one-hot) | f0 map DB · context slicing · write-back · ray vision (`V`) |
| **Plane** | `[x, y, vx, vy]` | 2 (`ax, ay` ∈ [−1,1]) | continuous control · potential-difference reward · goal respawn |

## Quick start

```bash
g++ -O2 -std=c++17 main.cpp -o main.exe   # or just run build.bat
./main.exe
```

- Windows only (Win32 console APIs).
- Double-clicking `main.exe` relaunches itself inside **Windows Terminal** when installed.
- UI language follows the Windows display language (zh / en).

Menu: `1` Flappy · `2` Grid Maze · `3` Plane · `Q` quit. `Q` inside a sandbox returns to the menu.
Flappy: `M` AI/manual · `SPACE` flap · `G` gravity · `L` LoRA · `R` reset.
Maze: `V` ray vision · `L` LoRA · `R` reset.
Plane: `L` LoRA · `R` reset.
(in every sandbox `L` toggles online LoRA)

## Write your own sandbox

Subclass `sandbox_env` — see `sandbox_env.hpp` for the contract and `dummy_sandbox.hpp` for a
57-line reference — then add a `run_<yours>.hpp` and a menu entry in `main.cpp`.

## Roadmap

1. **f0** — external static world database (context slicing + write-back) ← *the maze sandbox*
2. **Latent JEPA** — EMA target encoder + VICReg
3. **Language** — concept-trajectory domain on the same f1–f3 trick
4. **Top-level MoE router** + counterfactual rollouts + C-ABI plugin

## License

GPL-3.0 — see [LICENSE](LICENSE)
