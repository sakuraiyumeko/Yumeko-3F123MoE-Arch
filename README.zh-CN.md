# Taylor-JEPA

[English](README.md) · **中文**

> 零依赖的 C++17 认知沙盒：一个按泰勒阶数分工的世界模型（`f0`–`f3`）、在线 LoRA、
> 梦境内用梯度训练出来的 f1–f3 策略 actor —— 全部实时渲染在 Braille 亚像素终端里。

## 核心思想

两条分工撑起整个架构：

- **记 vs 算** —— `f0` 是非参数的静态记忆（外部格子/数据库，零权重）；
  `f1`–`f3` 是按泰勒阶数分的参数专家：`f1` 线性惯性 · `f2` 有界受力（`tanh`）·
  `f3` 突变/奇点（`relu`，由门控收税）。
- **客观 vs 主观** —— *世界模型*（f1~f3 + 在线 LoRA）学「世界怎么动」；
  *策略 actor*（自己一套 f1–f3）通过在世界模型的梦里反传 goal loss 学「我该怎么办」。两套参数完全不相交。

## 架构矩阵

| 域 \ 阶数 | f0 · 静态记忆 | f1 · 一阶惯性 | f2 · 二阶受力 | f3 · 三阶突变 |
|---|---|---|---|---|
| **C · 纯预测** | ⬜ 外部空间数据库 | ✅ | ✅ | ✅ |
| **A · 行动** | ⬜ 动作可承受度表 | ✅ prototype | ⬜ | ✅ prototype |
| **B · 语言** | ⬜ 知识库 | ⬜ | ⬜ | ⬜ |

✅ 已实现 · ⬜ 路线图

## 盒子里的东西

| 文件 | 角色 |
|---|---|
| `micro_autograd.hpp` | 动态 DAG 自动微分：`grad_enabled` 推理开关、Adam、自带 TOML |
| `sandbox_env.hpp` | **契约** — 7 个虚函数 + 调用时序（+ 退役的基因布局） |
| `taylor_agent.hpp` | 双脑：f1~f3 世界模型 + 在线 LoRA + f1~f3 策略 actor（梦里梯度） |
| `ga_rl.hpp` | 退役的 GA/RL 模块（留档，不调用） |
| `flappy_sandbox.hpp` | 沙盒 1 —— Flappy Bird |
| `grid_sandbox.hpp` | 沙盒 2 —— f0 网格迷宫（上下文切片、写回、射线视觉） |
| `plane_sandbox.hpp` | 沙盒 3 —— 连续 2D 平面（子步物理、势能差奖励） |
| `dummy_sandbox.hpp` | 57 行参考沙盒 |
| `braille_canvas.hpp` | Braille 2×4 亚像素画布 + ANSI 整帧编码 |
| `flappy_ui.hpp` · `run_flappy.hpp` · `run_maze.hpp` · `run_plane.hpp` | 沙盒的绘制与主循环 |
| `main.cpp` | 控制台初始化、沙盒菜单、Windows Terminal 自启动 |
| `i18n.hpp` | 按 Windows 显示语言切中/英 |
| `config.toml` | 超参数（代码里有默认值） |

## 沙盒

| | 状态 | 动作 | 练什么 |
|---|---|---|---|
| **Flappy Bird** | `[y, vy]` | 1（振翅） | f1/f2/f3 分工 + 重力突变下的在线 LoRA |
| **Grid Maze** | `[x, y, 射线↑ → ↓ ←]` | 4（one-hot） | f0 地图数据库 · 上下文切片 · 写回 · 射线视觉（`V`） |
| **Plane** | `[x, y, vx, vy]` | 2（`ax, ay` ∈ [−1,1]） | 连续控制 · 势能差奖励 · 到目标后目标重刷 |

## 快速开始

```bash
g++ -O2 -std=c++17 main.cpp -o main.exe   # 或者直接跑 build.bat
./main.exe
```

- 仅 Windows（用了 Win32 控制台 API）。
- 双击 `main.exe` 时如果装了 **Windows Terminal** 会自动在 WT 里重启自己。
- 界面语言跟随 Windows 显示语言（中 / 英）。

菜单：`1` Flappy · `2` Grid Maze · `3` Plane · `Q` 退出。沙盒里按 `Q` 回菜单。
Flappy：`M` AI/手动 · `SPACE` 振翅 · `G` 重力 · `L` LoRA · `R` 重置。
Maze：`V` 射线视觉 · `L` LoRA · `R` 重置。
Plane：`L` LoRA · `R` 重置。
（所有沙盒里 `L` 开关在线 LoRA）

## 写自己的沙盒

继承 `sandbox_env` —— 契约看 `sandbox_env.hpp`，57 行的参考实现看 `dummy_sandbox.hpp` ——
再加一个 `run_<你的>.hpp` 和 `main.cpp` 里一条菜单项就行。

## Roadmap

1. **f0** — 外部静态世界数据库（上下文切片 + 写回）← *就是现在的迷宫沙盒*
2. **Latent JEPA** — EMA target encoder + VICReg
3. **语言** — 概念轨迹域，同一套 f1–f3 手法
4. **顶层 MoE router** + 反事实 rollout + C ABI 插件

## License

GPL-3.0 —— 见 [LICENSE](LICENSE)
