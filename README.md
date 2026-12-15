# Taylor-JEPA (f1~f3) + Online LoRA + GA + RL

一个约 1000 行的纯 C++17 小项目：**一个用自动微分训练出来的物理世界模型**，加上一套**在梦里用遗传算法进化的策略脑**，
一起在终端里用 Braille 亚像素画出来的 Flappy Bird 上跑。

零依赖。只要一个 `g++` 和 Windows 控制台。

## 它是什么

两个脑，参数集完全不相交：

### 1. 世界模型（JEPA，f1 ~ f3）—— 管客观物理

把 `(y, vy, flap)` 预测成下一帧的 `(y', vy')`。f1/f2/f3 是一组按泰勒阶数分的**专家**，gate 决定这一刻听谁的：

| 支路 | 含义 | 形状 |
|---|---|---|
| `f1` | 一阶线性惯性（永远常驻） | 线性 |
| `f2` | 二阶有界受力（重力 / 曲率） | `tanh → tanh` |
| `f3` | 三阶急动度突变（撞击 / 振翅脉冲） | `relu` |
| `gate` | 门控：这一步听 `f2` 还是 `f3` | `sigmoid`，2 路 |

输出是 `x + dz`（残差）。每个线性层都写成 `base(W, b) + rank-r LoRA(A, B)`，
出厂预训练只训 `base`，之后 `base` 冻结，只有 `A/B` 会被在线更新。

### 2. 策略脑（GA + RL）—— 管主观策略

5 个基因的线性策略：看到 `(dy_to_gap, vy, dx_to_pipe)` 就决定 `flap / 不 flap`。每一帧：

1. 24 个基因各自丢进世界模型里**脑补 32 帧**，算适应度
2. 冠军做一次拉马克式 RL 微调（加高斯扰动，变好就收下）
3. 前 4 名精英保留，中间 16 个交叉 + 变异，最后 4 个注入全新基因防团灭

### 3. 在线 LoRA —— 惊讶度驱动

真实世界与梦境预测的误差超过阈值时，拿最近 64 帧真实转移做几步梯度更新 `A/B`。
**不是**重新训练世界模型，只是微调旁路。

## 为什么快

`tensor::grad_enabled` 这个全局开关。关掉时算子只算数值、**连 `prev` 节点都不挂**。
实测：关掉后 `prev.size() == 0`、所有梯度为 0、输出与开图时逐位相同。

一帧要跑：24 基因 × 32 步梦境 = 768 次前向 + 45 帧实况推演 + 1 次误差检查。
不关图的话，每次前向都堆一串 `shared_ptr` 节点和 `std::function` 闭包，帧预算直接爆掉。

## 文件

```
 micro_autograd.hpp    TOML 读取器 + 微自动微分引擎（tensor / 算子 / LoRA / Adam）
 sandbox_env.hpp       ★ 沙盒契约：7 个纯虚函数 + 基因布局 + 调用时序（写新沙盒看这个）
 taylor_agent.hpp      双脑：世界模型 f1~f3 + 在线 LoRA + 梦境 GA/RL
 flappy_sandbox.hpp    flappy 沙盒实现（128 行）
 dummy_sandbox.hpp     最小示例沙盒（57 行，照抄这个写自己的）
 braille_canvas.hpp    Braille 亚像素画布 + 整帧 ANSI 编码
 flappy_ui.hpp         flappy 专用画面：世界 / 梦境轨迹 / 右侧 HUD
 main.cpp              驱动层（111 行）：config → sandbox → agent → 每帧循环 → 渲染
 config.toml           超参数（删掉也能跑，代码里有默认值）
 build.bat             g++ -O3 -march=native -ffast-math -std=c++17 main.cpp -o main.exe
```

### 写自己的沙盒

1. 继承 `sandbox_env`，实现 7 个纯虚函数 —— 长度参考 `dummy_sandbox.hpp`：
   `state_dim` / `action_dim` / `generate_pretrain_data` / `extract_policy_features` /
   `decode_action` / `evaluate_dream_step` / `clamp_genome` / `sample_prior_genome`
2. 在 `main.cpp` 里把 `flappy_sandbox env;` 换成你的类，接上 `step_real` 和绘制
3. 完 —— `taylor_agent.hpp` 里没有一行 flappy 的代码

**策略基因布局**（`taylor_agent` 按这个下标读你的 genes，`F` = 特征维数）：

```
 长度 = action_dim * (F + 1) + 1
 genes[a * (F + 1) + f]   动作 a 对特征 f 的权重
 genes[a * (F + 1) + F]   动作 a 的偏置
 genes.back()             f3_thrift —— 算力吝啬度
```

## 构建 & 运行

```bash
g++ -O2 -std=c++17 main.cpp -o main.exe
./main.exe
```

> **平台限制**：Windows only。用了 `conio.h`（`_kbhit` / `_getch`）和 Win32 控制台 API
> （`SetConsoleOutputCP`、虚拟终端序列、最大化窗口）。

## 操作

| 键 | 作用 |
|---|---|
| `M` | 切换 AI 梦境托管 / 人类手动 |
| `空格` | 手动拍翅膀 |
| `G` | 切换重力：地球 9.8 / 月球 3.2 / 木星 18.5 |
| `L` | 开关在线 LoRA |
| `R` | 重置（清 LoRA、重生种群、重置游戏） |
| `Q` | 退出 |

## 实测

- 24 个种群，**20 代以内**开始稳定过柱
- 切换重力几乎零适应成本 —— 改的是 LoRA 旁路，策略基因基本不用重新演化
- **月球重力（g = 3.2）存在物理不可达**：管间距 75 / 2.6 = 28.8 帧 = 1.44 s，
  最大下落 `½·3.2·1.44² ≈ 3.3 m`，而缺口中心最大落差 `7.4 − 2.6 = 4.8 m`；
  一次拍翅上升 `4.6²/(2·3.2) = 3.3 m`，缺口有效窗口只有 `2×(1.5−0.28) = 2.44 m`。
  上升跳穿、下落追不上 —— 不是 AI 菜，是这组参数下真的到不了。

## License

GPL v3.0
