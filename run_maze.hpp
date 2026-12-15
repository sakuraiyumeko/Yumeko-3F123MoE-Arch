#pragma once
#include "taylor_agent.hpp"
#include "grid_sandbox.hpp"
#include "braille_canvas.hpp"
#include "i18n.hpp"

#include <iostream>
#include <cstdio>
#include <string>
#include <thread>
#include <chrono>
#include <cctype>

#ifdef _WIN32
#include <conio.h>
#endif

// ============================================================================
// run_maze —— f0 迷宫沙盒的主循环（按 Q 返回菜单）
//   白色 = 全局未探索 · 绿色 = 模型已经发现的部分 · 红 = 目标
// ============================================================================

inline void draw_maze_world(braille_canvas& canvas, const grid_sandbox& env, const taylor_agent& agent) {
    canvas.clear();
    using S = grid_sandbox;

    int cell = std::min(canvas.px_w / S::W, canvas.px_h / S::H);
    if (cell < 2) cell = 2;
    int ox = (canvas.px_w - S::W * cell) / 2;
    int oy = (canvas.px_h - S::H * cell) / 2;

    auto cx_ = [&](int x) { return ox + x * cell + cell / 2; };
    auto cy_ = [&](int y) { return oy + y * cell + cell / 2; };

    for (int y = 0; y < S::H; ++y)
        for (int x = 0; x < S::W; ++x) {
            uint8_t c = env.f0.at(y * S::W + x);
            if (c == S::UNKNOWN) {
                canvas.set_pixel(cx_(x), cy_(y), 5);              // 白：未探索
            } else if (c == S::WALL) {
                int x0 = ox + x * cell, y0 = oy + y * cell;
                canvas.draw_rect(x0, y0, x0 + cell - 1, y0 + cell - 1, 2);   // 绿：已发现
            } else if (c == S::GOAL) {
                canvas.draw_circle(cx_(x), cy_(y), std::max(1, cell / 2 - 1), 3, true);
            } else {
                canvas.set_pixel(cx_(x), cy_(y), 2);              // 绿：已发现空地
            }
        }

    // 冠军的梦境轨迹
    const auto& champ = agent.population.at(0);
    for (size_t s = 0; s < champ.dream_states.size(); ++s) {
        int dx = (int)std::lround(champ.dream_states.at(s).at(0));
        int dy = (int)std::lround(champ.dream_states.at(s).at(1));
        if (dx < 0 || dx >= S::W || dy < 0 || dy >= S::H) continue;
        uint8_t col = (champ.dream_f3_wakes.at(s) > 0.5f) ? 3 : 2;
        canvas.draw_circle(cx_(dx), cy_(dy), 1, col, true);
    }

    // agent 本体
    canvas.draw_circle(cx_(env.ax), cy_(env.ay), std::max(2, cell / 2 - 1), 1, true);
}

inline std::string maze_hud_line(int cy, const grid_sandbox& env, const taylor_agent& agent) {
    char info[160];
    const int total = grid_sandbox::W * grid_sandbox::H;

    if (cy == 1) return T("\033[1;37m=== f0 外部数据库 (网格迷宫) ===\033[0m",
                          "\033[1;37m=== f0 external database (grid maze) ===\033[0m");
    if (cy == 2) { snprintf(info, sizeof(info), T("已探索: %d / %d 格 (%.0f%%)", "explored: %d / %d cells (%.0f%%)"), env.explored_count(), total,
                             100.0f * env.explored_count() / total); return info; }
    if (cy == 3) { snprintf(info, sizeof(info), T("位置: (%d, %d)   步数: %d", "pos: (%d, %d)   steps: %d"), env.ax, env.ay, env.steps); return info; }
    if (cy == 4) { snprintf(info, sizeof(info), T("视觉 [V]: %s", "vision [V]: %s"),
                            env.ray_vision ? T("\033[1;32m射线追踪 ON \033[0m", "\033[1;32mray-cast ON \033[0m")
                                           : T("\033[1;33m仅邻格  OFF\033[0m", "\033[1;33madjacent OFF\033[0m")); return info; }
    if (cy == 6) { snprintf(info, sizeof(info), T("通关: %d 次   最快: %d 步", "wins: %d   best: %d steps"), env.wins, env.best_steps); return info; }
    if (cy == 8) return T("\033[1;37m=== 梦境进化 (GA + RL) ===\033[0m", "\033[1;37m=== dream evolution (GA + RL) ===\033[0m");
    if (cy == 9) { snprintf(info, sizeof(info), T("代数: %d   种群: %d", "generation: %d   pop: %d"), agent.generation, agent.pop_size); return info; }
    if (cy == 10) { snprintf(info, sizeof(info), T("冠军适应度: %+6.1f", "champion fitness: %+6.1f"), agent.population.at(0).fitness); return info; }
    if (cy == 12) return T("\033[1;37m=== JEPA (f1~f3) + 在线 LoRA ===\033[0m", "\033[1;37m=== JEPA (f1~f3) + online LoRA ===\033[0m");
    if (cy == 13) { snprintf(info, sizeof(info), T("\033[32mf2 [有界受力]\033[0m %s %3.0f%%", "\033[32mf2 [bounded forces]\033[0m %s %3.0f%%"),
                             make_bar(agent.last_f2_wake).c_str(), agent.last_f2_wake * 100); return info; }
    if (cy == 14) { snprintf(info, sizeof(info), T("\033[31mf3 [突变奇点]\033[0m %s %3.0f%%", "\033[31mf3 [jerk / singularity]\033[0m %s %3.0f%%"),
                             make_bar(agent.last_f3_wake).c_str(), agent.last_f3_wake * 100); return info; }
    if (cy == 15) { snprintf(info, sizeof(info), T("在线 LoRA [L]: %s (微调:%d)", "online LoRA [L]: %s (updates:%d)"),
                             agent.lora_enabled ? T("\033[1;32m开启\033[0m", "\033[1;32mon\033[0m")
                                                : T("\033[1;31m关闭\033[0m", "\033[1;31moff\033[0m"), agent.lora_updates); return info; }
    if (cy == 18) return T("\033[1;37m=== 交互按键 ===\033[0m", "\033[1;37m=== keys ===\033[0m");
    if (cy == 19) return T(" [V] 射线    [L] LoRA    [E] GA/RL", " [V] ray    [L] LoRA    [E] GA/RL");
    if (cy == 20) return T(" [R] 重置 (清空 f0 重新探索)", " [R] reset (clear f0, re-explore)");
    if (cy == 21) return T(" [Q] 返回菜单", " [Q] back to menu");
    return "";
}

inline void run_maze(const toml_config& cfg) {
    grid_sandbox env(cfg.get_b("maze.ray_vision", true));
    taylor_agent agent;

    std::cout << "\033[2J\033[?25l" << T("正在初始化 f0 迷宫沙盒...\n", "initializing f0 maze sandbox...\n");
    agent.init(cfg, env);

    int cols, rows;
    get_console_size(cols, rows);
    braille_canvas canvas(std::max(50, cols - 58), std::max(24, rows - 4));

    std::string frame_buf;
    frame_buf.reserve(cols * rows * 16);

    while (true) {
#ifdef _WIN32
        while (_kbhit()) {
            char ch = static_cast<char>(std::toupper(_getch()));
            if (ch == 'Q') return;
            else if (ch == 'L') agent.lora_enabled = !agent.lora_enabled;
            else if (ch == 'E') agent.ga_rl_enabled = !agent.ga_rl_enabled;
            else if (ch == 'V') env.ray_vision = !env.ray_vision;
            else if (ch == 'R') { agent.reset_adaptation(); env.reset(); }
        }
#endif

        float_vec prev_s = env.current_state();
        float_vec act = agent.plan_action(prev_s, env);

        int d = 0;
        for (int i = 1; i < 4; ++i) if (act.at(i) > act.at(d)) d = i;
        bool won = env.step_real(d);
        float_vec next_s = env.current_state();
        if (!won) agent.observe_and_adapt(prev_s, act, next_s, &env);

        draw_maze_world(canvas, env, agent);

        frame_buf.clear();
        frame_buf += std::string("\033[H\033[1;36m [f0] 外部数据库迷宫 · 射线视觉 · 写回探索\033[0m")
                     + T("   通关: \033[1;33m", "   wins: \033[1;33m") + std::to_string(env.wins)
                     + T("\033[0m (最快: ", "\033[0m (best: ") + std::to_string(env.best_steps) + T(" 步)\n", " steps)\n");
        braille_append_frame(frame_buf, canvas, [&](int cy) { return maze_hud_line(cy, env, agent); });

        std::fwrite(frame_buf.data(), 1, frame_buf.size(), stdout);
        std::fflush(stdout);
        std::this_thread::sleep_for(std::chrono::milliseconds(28));
    }
}
