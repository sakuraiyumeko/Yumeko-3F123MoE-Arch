#pragma once
#include "taylor_agent.hpp"
#include "plane_sandbox.hpp"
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
// run_plane —— 连续 2D 平面沙盒（走到目标点），用 Braille 画布画
//   场景 640×480 等比缩进 canvas 的亚像素网格
// ============================================================================

inline void draw_plane_world(braille_canvas& canvas, const plane_sandbox& env, const taylor_agent& agent) {
    canvas.clear();
    using S = plane_sandbox;

    float sc = std::min(canvas.px_w / S::W, canvas.px_h / S::H);
    float ox = (canvas.px_w - S::W * sc) * 0.5f;
    float oy = (canvas.px_h - S::H * sc) * 0.5f;
    auto mx = [&](float x) { return static_cast<int>(std::lround(ox + x * sc)); };
    auto my = [&](float y) { return static_cast<int>(std::lround(oy + y * sc)); };

    // 目标（红圈）
    canvas.draw_circle(mx(env.gx), my(env.gy), 4, 3, false);
    canvas.draw_circle(mx(env.gx), my(env.gy), 1, 3, true);

    // 冠军的梦境轨迹（拦截非有限值/远处越界点，避免 draw_line 被天文数字拖死）
    auto okpt = [&](const float_vec& p) {
        float px = p.at(0), py = p.at(1);
        return std::isfinite(px) && std::isfinite(py) &&
               px > -0.5f * S::W && px < 1.5f * S::W &&
               py > -0.5f * S::H && py < 1.5f * S::H;
    };
    const auto& champ = agent.population.at(0);
    for (size_t s = 1; s < champ.dream_states.size(); ++s) {
        const auto& p0 = champ.dream_states.at(s - 1);
        const auto& p1 = champ.dream_states.at(s);
        if (!okpt(p0) || !okpt(p1)) continue;
        int x0 = mx(p0.at(0)), y0 = my(p0.at(1));
        int x1 = mx(p1.at(0)), y1 = my(p1.at(1));
        uint8_t col = (champ.dream_f3_wakes.at(s) > 0.5f) ? 3 : 2;
        canvas.draw_line(x0, y0, x1, y1, col);
    }

    // agent（青点） + 速度线
    int ax_ = mx(env.x), ay_ = my(env.y);
    canvas.draw_circle(ax_, ay_, 2, 1, true);
    canvas.draw_line(ax_, ay_, mx(env.x + env.vx * 6.0f), my(env.y + env.vy * 6.0f), 1);
}

inline std::string plane_hud_line(int cy, const plane_sandbox& env, const taylor_agent& agent) {
    char info[160];

    if (cy == 1) return T("\033[1;37m=== continuous plane · 走到目标点 ===\033[0m",
                          "\033[1;37m=== continuous plane · reach the goal ===\033[0m");
    if (cy == 2) { snprintf(info, sizeof(info), T("通关: %d 次   最快: %d 步", "wins: %d   best: %d steps"),
                             env.wins, env.best_steps); return info; }
    if (cy == 3) { snprintf(info, sizeof(info), "pos (%.0f, %.0f)  vel (%.1f, %.1f)",
                             env.x, env.y, env.vx, env.vy); return info; }
    if (cy == 5) return T("\033[1;37m=== 梦境进化 (GA + RL) ===\033[0m", "\033[1;37m=== dream evolution (GA + RL) ===\033[0m");
    if (cy == 6) { snprintf(info, sizeof(info), T("代数: %d   种群: %d", "generation: %d   pop: %d"),
                             agent.generation, agent.pop_size); return info; }
    if (cy == 7) { snprintf(info, sizeof(info), T("冠军适应度: %+6.1f", "champion fitness: %+6.1f"),
                             agent.population.at(0).fitness); return info; }
    if (cy == 9) return T("\033[1;37m=== JEPA (f1~f3) + 在线 LoRA ===\033[0m",
                          "\033[1;37m=== JEPA (f1~f3) + online LoRA ===\033[0m");
    if (cy == 10) { snprintf(info, sizeof(info), T("\033[32mf2 [有界受力]\033[0m %s %3.0f%%", "\033[32mf2 [bounded forces]\033[0m %s %3.0f%%"),
                             make_bar(agent.last_f2_wake).c_str(), agent.last_f2_wake * 100); return info; }
    if (cy == 11) { snprintf(info, sizeof(info), T("\033[31mf3 [突变奇点]\033[0m %s %3.0f%%", "\033[31mf3 [jerk / singularity]\033[0m %s %3.0f%%"),
                             make_bar(agent.last_f3_wake).c_str(), agent.last_f3_wake * 100); return info; }
    if (cy == 12) { snprintf(info, sizeof(info), T("在线 LoRA [L]: %s (微调:%d)", "online LoRA [L]: %s (updates:%d)"),
                             agent.lora_enabled ? T("\033[1;32m开启\033[0m", "\033[1;32mon\033[0m")
                                                : T("\033[1;31m关闭\033[0m", "\033[1;31moff\033[0m"), agent.lora_updates); return info; }
    if (cy == 15) return T("\033[1;37m=== 交互按键 ===\033[0m", "\033[1;37m=== keys ===\033[0m");
    if (cy == 16) return T(" [L] LoRA   [E] GA/RL   [R] 重置", " [L] LoRA   [E] GA/RL   [R] reset");
    if (cy == 17) return T(" [Q] 返回菜单", " [Q] back to menu");
    return "";
}

inline void run_plane(const toml_config& cfg) {
    plane_sandbox env;
    taylor_agent agent;

    std::cout << "\033[2J\033[?25l"
              << T("正在初始化 continuous plane 沙盒...\n", "initializing continuous plane sandbox...\n");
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
            else if (ch == 'R') { agent.reset_adaptation(); env.reset(); }
        }
#endif

        float_vec prev_s = env.current_state();
        float_vec act = agent.plan_action(prev_s, env);
        bool won = env.step_real(act.at(0), act.at(1));
        float_vec next_s = env.current_state();
        if (!won) agent.observe_and_adapt(prev_s, act, next_s, &env);

        draw_plane_world(canvas, env, agent);

        frame_buf.clear();
        frame_buf += std::string("\033[H\033[1;36m [plane] 2D continuous · 1/(a+b·d²) reward\033[0m")
                     + T("   通关: \033[1;33m", "   wins: \033[1;33m") + std::to_string(env.wins)
                     + T("\033[0m (最快: ", "\033[0m (best: ") + std::to_string(env.best_steps) + T(" 步)\n", " steps)\n");
        braille_append_frame(frame_buf, canvas, [&](int cy) { return plane_hud_line(cy, env, agent); });

        std::fwrite(frame_buf.data(), 1, frame_buf.size(), stdout);
        std::fflush(stdout);
        std::this_thread::sleep_for(std::chrono::milliseconds(28));
    }
}
