#pragma once
#include "taylor_agent.hpp"
#include "flappy_sandbox.hpp"
#include "flappy_ui.hpp"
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
// run_flappy —— flappy 沙盒的主循环（按 Q 返回菜单）
// ============================================================================
inline void run_flappy(const toml_config& cfg) {
    flappy_sandbox env;
    taylor_agent agent;

    std::cout << "\033[2J\033[?25l"
              << T("正在初始化解耦双脑引擎 (flappy)...\n", "initializing decoupled dual-brain engine (flappy)...\n");
    agent.init(cfg, env);

    int cols, rows;
    get_console_size(cols, rows);
    braille_canvas canvas(std::max(50, cols - 58), std::max(24, rows - 4));

    flappy_hud hud;
    std::string frame_buf;
    frame_buf.reserve(cols * rows * 16);

    while (true) {
        bool manual_flap = false;
#ifdef _WIN32
        while (_kbhit()) {
            char ch = static_cast<char>(std::toupper(_getch()));
            if (ch == 'Q') return;
            else if (ch == ' ') manual_flap = true;
            else if (ch == 'M') hud.auto_pilot = !hud.auto_pilot;
            else if (ch == 'G') {
                hud.grav_mode = (hud.grav_mode + 1) % 3;
                env.gravity = (hud.grav_mode == 0) ? 9.8f : (hud.grav_mode == 1 ? 3.2f : 18.5f);
            } else if (ch == 'L') agent.lora_enabled = !agent.lora_enabled;
            else if (ch == 'E') agent.ga_rl_enabled = !agent.ga_rl_enabled;
            else if (ch == 'R') {
                hud.grav_mode = 0; env.gravity = 9.8f;
                agent.reset_adaptation();
                env.reset();
            }
        }
#endif

        // 1. 环境 → 状态
        float_vec prev_s = {env.bird_y, env.bird_vy};

        // 2. 双脑决策（梦境 GA + RL）
        float_vec ai_act = agent.plan_action(prev_s, env);
        float_vec act    = hud.auto_pilot ? ai_act : float_vec{manual_flap ? 1.0f : 0.0f};

        // 3. 真实世界步进
        env.step_real(act.at(0));
        float_vec next_s = {env.bird_y, env.bird_vy};

        // 4. 观察真实转移 → 惊讶度驱动的在线 LoRA
        agent.observe_and_adapt(prev_s, act, next_s, &env);

        hud.do_flap = (act.at(0) > 0.5f);

        // 5. 渲染
        draw_flappy_world(canvas, env, agent);

        frame_buf.clear();
        frame_buf += std::string("\033[H\033[1;36m [Decoupled Architecture] config.toml + micro_autograd + taylor_agent + sandbox\033[0m")
                     + T("   得分: \033[1;33m", "   score: \033[1;33m") + std::to_string(env.score)
                     + T("\033[0m (最高: ", "\033[0m (best: ") + std::to_string(env.best_score) + ")\n";
        braille_append_frame(frame_buf, canvas, [&](int cy) {
            return flappy_hud_line(cy, env, agent, hud);
        });

        std::fwrite(frame_buf.data(), 1, frame_buf.size(), stdout);
        std::fflush(stdout);
        std::this_thread::sleep_for(std::chrono::milliseconds(28));
    }
}
