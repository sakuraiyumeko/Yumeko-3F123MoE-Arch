#pragma once
#include "flappy_sandbox.hpp"
#include "braille_canvas.hpp"
#include "taylor_agent.hpp"
#include "i18n.hpp"
#include <cstdio>
#include <string>

// ============================================================================
// flappy_ui —— flappy 专用的画面：世界 + 梦境轨迹 + 右侧 HUD
// 换沙盒就连这块一起换（braille_canvas 是通用的，可以直接留着用）
// ============================================================================
struct flappy_hud {
    bool auto_pilot = true;
    int  grav_mode  = 0;
    bool do_flap    = false;
};

inline void draw_flappy_world(braille_canvas& canvas, const flappy_sandbox& env, const taylor_agent& agent) {
    canvas.clear();
    int ground_py = canvas.px_h - 6, ceil_py = 6;
    auto map_y = [&](float h) {
        return ground_py - static_cast<int>((std::clamp(h, 0.0f, 10.0f) / 10.0f) * (ground_py - ceil_py));
    };

    canvas.draw_line(0, ceil_py, canvas.px_w - 1, ceil_py, 4);
    canvas.draw_line(0, ground_py, canvas.px_w - 1, ground_py, 4);

    for (const auto& p : env.pipes) {
        int x0 = static_cast<int>(p.x - 8.0f), x1 = static_cast<int>(p.x + 8.0f);
        canvas.draw_rect(x0, ceil_py + 1, x1, map_y(p.gap_y + p.gap_h * 0.5f), 4);
        canvas.draw_rect(x0, map_y(p.gap_y - p.gap_h * 0.5f), x1, ground_py - 1, 4);
    }
    int bx_px = static_cast<int>(env.bird_x), by_px = map_y(env.bird_y);

    // 淘汰种群虚影
    for (int i = 1; i < agent.pop_size; i += 2) {
        int px = bx_px, py = by_px;
        const auto& path = agent.population.at(i).dream_states;
        for (size_t s = 0; s < path.size(); ++s) {
            int nx = bx_px + static_cast<int>((s + 1) * env.pipe_speed);
            int ny = map_y(path.at(s).at(0));
            if (s % 2 == 0) canvas.draw_line(px, py, nx, ny, 4);
            px = nx; py = ny;
        }
    }
    // 冠军梦境轨迹
    const auto& champ = agent.population.at(0);
    int cx_prev = bx_px, cy_prev = by_px;
    for (size_t s = 0; s < champ.dream_states.size(); ++s) {
        int cx = bx_px + static_cast<int>((s + 1) * env.pipe_speed);
        int cy = map_y(champ.dream_states.at(s).at(0));
        uint8_t col = (champ.dream_f3_wakes.at(s) > 0.5f) ? 3 : 2;
        canvas.draw_line(cx_prev, cy_prev, cx, cy, col);
        if (s % 4 == 3) canvas.draw_circle(cx, cy, 2, col, true);
        cx_prev = cx; cy_prev = cy;
    }
    // 小鸟本体
    canvas.draw_circle(bx_px, by_px, 4, 1, true);
    canvas.draw_line(bx_px + 4, by_px, bx_px + 7, by_px + 1, 3);
}

// 右侧仪表盘：返回第 cy 行要追加的文字
inline std::string flappy_hud_line(int cy, const flappy_sandbox& env, const taylor_agent& agent, const flappy_hud& hud) {
    char info[160];

    if (cy == 1) return T("\033[1;37m=== 解耦内核状态 (config.toml 驱动) ===\033[0m",
                          "\033[1;37m=== decoupled kernel (config.toml driven) ===\033[0m");
    if (cy == 2) {
        snprintf(info, sizeof(info), T("控制模式 [M]: %s", "control [M]: %s"),
                 hud.auto_pilot ? T("\033[1;32mAI 梦境托管\033[0m", "\033[1;32mAI dream pilot\033[0m")
                                : T("\033[1;33m手动 (空格)\033[0m", "\033[1;33mmanual (space)\033[0m"));
        return info;
    }
    if (cy == 3) {
        const char* g_name = (hud.grav_mode == 0) ? T("地球标准 (9.8)", "Earth (9.8)")
                           : (hud.grav_mode == 1 ? T("\033[1;33m月球低重 (3.2)\033[0m", "\033[1;33mMoon low-g (3.2)\033[0m")
                                                 : T("\033[1;35m木星超重 (18.5)\033[0m", "\033[1;35mJupiter high-g (18.5)\033[0m"));
        snprintf(info, sizeof(info), T("重力法则 [G]: %s", "gravity [G]: %s"), g_name);
        return info;
    }
    if (cy == 5) return T("\033[1;37m=== 梦境进化 (GA + RL 策略脑) ===\033[0m",
                          "\033[1;37m=== dream evolution (GA + RL policy) ===\033[0m");
    if (cy == 6) { snprintf(info, sizeof(info), T("梦境代数: 第 %d 代 (种群:%d)", "generation %d (pop %d)"), agent.generation, agent.pop_size); return info; }
    if (cy == 7) { snprintf(info, sizeof(info), T("冠军适应度: %+6.1f", "champion fitness: %+6.1f"), agent.population.at(0).fitness); return info; }
    if (cy == 9) return T("\033[1;37m=== JEPA (f1~f3) + 在线 LoRA ===\033[0m",
                          "\033[1;37m=== JEPA (f1~f3) + online LoRA ===\033[0m");
    if (cy == 10) return T("\033[36mf1 [线性惯性]\033[0m ", "\033[36mf1 [linear inertia]\033[0m ") + make_bar(1.0f);
    if (cy == 11) { snprintf(info, sizeof(info), T("\033[32mf2 [有界受力]\033[0m %s %3.0f%%", "\033[32mf2 [bounded forces]\033[0m %s %3.0f%%"),
                             make_bar(agent.last_f2_wake).c_str(), agent.last_f2_wake * 100); return info; }
    if (cy == 12) { snprintf(info, sizeof(info), T("\033[31mf3 [突变奇点]\033[0m %s %3.0f%%", "\033[31mf3 [jerk / singularity]\033[0m %s %3.0f%%"),
                             make_bar(agent.last_f3_wake).c_str(), agent.last_f3_wake * 100); return info; }
    if (cy == 13) {
        snprintf(info, sizeof(info), T("在线 LoRA [L]: %s (微调:%d)", "online LoRA [L]: %s (updates:%d)"),
                 agent.lora_enabled ? T("\033[1;32m开启\033[0m", "\033[1;32mon\033[0m")
                                    : T("\033[1;31m关闭\033[0m", "\033[1;31moff\033[0m"), agent.lora_updates);
        return info;
    }
    if (cy == 14) {
        return agent.lora_adapting_now
             ? T("\033[1;43;30m [⚡ LoRA 正在重写物理脑!] \033[0m", "\033[1;43;30m [⚡ LoRA rewriting the physics brain!] \033[0m")
             : T("\033[32m [✓ 物理预测精准，主干锁定] \033[0m", "\033[32m [✓ prediction accurate, base locked] \033[0m");
    }
    if (cy == 17) return T("\033[1;37m=== 交互按键 ===\033[0m", "\033[1;37m=== keys ===\033[0m");
    if (cy == 18) return T(" [M] 切换 AI / 手动 | [SPACE] 振翅", " [M] AI / manual | [SPACE] flap");
    if (cy == 19) return T(" [G] 重力 | [L] LoRA | [E] GA/RL | [R] 重置", " [G] gravity | [L] LoRA | [E] GA/RL | [R] reset");
    if (cy == 20) return T(" [Q] 退出", " [Q] quit");
    return "";
}
