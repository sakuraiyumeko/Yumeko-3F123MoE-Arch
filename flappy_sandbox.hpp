#pragma once
#include "sandbox_env.hpp"

// ============================================================================
// flappy_sandbox —— 一个具体的沙盒实现（Flappy Bird）
//   状态 s = [y, vy]          (2 维)
//   动作 a = [flap]           (1 维, >0.5 拍翅)
//   特征 F = [dy_to_gap, vy*0.2, dx_to_pipe]   (3 维)
//   基因 = 1*(3+1)+1 = 5 个
// ============================================================================
struct pipe_obj { float x, gap_y, gap_h; bool scored = false; };

struct flappy_sandbox : public sandbox_env {
    const float dt = 0.05f;
    const float flap_impulse = 4.6f;
    const float bird_x = 36.0f;
    const float pipe_speed = 2.6f;

    float gravity = 9.8f;
    float bird_y = 5.5f, bird_vy = 0.0f;
    int score = 0, best_score = 0;
    std::vector<pipe_obj> pipes;
    std::mt19937 rng{123};
    std::uniform_real_distribution<float> gap_dist{2.6f, 7.4f};

    flappy_sandbox() { reset(); }

    void reset() {
        bird_y = 5.5f; bird_vy = 0.0f; score = 0;
        pipes.clear();
        for (int k = 0; k < 4; ++k)
            pipes.push_back({bird_x + 75.0f + k * 75.0f, gap_dist(rng), 3.0f, false});
    }

    int state_dim() const override  { return 2; } // [y, vy]
    int action_dim() const override { return 1; } // [flap]

    void generate_pretrain_data(int n_samples, tensor_ptr& X_sa, tensor_ptr& Y_next_s) override {
        X_sa = make_tensor(n_samples, 3);
        Y_next_s = make_tensor(n_samples, 2);
        std::uniform_real_distribution<float> dy(1.0f, 9.0f), dvy(-6.0f, 5.0f), dact(0.0f, 1.0f);
        for (int i = 0; i < n_samples; ++i) {
            float y = dy(rng), vy = dvy(rng), act = (dact(rng) > 0.72f) ? 1.0f : 0.0f;
            X_sa->data.at(i * 3 + 0) = y;
            X_sa->data.at(i * 3 + 1) = vy;
            X_sa->data.at(i * 3 + 2) = act;
            float nvy = (act > 0.5f) ? flap_impulse : (vy - 9.8f * dt);
            Y_next_s->data.at(i * 2 + 0) = y + nvy * dt;
            Y_next_s->data.at(i * 2 + 1) = nvy;
        }
    }

    float_vec extract_policy_features(const float_vec& st, int step) const override {
        float fx = bird_x + step * pipe_speed;
        float target_gy = 5.0f, dx = 50.0f;
        for (const auto& p : pipes) {
            if (p.x + 9.0f >= fx) { target_gy = p.gap_y; dx = (p.x - fx) * 0.02f; break; }
        }
        return {st.at(0) - (target_gy - 0.2f), st.at(1) * 0.2f, dx};
    }

    float_vec decode_action(const float_vec& logits) const override {
        return {(logits.at(0) > 0.0f) ? 1.0f : 0.0f};
    }

    std::pair<float, bool> evaluate_dream_step(const float_vec& next_s, const float_vec&, int step) const override {
        float cy = next_s.at(0);
        if (cy <= 0.25f || cy >= 9.75f) return {-300.0f, true};

        float cur_fx  = bird_x + step * pipe_speed;
        float next_fx = bird_x + (step + 1) * pipe_speed;
        float rew = 1.0f; // 存活分
        float target_gy = 5.0f;

        for (const auto& p : pipes) {
            if (p.x + 9.0f >= cur_fx) { target_gy = p.gap_y; break; }
        }
        for (const auto& p : pipes) {
            if (cur_fx < p.x && next_fx >= p.x) rew += 60.0f; // 过管加分
            if (next_fx >= p.x - 9.0f && next_fx <= p.x + 9.0f) {
                if (std::abs(cy - p.gap_y) > p.gap_h * 0.5f - 0.28f) return {-300.0f, true};
                break;
            }
        }
        // 1/(1+x^2) - 0.4 渐近引导势阱
        float x_dist = std::abs(cy - (target_gy - 0.2f));
        rew += 3.5f * ((1.0f / (1.0f + x_dist * x_dist)) - 0.4f);
        return {rew, false};
    }

    void clamp_genome(float_vec& g) const override {
        int n = (int)g.size();
        if (n <= 5) {          // 旧布局: [w0,w1,w2,bias,thrift]
            g.at(0) = std::clamp(g.at(0), -3.5f, -0.3f);
            g.at(1) = std::clamp(g.at(1), -2.5f,  0.0f);
            g.at(2) = std::clamp(g.at(2), -1.0f,  1.0f);
            g.at(3) = std::clamp(g.at(3), -1.5f,  1.2f);
            g.at(4) = std::clamp(g.at(4),  0.0f,  1.5f);
            return;
        }
        // 扩展布局（taylor_agent 追加了 latent 权重）: [env权×3 | latent权 | bias | thrift]
        g.at(0) = std::clamp(g.at(0), -3.5f, -0.3f);
        g.at(1) = std::clamp(g.at(1), -2.5f,  0.0f);
        g.at(2) = std::clamp(g.at(2), -1.0f,  1.0f);
        for (int i = 3; i < n - 2; ++i) g.at(i) = std::clamp(g.at(i), -3.0f, 3.0f);
        g.at(n - 2) = std::clamp(g.at(n - 2), -1.5f,  1.2f);
        g.at(n - 1) = std::clamp(g.at(n - 1),  0.0f,  1.5f);
    }

    float_vec sample_prior_genome(std::mt19937& r) const override {
        std::normal_distribution<float> mut(0.0f, 0.35f);
        return {-1.4f + mut(r), -0.35f + mut(r) * 0.4f, 0.0f, -0.15f + mut(r) * 0.2f, 0.3f};
    }

    // ---- 以下不是接口的一部分：真实世界步进 & 续管 ----
    void step_real(float act) {
        if (act > 0.5f) bird_vy = flap_impulse;
        else            bird_vy -= gravity * dt;
        bird_y += bird_vy * dt;

        bool crashed = (bird_y <= 0.15f || bird_y >= 9.85f);
        for (auto& p : pipes) {
            p.x -= pipe_speed;
            if (!p.scored && p.x < bird_x) {
                p.scored = true;
                score++;
                if (score > best_score) best_score = score;
            }
            if (bird_x >= p.x - 9.0f && bird_x <= p.x + 9.0f) {
                if (std::abs(bird_y - p.gap_y) > p.gap_h * 0.5f - 0.25f) crashed = true;
            }
        }
        if (!pipes.empty() && pipes.front().x < -15.0f) {
            pipes.erase(pipes.begin());
            pipes.push_back({pipes.back().x + 75.0f, gap_dist(rng), 3.0f, false});
        }
        if (crashed) reset();
    }
};
