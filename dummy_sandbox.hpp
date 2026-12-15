#pragma once
#include "sandbox_env.hpp"

// ============================================================================
// dummy_sandbox —— 最小示例沙盒（用来证明 sandbox_env 这层抽象够用）
//
//   世界: x  <-  x + 0.5 * act       act ∈ {+1, -1}
//   目标: 把 x 拉回 0 附近            奖励 = -|x|
//   状态 1 维 · 动作 1 维 · 特征 1 维  →  基因 1*(1+1)+1 = 3 个: [w, bias, thrift]
//
// 想写自己的沙盒，照这个文件的长度抄就行。
// ============================================================================
struct dummy_sandbox : public sandbox_env {
    static constexpr float step_scale = 0.5f;

    std::mt19937 rng{7};

    int state_dim() const override  { return 1; }
    int action_dim() const override { return 1; }

    void generate_pretrain_data(int n_samples, tensor_ptr& X_sa, tensor_ptr& Y_next_s) override {
        X_sa = make_tensor(n_samples, 2);
        Y_next_s = make_tensor(n_samples, 1);
        std::uniform_real_distribution<float> dx(-5.0f, 5.0f), da(-1.0f, 1.0f);
        for (int i = 0; i < n_samples; ++i) {
            float x = dx(rng), act = (da(rng) > 0.0f) ? 1.0f : -1.0f;
            X_sa->data.at(i * 2 + 0) = x;
            X_sa->data.at(i * 2 + 1) = act;
            Y_next_s->data.at(i) = x + step_scale * act;
        }
    }

    float_vec extract_policy_features(const float_vec& state, int) const override {
        return {state.at(0)};
    }

    float_vec decode_action(const float_vec& logits) const override {
        return {(logits.at(0) > 0.0f) ? 1.0f : -1.0f};
    }

    std::pair<float, bool> evaluate_dream_step(const float_vec& next_state, const float_vec&, int) const override {
        float x = next_state.at(0);
        bool dead = (std::abs(x) > 8.0f);
        return {-std::abs(x) - (dead ? 50.0f : 0.0f), dead};
    }

    float_vec sample_prior_genome(std::mt19937& r) const override {
        std::normal_distribution<float> g(0.0f, 0.5f);
        return {g(r), g(r), 0.3f};
    }

    void clamp_genome(float_vec& g) const override {
        int n = (int)g.size();
        if (n <= 3) {          // 旧布局: [w, bias, thrift]
            g.at(0) = std::clamp(g.at(0), -2.0f, 2.0f);
            g.at(1) = std::clamp(g.at(1), -2.0f, 2.0f);
            g.at(2) = std::clamp(g.at(2),  0.0f, 1.5f);
            return;
        }
        g.at(0) = std::clamp(g.at(0), -2.0f, 2.0f);
        for (int i = 1; i < n - 2; ++i) g.at(i) = std::clamp(g.at(i), -3.0f, 3.0f);
        g.at(n - 2) = std::clamp(g.at(n - 2), -2.0f, 2.0f);
        g.at(n - 1) = std::clamp(g.at(n - 1),  0.0f, 1.5f);
    }
};
