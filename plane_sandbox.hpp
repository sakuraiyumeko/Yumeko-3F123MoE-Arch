#pragma once
#include "sandbox_env.hpp"

// ============================================================================
// plane_sandbox —— 连续 2D 平面 · 走到目标点（480p）
//   状态 s = [x, y, vx, vy]          （像素坐标 + 速度）
//   动作 a = [ax, ay] ∈ [-1, 1]²     （连续推力）
//   奖励   = 1 / (A + B·d²) + C      d = 到目标的像素距离
//            A=0.1 B=0.01 C=0
// ============================================================================
struct plane_sandbox : public sandbox_env {
    static constexpr float W = 640.0f, H = 480.0f;   // 480p
    // 升级版奖励： r(x) = A/(1+u) + B((1+u)^(1/4) - 1) + D,  u = (x/k)^2
    //   k=100, A=20, B=-52.85, D=0  →  r(0)=20, r(100)=0, x>100 为负, 单调递减
    static constexpr float REW_A = 20.0f, REW_B = -52.85f, REW_D = 0.0f, REW_K = 100.0f;
    static constexpr float STEP_COST = 0.02f;        // 每步的代价（逼它少绕路）
    static constexpr int   SUB  = 4;                 // 每帧拆成 4 个子步
    static constexpr float ACC  = 0.33f;             // 每子步加速度 → 极限速度 ~15 px/帧
    static constexpr float DRAG = 0.92f;             // 每子步阻尼
    static constexpr float HIT_R = 8.0f;             // 到目标判定半径（像素）

    float x = 100.0f, y = 100.0f, vx = 0.0f, vy = 0.0f;
    float gx = 520.0f, gy = 380.0f;
    int steps = 0, wins = 0, best_steps = 0;
    std::mt19937 rng{2024};

    plane_sandbox() { reset(); }

    void reset() {
        x = 100.0f; y = 100.0f; vx = 0.0f; vy = 0.0f; steps = 0;
        gx = 520.0f; gy = 380.0f;
    }

    // 到达目标后：把目标随机刷新到另外一个地方（离当前位置 150px 以上）
    void new_goal() {
        std::uniform_real_distribution<float> ux(40.0f, W - 40.0f), uy(40.0f, H - 40.0f);
        for (int i = 0; i < 50; ++i) {
            float nx = ux(rng), ny = uy(rng);
            float dx = nx - x, dy = ny - y;
            if (dx * dx + dy * dy > 150.0f * 150.0f) { gx = nx; gy = ny; return; }
        }
        gx = ux(rng); gy = uy(rng);
    }

    float dist_to_goal(float px, float py) const {
        float dx = gx - px, dy = gy - py;
        return std::sqrt(dx * dx + dy * dy);
    }

    int state_dim() const override  { return 4; }

    int action_dim() const override { return 2; }

    void generate_pretrain_data(int n_samples, tensor_ptr& X_sa, tensor_ptr& Y_next_s) override {
        X_sa = make_tensor(n_samples, 6);       // [x, y, vx, vy, ax, ay]
        Y_next_s = make_tensor(n_samples, 4);   // 下一帧 [x', y', vx', vy']
        std::uniform_real_distribution<float> dx_(0.0f, W), dy_(0.0f, H);
        std::uniform_real_distribution<float> dv(-18.0f, 18.0f), da(-1.0f, 1.0f);
        for (int i = 0; i < n_samples; ++i) {
            float px = dx_(rng), py = dy_(rng), pvx = dv(rng), pvy = dv(rng);
            float ax = da(rng), ay = da(rng);
            X_sa->data.at(i * 6 + 0) = px;  X_sa->data.at(i * 6 + 1) = py;
            X_sa->data.at(i * 6 + 2) = pvx; X_sa->data.at(i * 6 + 3) = pvy;
            X_sa->data.at(i * 6 + 4) = ax;  X_sa->data.at(i * 6 + 5) = ay;

            float nvx = pvx, nvy = pvy, nx = px, ny = py;
            for (int k = 0; k < SUB; ++k) {
                nvx = (nvx + ax * ACC) * DRAG;
                nvy = (nvy + ay * ACC) * DRAG;
                nx += nvx; ny += nvy;
                if (nx < 0.0f) { nx = 0.0f; nvx = 0.0f; }
                if (nx > W)    { nx = W;    nvx = 0.0f; }
                if (ny < 0.0f) { ny = 0.0f; nvy = 0.0f; }
                if (ny > H)    { ny = H;    nvy = 0.0f; }
            }
            Y_next_s->data.at(i * 4 + 0) = nx;  Y_next_s->data.at(i * 4 + 1) = ny;
            Y_next_s->data.at(i * 4 + 2) = nvx; Y_next_s->data.at(i * 4 + 3) = nvy;
        }
    }

    float_vec extract_policy_features(const float_vec& st, int) const override {
        return {st.at(0) / W * 2.0f - 1.0f,
                st.at(1) / H * 2.0f - 1.0f,
                st.at(2) / 20.0f,
                st.at(3) / 20.0f,
                (gx - st.at(0)) / W * 2.0f,
                (gy - st.at(1)) / H * 2.0f};
    }

    float_vec decode_action(const float_vec& logits) const override {
        return {std::clamp(logits.at(0), -1.0f, 1.0f), std::clamp(logits.at(1), -1.0f, 1.0f)};
    }

    // 可微版动作（给行为梯度 dream 用）：tanh —— 平滑、饱和也不像 clamp 那样梯度直接为 0
    tensor_ptr decode_action_tensor(const tensor_ptr& logits) const override {
        return act_tanh(logits);
    }

    // ---- 势能式奖励（③）：Φ(s) = 距离势阱，每步由 taylor_agent 算 γΦ(s') − Φ(s) ----
    bool uses_potential() const override { return true; }
    float potential(const float_vec& st) const override {
        float d = dist_to_goal(st.at(0), st.at(1));
        float u = (d / REW_K) * (d / REW_K);
        return REW_A / (1.0f + u) + REW_B * (std::pow(1.0f + u, 0.25f) - 1.0f) + REW_D;
    }

    // 给行为梯度训练用的目标状态（x,y=goal；速度当 0）
    bool goal_state(float_vec& out) const override {
        out = {gx, gy, 0.0f, 0.0f};
        return true;
    }

    std::pair<float, bool> evaluate_dream_step(const float_vec& ns, const float_vec&, int step) const override {
        float px = ns.at(0), py = ns.at(1);
        // 梦里跑出场地（或预测成 NaN）→ 判死，防止递归推演数值爆炸
        if (!(px >= -1.0f && px <= W + 1.0f && py >= -1.0f && py <= H + 1.0f)) return {-10000.0f, true};
        float d = dist_to_goal(px, py);
        if (d < HIT_R) return {10000.0f, true};   // 到达奖励巨大
        float hs = 1.0f + static_cast<float>(step);
        return {-STEP_COST * hs * hs, false};     // 距离分改由势能差承担；这里只剩时间成本
    }

    void clamp_genome(float_vec& g) const override {
        int n = (int)g.size();
        for (int i = 0; i + 1 < n; ++i) g.at(i) = std::clamp(g.at(i), -3.0f, 3.0f);
        g.at(n - 1) = std::clamp(g.at(n - 1), 0.0f, 1.5f);
    }

    float_vec sample_prior_genome(std::mt19937& r) const override {
        float_vec g(genome_size(2, 6), 0.0f);
        std::normal_distribution<float> nd(0.0f, 0.5f);
        for (int i = 0; i + 1 < (int)g.size(); ++i) g.at(i) = nd(r);
        g.back() = 0.3f;
        return g;
    }

    // ---- 真实世界 ----
    float_vec current_state() const { return {x, y, vx, vy}; }

    bool step_real(float ax, float ay) {
        for (int k = 0; k < SUB; ++k) {
            vx = (vx + ax * ACC) * DRAG;
            vy = (vy + ay * ACC) * DRAG;
            x += vx; y += vy;
            if (x < 0.0f) { x = 0.0f; vx = 0.0f; }
            if (x > W)    { x = W;    vx = 0.0f; }
            if (y < 0.0f) { y = 0.0f; vy = 0.0f; }
            if (y > H)    { y = H;    vy = 0.0f; }
        }
        steps++;
        if (dist_to_goal(x, y) < HIT_R) {
            wins++;
            if (best_steps == 0 || steps < best_steps) best_steps = steps;
            steps = 0;
            new_goal();     // 目标点随机刷新到别处
            return true;
        }
        return false;
    }
};
