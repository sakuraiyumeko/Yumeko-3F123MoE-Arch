#pragma once
#include "sandbox_env.hpp"

// ============================================================================
// grid_sandbox —— f0 外部数据库的试炼场（2D 网格迷宫）
//
//   f0    : std::vector<uint8_t> W×H  ——  agent 知道的静态地图
//           0 未知 / 1 空地 / 2 墙 / 3 目标。一个权重都不占。
//   truth : 世界真值（同一张表）—— 只给物理和奖励用，模型永远看不到它
//
//   状态 s = 6 : [x, y, 视线↑, 视线→, 视线↓, 视线←]
//       射线视觉 ray_vision = true : 后四位是从 f0 沿四个方向看出去的距离 / RAY_MAX
//                                    （0 = 旁边就是墙/未知）
//       射线视觉 ray_vision = false: 后四位退化成「相邻格是否阻塞」的 0/1
//       —— 两种模式状态维数都是 6，可以运行中随手切换
//
//   动作 a = 4 : one-hot  ↑(0) →(1) ↓(2) ←(3)
//   特征 F = 6 : [视线×4, dx_goal, dy_goal]
//   基因     = 4 × (6+1) + 1 = 29
//
//   写回：真实每走一步把周围 3×3 揭出来写进 f0；
//         射线视觉开着时，还沿四个方向「看穿走廊」把看到的格子也写回。
//   梦境：taylor_agent 每推完一步调 refresh_static()，用预测出来的 (x,y) 重查 f0
// ============================================================================
struct grid_sandbox : public sandbox_env {
    static constexpr int W = 21, H = 13;
    static constexpr uint8_t UNKNOWN = 0, FLOOR = 1, WALL = 2, GOAL = 3;
    static constexpr int FEAT = 6;
    static constexpr float RAY_MAX = 8.0f;
    static constexpr int DX[4] = {0, 1, 0, -1};
    static constexpr int DY[4] = {-1, 0, 1, 0};  // 0上 1右 2下 3左

    std::vector<uint8_t> truth, f0;
    std::vector<int> goal_dist;   // BFS 到目标的真实最短距离（建筑时预算）
    int ax = 1, ay = 1;
    int gx = 1, gy = 1;
    int steps = 0, wins = 0, best_steps = 0;
    bool ray_vision = true;
    std::mt19937 rng{2024};

    explicit grid_sandbox(bool ray_vision_on = true) : ray_vision(ray_vision_on) { build_world(); }

    // ---- 世界生成：DFS 完美迷宫 + 少量环路 ----
    void build_world() {
        truth.assign(W * H, WALL);
        std::mt19937 mrng(20240607u);

        const int cw = (W - 1) / 2, ch = (H - 1) / 2;   // 10 × 6 个格子
        std::vector<uint8_t> vis(cw * ch, 0);
        std::vector<std::pair<int, int>> stk;

        vis[0] = 1;
        truth[1 * W + 1] = FLOOR;
        stk.push_back({0, 0});

        while (!stk.empty()) {
            int x = stk.back().first, y = stk.back().second;
            int opts[4], n = 0;
            for (int d = 0; d < 4; ++d) {
                int nx = x + DX[d], ny = y + DY[d];
                if (nx < 0 || nx >= cw || ny < 0 || ny >= ch) continue;
                if (vis.at(ny * cw + nx)) continue;
                opts[n++] = d;
            }
            if (n == 0) { stk.pop_back(); continue; }
            int d = opts[mrng() % n];
            int nx = x + DX[d], ny = y + DY[d];
            vis[ny * cw + nx] = 1;
            truth[(2 * y + 1 + DY[d]) * W + (2 * x + 1 + DX[d])] = FLOOR;   // 两格之间的墙拆掉
            truth[(2 * ny + 1) * W + (2 * nx + 1)] = FLOOR;
            stk.push_back({nx, ny});
        }

        // 打掉 12 面内墙 → 有环路、有死胡同，但不是唯一的单行道
        int carved = 0;
        for (int tries = 0; tries < 400 && carved < 12; ++tries) {
            int x = 1 + (int)(mrng() % (W - 2));
            int y = 1 + (int)(mrng() % (H - 2));
            if (((x % 2 == 1) != (y % 2 == 1)) && truth.at(y * W + x) == WALL) {
                truth.at(y * W + x) = FLOOR;
                carved++;
            }
        }

        // 目标：从起点 BFS 最远的那一格
        std::vector<int> dist(W * H, -1);
        std::vector<int> q;
        dist[1 * W + 1] = 0;
        q.push_back(1 * W + 1);
        for (size_t head = 0; head < q.size(); ++head) {
            int idx = q[head];
            int x = idx % W, y = idx / W;
            for (int d = 0; d < 4; ++d) {
                int nx = x + DX[d], ny = y + DY[d];
                if (nx < 0 || nx >= W || ny < 0 || ny >= H) continue;
                int ni = ny * W + nx;
                if (truth.at(ni) == WALL || dist.at(ni) >= 0) continue;
                dist.at(ni) = dist.at(idx) + 1;
                q.push_back(ni);
            }
        }
        int best = 0, best_i = 1 * W + 1;
        for (int i = 0; i < W * H; ++i) if (dist.at(i) > best) { best = dist.at(i); best_i = i; }
        gx = best_i % W; gy = best_i / W;
        truth.at(best_i) = GOAL;

        // 从目标反向 BFS 一张全图距离表（形状用：曼哈顿距离在迷宫里是错的）
        goal_dist.assign(W * H, -1);
        goal_dist.at(best_i) = 0;
        {
            std::vector<int> qq;
            qq.push_back(best_i);
            for (size_t head = 0; head < qq.size(); ++head) {
                int idx = qq[head];
                int x = idx % W, y = idx / W;
                for (int d = 0; d < 4; ++d) {
                    int nx = x + DX[d], ny = y + DY[d];
                    if (nx < 0 || nx >= W || ny < 0 || ny >= H) continue;
                    int ni = ny * W + nx;
                    if (truth.at(ni) == WALL || goal_dist.at(ni) >= 0) continue;
                    goal_dist.at(ni) = goal_dist.at(idx) + 1;
                    qq.push_back(ni);
                }
            }
        }

        f0.assign(W * H, UNKNOWN);
        ax = 1; ay = 1; steps = 0;
        reveal(ax, ay);
        if (ray_vision) ray_reveal(ax, ay);
    }

    // ---- 查表 ----
    uint8_t at(const std::vector<uint8_t>& m, int x, int y) const {
        if (x < 0 || x >= W || y < 0 || y >= H) return WALL;
        return m.at(y * W + x);
    }

    // 四个方向的感官值（写入 out4）
    void fill_senses(const std::vector<uint8_t>& m, int x, int y, float* out4) const {
        for (int d = 0; d < 4; ++d) {
            if (ray_vision) {
                int cnt = 0;
                for (int s = 1; s <= (int)RAY_MAX; ++s) {
                    uint8_t c = at(m, x + DX[d] * s, y + DY[d] * s);
                    if (c == WALL || c == UNKNOWN) break;
                    cnt++;
                }
                out4[d] = cnt / RAY_MAX;
            } else {
                uint8_t c = at(m, x + DX[d], y + DY[d]);
                out4[d] = (c == WALL || c == UNKNOWN) ? 1.0f : 0.0f;
            }
        }
    }

    float_vec current_state() const {
        float_vec s(6, 0.0f);
        s.at(0) = (float)ax;
        s.at(1) = (float)ay;
        float sn[4];
        fill_senses(f0, ax, ay, sn);
        for (int d = 0; d < 4; ++d) s.at(2 + d) = sn[d];
        return s;
    }

    int explored_count() const {
        int n = 0;
        for (uint8_t c : f0) if (c != UNKNOWN) n++;
        return n;
    }

    // ---- sandbox_env ----
    int state_dim() const override  { return 6; }

    int action_dim() const override { return 4; }

    // 梦境里走完一步后：把坐标 round 回格子，然后重查 f0 的四个感官值
    void refresh_static(float_vec& state) const override {
        int x = (int)std::lround(state.at(0));
        int y = (int)std::lround(state.at(1));
        x = std::clamp(x, 0, W - 1);
        y = std::clamp(y, 0, H - 1);
        state.at(0) = (float)x;
        state.at(1) = (float)y;
        float sn[4];
        fill_senses(f0, x, y, sn);
        for (int d = 0; d < 4; ++d) state.at(2 + d) = sn[d];
    }

    void generate_pretrain_data(int n_samples, tensor_ptr& X_sa, tensor_ptr& Y_next_s) override {
        X_sa = make_tensor(n_samples, 6 + 4);
        Y_next_s = make_tensor(n_samples, 6);

        std::vector<int> cells;
        for (int i = 0; i < W * H; ++i)
            if (truth.at(i) == FLOOR || truth.at(i) == GOAL) cells.push_back(i);
        std::uniform_int_distribution<int> pick(0, (int)cells.size() - 1);
        std::uniform_int_distribution<int> pick_dir(0, 3);

        for (int i = 0; i < n_samples; ++i) {
            int idx = cells.at(pick(rng));
            int x = idx % W, y = idx / W;
            int d = pick_dir(rng);

            float sn[4];
            fill_senses(truth, x, y, sn);
            X_sa->data.at(i * 10 + 0) = (float)x;
            X_sa->data.at(i * 10 + 1) = (float)y;
            for (int k = 0; k < 4; ++k) X_sa->data.at(i * 10 + 2 + k) = sn[k];
            for (int k = 0; k < 4; ++k) X_sa->data.at(i * 10 + 6 + k) = (k == d) ? 1.0f : 0.0f;

            int nx = x, ny = y;
            if (at(truth, x + DX[d], y + DY[d]) != WALL) { nx += DX[d]; ny += DY[d]; }
            float sn2[4];
            fill_senses(truth, nx, ny, sn2);
            Y_next_s->data.at(i * 6 + 0) = (float)nx;
            Y_next_s->data.at(i * 6 + 1) = (float)ny;
            for (int k = 0; k < 4; ++k) Y_next_s->data.at(i * 6 + 2 + k) = sn2[k];
        }
    }

    float_vec extract_policy_features(const float_vec& st, int) const override {
        return {st.at(2), st.at(3), st.at(4), st.at(5),
                (gx - st.at(0)) / (float)W,
                (gy - st.at(1)) / (float)H};
    }

    float_vec decode_action(const float_vec& logits) const override {
        int best = 0;
        for (int i = 1; i < 4; ++i) if (logits.at(i) > logits.at(best)) best = i;
        float_vec a(4, 0.0f);
        a.at(best) = 1.0f;
        return a;
    }

    // ---- 势能式奖励：Φ(s) = −BFS 到目标的距离（越近越大），每步由 taylor_agent 算 γΦ(s')−Φ(s) ----
    bool uses_potential() const override { return true; }
    float potential(const float_vec& st) const override {
        int x = (int)std::lround(st.at(0));
        int y = (int)std::lround(st.at(1));
        if (x < 0 || x >= W || y < 0 || y >= H) return -1000.0f;
        int gd = goal_dist.at(y * W + x);
        if (gd < 0) return -1000.0f;
        return -(float)gd;
    }

    std::pair<float, bool> evaluate_dream_step(const float_vec& next_s, const float_vec&, int step) const override {
        int x = (int)std::lround(next_s.at(0));
        int y = (int)std::lround(next_s.at(1));
        if (x < 0 || x >= W || y < 0 || y >= H) return {-10000.0f, true};

        int gd = goal_dist.at(y * W + x);
        if (gd < 0) return {-10000.0f, true};    // 梦里踩进墙里了
        if (gd == 0) return {10000.0f, true};    // 到目标：巨大奖励

        float hs = 1.0f + (float)step;           // 距离分改由势能差承担；这里只剩时间成本
        return {-0.02f * hs * hs, false};
    }

    void clamp_genome(float_vec& g) const override {
        int n = (int)g.size();
        for (int i = 0; i + 1 < n; ++i) g.at(i) = std::clamp(g.at(i), -2.5f, 2.5f);
        g.at(n - 1) = std::clamp(g.at(n - 1), 0.0f, 1.5f);
    }

    float_vec sample_prior_genome(std::mt19937& r) const override {
        float_vec g(genome_size(4, FEAT), 0.0f);
        std::normal_distribution<float> nd(0.0f, 0.5f);
        for (int i = 0; i + 1 < (int)g.size(); ++i) g.at(i) = nd(r);
        g.back() = 0.3f;
        return g;
    }

    // ---- 真实世界（不是接口的一部分）----
    bool step_real(int d) {
        if (at(truth, ax + DX[d], ay + DY[d]) != WALL) { ax += DX[d]; ay += DY[d]; }
        steps++;
        reveal(ax, ay);
        if (ray_vision) ray_reveal(ax, ay);
        if (ax == gx && ay == gy) {
            wins++;
            if (best_steps == 0 || steps < best_steps) best_steps = steps;
            ax = 1; ay = 1; steps = 0;
            reveal(ax, ay);
            if (ray_vision) ray_reveal(ax, ay);
            return true;
        }
        return false;
    }

    void reveal(int cx, int cy) {
        for (int dy = -1; dy <= 1; ++dy)
            for (int dx = -1; dx <= 1; ++dx) {
                int x = cx + dx, y = cy + dy;
                if (x < 0 || x >= W || y < 0 || y >= H) continue;
                f0.at(y * W + x) = truth.at(y * W + x);
            }
    }

    // 射线视觉：沿四个方向一直看到墙，把看到的格子写回 f0
    void ray_reveal(int cx, int cy) {
        for (int d = 0; d < 4; ++d)
            for (int s = 1; s <= (int)RAY_MAX; ++s) {
                int x = cx + DX[d] * s, y = cy + DY[d] * s;
                uint8_t c = at(truth, x, y);
                f0.at(y * W + x) = c;
                if (c == WALL) break;
            }
    }

    void reset() {   // 清空 f0 知识 + 回起点
        f0.assign(W * H, UNKNOWN);
        ax = 1; ay = 1; steps = 0;
        reveal(ax, ay);
        if (ray_vision) ray_reveal(ax, ay);
    }
};
