#pragma once
#include "micro_autograd.hpp"
#include "sandbox_env.hpp"
#include <deque>
#include <utility>

// ============================================================================
// taylor_agent —— 通用双脑
//
//   Phase 2 · latent JEPA:
//     encoder   : s      → z        (online, 有梯度)
//     EMA 影子  : s'     → z_target (EMA 拷贝, 无梯度)
//     predictor : [z|a]  → z'       (f1/f2/f3 + gate, latent 残差; 这里挂 LoRA)
//     readout   : z'     → ŝ        (投影回原始状态, 给沙盒 / reward 用)
//     VICReg    : variance hinge + off-diagonal covariance, 防 latent 塌缩
// ============================================================================
struct dream_individual {
    float_vec genes; // 最后1个基因固定为 f3_thrift (算力吝啬度)；布局见 sandbox_env.hpp
    float fitness = -1e9f;
    std::vector<float_vec> dream_states;
    float_vec dream_f3_wakes;
};

class taylor_agent {
public:
    // ---- 世界模型 ----
    int f2_hidden = 12, f3_hidden = 24, gate_hidden = 16;
    int latent_dim = 16, enc_hidden = 32;
    float vic_gamma = 1.0f, vic_var_w = 1.0f, vic_cov_w = 0.04f, ema_tau = 0.99f;
    float f2_out_scale = 2.5f;   // 解除 [-1, 1] 锁死
    bool  gate_lora    = true;   // 允许门控在分布外奇点自适应打开

    float input_scale = 0.15f, pretrain_lr = 0.02f, tax2 = 0.002f, tax3 = 0.015f;
    int pretrain_epochs = 12000;

    bool lora_enabled = true;
    bool ga_rl_enabled = true;   // E 键开关：关掉就只用当前冠军基因，不跑梦境评估/繁衍
    int lora_rank = 2, replay_cap = 64, lora_iters = 2;
    float lora_lr = 0.01f, lora_wd = 0.01f, lora_thresh = 0.12f;

    int pop_size = 24, elite_count = 4, fresh_blood = 4, dream_horizon = 48;
    float mut_std = 0.30f, rl_nudge_std = 0.06f;

    // 运行时状态监控 (供 UI/示波器读取)
    int generation = 1;
    int lora_updates = 0;
    bool lora_adapting_now = false;
    float last_f2_wake = 0.0f;
    float last_f3_wake = 0.0f;
    float last_pred_err = 0.0f;
    std::vector<dream_individual> population;

    struct jepa_out { tensor_ptr z_pred, s_hat, gates, z_enc; };

private:
    int s_dim = 0, a_dim = 0, gene_dim = 0;
    std::unique_ptr<lora_linear> enc1, enc2;   // encoder（只用 base）
    std::unique_ptr<lora_linear> readout;      // z → s
    // ── 分块 encoder（jepa.split_dim > 0 时启用）：前 split_dim 维 与 剩余维 各走各的 ──
    std::unique_ptr<lora_linear> enc1b, enc2b, readout_b;
    int split_dim = 0, latent_a = 0;
    std::unique_ptr<lora_linear> f1;
    std::unique_ptr<lora_linear> f2_1, f2_2;
    std::unique_ptr<lora_linear> f3_1, f3_2;
    std::unique_ptr<lora_linear> g_1, g_2;

    std::unique_ptr<adam_opt> base_opt;
    std::unique_ptr<adam_opt> lora_opt;

    // EMA target encoder 的影子权重（普通 float，不进计算图）
    std::vector<float> ema_w1, ema_b1, ema_w2, ema_b2;
    std::vector<float> ema_w1b, ema_b1b, ema_w2b, ema_b2b;   // block B (factorized)
    // 纯推理零堆分配工作缓冲（init 时一次性分配）
    mutable std::vector<float> buf_eh, buf_zin, buf_znorm;
    mutable std::vector<float> buf_f1, buf_f2h, buf_f2, buf_f3h, buf_f3, buf_gh, buf_lora;


    struct transition { float_vec sa; float_vec next_s; };
    std::deque<transition> replay_buf;
    std::vector<float_vec> anchor_sa, anchor_next;   // 出厂预训练锚点（只读）
    std::vector<float> read_w;                       // readout 逐维权重 1/var（均衡量纲）
    std::mt19937 rng{42};

public:
    void init(const toml_config& cfg, sandbox_env& env) {
        f2_hidden       = cfg.get_i("jepa.f2_hidden", 12);
        f3_hidden       = cfg.get_i("jepa.f3_hidden", 24);
        gate_hidden     = cfg.get_i("jepa.gate_hidden", 16);
        latent_dim      = cfg.get_i("jepa.latent_dim", 16);
        enc_hidden      = cfg.get_i("jepa.enc_hidden", 32);
        vic_gamma       = cfg.get_f("jepa.vic_gamma", 1.0f);
        vic_var_w       = cfg.get_f("jepa.vic_var_w", 1.0f);
        vic_cov_w       = cfg.get_f("jepa.vic_cov_w", 0.04f);
        ema_tau         = cfg.get_f("jepa.ema_tau", 0.99f);
        f2_out_scale    = cfg.get_f("jepa.f2_out_scale", 1.0f);
        const bool lr_anneal_cfg = cfg.get_b("jepa.lr_anneal", true);
        const bool read_w_cfg    = cfg.get_b("jepa.read_weighted", false);
        input_scale     = cfg.get_f("jepa.input_scale", 0.15f);
        pretrain_epochs = cfg.get_i("jepa.pretrain_epochs", 12000);
        pretrain_lr     = cfg.get_f("jepa.pretrain_lr", 0.02f);
        tax2            = cfg.get_f("jepa.tax2", 0.002f);
        tax3            = cfg.get_f("jepa.tax3", 0.015f);

        lora_enabled    = cfg.get_b("lora.enabled", true);
        lora_rank       = cfg.get_i("lora.rank", 2);
        lora_lr         = cfg.get_f("lora.lr", 0.01f);
        lora_wd         = cfg.get_f("lora.weight_decay", 0.01f);
        lora_thresh     = cfg.get_f("lora.err_threshold", 0.12f);
        replay_cap      = cfg.get_i("lora.replay_capacity", 64);
        lora_iters      = cfg.get_i("lora.update_iters", 2);
        gate_lora       = cfg.get_b("lora.gate_lora", false);

        pop_size        = cfg.get_i("ga_rl.pop_size", 24);
        elite_count     = cfg.get_i("ga_rl.elite_count", 4);
        fresh_blood     = cfg.get_i("ga_rl.fresh_blood", 4);
        dream_horizon   = cfg.get_i("ga_rl.dream_horizon", 48);
        mut_std         = cfg.get_f("ga_rl.mutation_std", 0.30f);
        rl_nudge_std    = cfg.get_f("ga_rl.rl_nudge_std", 0.06f);

        s_dim = env.state_dim();
        a_dim = env.action_dim();

        // 分块 encoder 开关：split_dim>0 时，前 split_dim 维与剩余维各用一个 encoder
        split_dim = cfg.get_i("jepa.split_dim", 0);
        if (split_dim <= 0 || split_dim >= s_dim) split_dim = 0;   // 维数不够就自动关
        latent_a = (split_dim > 0) ? (latent_dim / 2) : latent_dim;

        // ---- encoder / readout ----
        if (split_dim > 0) {
            int da = split_dim, db = s_dim - split_dim, lb = latent_dim - latent_a;
            enc1 = std::make_unique<lora_linear>(da, enc_hidden, 1);
            enc2 = std::make_unique<lora_linear>(enc_hidden, latent_a, 1);
            enc1b = std::make_unique<lora_linear>(db, enc_hidden, 1);
            enc2b = std::make_unique<lora_linear>(enc_hidden, lb, 1);
            readout = std::make_unique<lora_linear>(latent_a, da, 1);
            readout_b = std::make_unique<lora_linear>(lb, db, 1);
        } else {
            enc1 = std::make_unique<lora_linear>(s_dim, enc_hidden, 1);
            enc2 = std::make_unique<lora_linear>(enc_hidden, latent_dim, 1);
            readout = std::make_unique<lora_linear>(latent_dim, s_dim, 1);
        }

        // ---- predictor: [z | a] → latent ----
        int in_pred = latent_dim + a_dim;
        f1   = std::make_unique<lora_linear>(in_pred, latent_dim, lora_rank);
        f2_1 = std::make_unique<lora_linear>(in_pred, f2_hidden, lora_rank);
        f2_2 = std::make_unique<lora_linear>(f2_hidden, latent_dim, lora_rank);
        f3_1 = std::make_unique<lora_linear>(in_pred, f3_hidden, lora_rank + 1);
        f3_2 = std::make_unique<lora_linear>(f3_hidden, latent_dim, lora_rank + 1);
        g_1  = std::make_unique<lora_linear>(in_pred, gate_hidden, 1);
        g_2  = std::make_unique<lora_linear>(gate_hidden, 2, 1);

        tensor_list base_p, lora_p;
        enc1->collect_base(base_p); enc2->collect_base(base_p); readout->collect_base(base_p);
        if (split_dim > 0) { enc1b->collect_base(base_p); enc2b->collect_base(base_p); readout_b->collect_base(base_p); }
        f1->collect_base(base_p); f2_1->collect_base(base_p); f2_2->collect_base(base_p);
        f3_1->collect_base(base_p); f3_2->collect_base(base_p); g_1->collect_base(base_p); g_2->collect_base(base_p);

        f1->collect_lora(lora_p); f2_1->collect_lora(lora_p); f2_2->collect_lora(lora_p);
        f3_1->collect_lora(lora_p); f3_2->collect_lora(lora_p);
        if (gate_lora) { g_1->collect_lora(lora_p); g_2->collect_lora(lora_p); }

        base_opt = std::make_unique<adam_opt>(base_p, pretrain_lr);
        lora_opt = std::make_unique<adam_opt>(lora_p, lora_lr, lora_wd);

        // 1. 出厂预训练（latent JEPA）
        tensor_ptr X_sa, Y_next;
        env.generate_pretrain_data(300, X_sa, Y_next);

        // Anchor replay：留一小把出厂预训练样本，在线 LoRA 时混进来防遗忘
        anchor_sa.clear(); anchor_next.clear();
        {
            int n_anchor = std::min<int>(16, X_sa->rows);
            for (int k = 0; k < n_anchor; ++k) {
                float_vec a(X_sa->cols), b(Y_next->cols);
                for (int j = 0; j < X_sa->cols; ++j) a[j] = X_sa->data.at(k * X_sa->cols + j);
                for (int j = 0; j < Y_next->cols; ++j) b[j] = Y_next->data.at(k * Y_next->cols + j);
                anchor_sa.push_back(a); anchor_next.push_back(b);
            }
        }

        init_ema_from_enc();
        tensor::grad_enabled = true;
        auto s_init = slice_cols(X_sa, 0, s_dim);

        // 逐维标准化权重 1/var（从 target 统计）：x,y(0..20) 与 ray(0..1) 量纲差 20 倍，
        // 不加权的话 readout 的 MSE 会把 VICReg / latent 预测的梯度完全盖住。
        read_w.assign(s_dim, 1.0f);
        {
            const int n = Y_next->rows;
            std::vector<double> v(s_dim, 0.0);
            for (int d = 0; d < s_dim; ++d) {
                double m = 0.0;
                for (int i = 0; i < n; ++i) m += Y_next->data.at(i * s_dim + d);
                m /= n;
                for (int i = 0; i < n; ++i) { double c = Y_next->data.at(i * s_dim + d) - m; v[d] += c * c; }
                v[d] /= n;
                read_w[d] = (float)(1.0 / (v[d] + 1e-3));
            }
            float mw = 0.0f;
            for (float x : read_w) mw += x;
            mw /= s_dim;
            for (float& x : read_w) x /= mw;
        }

        for (int ep = 0; ep < pretrain_epochs; ++ep) {
            // 学习率线性退火 0.02 → 0.002（可用 jepa.lr_anneal 关）
            if (lr_anneal_cfg) base_opt->lr = pretrain_lr * (1.0f - 0.9f * (float)ep / (float)pretrain_epochs);
            auto o = forward_jepa(X_sa, false);
            auto z_tgt = ema_encode(Y_next);                                       // target encoder，无梯度
            auto l_lat  = mse_plain(o.z_pred, z_tgt);                              // 在 latent 里预测
            auto s_id   = decode(o.z_enc);
            auto l_read = read_w_cfg ? mse_weighted(o.s_hat, Y_next, read_w) : mse_plain(o.s_hat, Y_next);
            auto l_id   = read_w_cfg ? mse_weighted(s_id, s_init, read_w) : mse_plain(s_id, s_init);
            auto l_gate = gate_tax_loss(o.gates, tax2, tax3);
            auto l_vic  = vicreg_loss(o.z_enc, vic_gamma, vic_var_w, vic_cov_w);
            auto loss = add(add(l_lat, add(l_read, l_id)), add(l_gate, l_vic));
            base_opt->zero_grad();
            loss->backward();
            base_opt->step();
            ema_step(ema_tau);
        }


        // 2. 初始化策略基因种群
        population.resize(pop_size);
        for (int i = 0; i < pop_size; ++i) {
            population.at(i).genes = env.sample_prior_genome(rng);
            env.clamp_genome(population.at(i).genes);
        }
        gene_dim = static_cast<int>(population.at(0).genes.size());

        // 3. 一次性预分配零开销推理缓冲
        buf_eh.resize(enc_hidden);
        buf_zin.resize(latent_dim + a_dim);
        buf_znorm.resize(latent_dim + a_dim);
        buf_f1.resize(latent_dim);
        buf_f2h.resize(f2_hidden);
        buf_f2.resize(latent_dim);
        buf_f3h.resize(f3_hidden);
        buf_f3.resize(latent_dim);
        buf_gh.resize(gate_hidden);
        int max_rank = std::max(lora_rank + 1, 2);
        buf_lora.resize(max_rank);

    }

    // ---- encoder ----
    tensor_ptr encode(const tensor_ptr& s) {
        if (split_dim <= 0) return enc2->forward(act_relu(enc1->forward(s, false)), false);
        auto sA = slice_cols(s, 0, split_dim);
        auto sB = slice_cols(s, split_dim, s_dim - split_dim);
        auto zA = enc2->forward(act_relu(enc1->forward(sA, false)), false);
        auto zB = enc2b->forward(act_relu(enc1b->forward(sB, false)), false);
        return concat_cols(zA, zB);
    }

    // ---- decoder/readout ----
    tensor_ptr decode(const tensor_ptr& z) {
        if (split_dim <= 0) return readout->forward(z, false);
        auto zA = slice_cols(z, 0, latent_a);
        auto zB = slice_cols(z, latent_a, latent_dim - latent_a);
        return concat_cols(readout->forward(zA, false), readout_b->forward(zB, false));
    }

    // ---- EMA target encoder ----
    void init_ema_from_enc() {
        ema_w1 = enc1->W->data; ema_b1 = enc1->b->data;
        ema_w2 = enc2->W->data; ema_b2 = enc2->b->data;
        if (split_dim > 0) {
            ema_w1b = enc1b->W->data; ema_b1b = enc1b->b->data;
            ema_w2b = enc2b->W->data; ema_b2b = enc2b->b->data;
        }
    }
    void ema_step(float tau) {
        auto bl = [&](std::vector<float>& dst, const std::vector<float>& src) {
            for (size_t i = 0; i < dst.size(); ++i) dst[i] = tau * dst[i] + (1.0f - tau) * src[i];
        };
        bl(ema_w1, enc1->W->data); bl(ema_b1, enc1->b->data);
        bl(ema_w2, enc2->W->data); bl(ema_b2, enc2->b->data);
        if (split_dim > 0) {
            bl(ema_w1b, enc1b->W->data); bl(ema_b1b, enc1b->b->data);
            bl(ema_w2b, enc2b->W->data); bl(ema_b2b, enc2b->b->data);
        }
    }
    tensor_ptr ema_encode(const tensor_ptr& s) const {
        auto out = make_tensor(s->rows, latent_dim);
        auto run_block = [&](int in_off, int in_n,
                             const std::vector<float>& W1, const std::vector<float>& b1,
                             const std::vector<float>& W2, const std::vector<float>& b2,
                             int out_off, int out_n) {
            std::vector<float> h(enc_hidden);
            for (int i = 0; i < s->rows; ++i) {
                for (int k = 0; k < enc_hidden; ++k) {
                    float v = b1.at(k);
                    for (int j = 0; j < in_n; ++j) v += s->data.at(i * s_dim + in_off + j) * W1.at(j * enc_hidden + k);
                    h[k] = (v > 0.0f) ? v : 0.0f;
                }
                for (int l = 0; l < out_n; ++l) {
                    float v = b2.at(l);
                    for (int k = 0; k < enc_hidden; ++k) v += h[k] * W2.at(k * out_n + l);
                    out->data.at(i * latent_dim + out_off + l) = v;
                }
            }
        };
        if (split_dim <= 0) {
            run_block(0, s_dim, ema_w1, ema_b1, ema_w2, ema_b2, 0, latent_dim);
        } else {
            run_block(0, split_dim, ema_w1, ema_b1, ema_w2, ema_b2, 0, latent_a);
            run_block(split_dim, s_dim - split_dim, ema_w1b, ema_b1b, ema_w2b, ema_b2b,
                      latent_a, latent_dim - latent_a);
        }
        return out;
    }
    static void linear_fast(const lora_linear& L, const float* x, float* out,
                        bool use_lora, float* tmp) {
    int in_d = L.W->rows, out_d = L.W->cols, rk = L.A->cols;
    for (int j = 0; j < out_d; ++j) {
        float acc = L.b->data[j];
        for (int i = 0; i < in_d; ++i) acc += x[i] * L.W->data[i * out_d + j];
        out[j] = acc;
    }
    if (!use_lora) return;
    for (int r = 0; r < rk; ++r) {
        float acc = 0.0f;
        for (int i = 0; i < in_d; ++i) acc += x[i] * L.A->data[i * rk + r];
        tmp[r] = acc;
    }
    for (int j = 0; j < out_d; ++j)
        for (int r = 0; r < rk; ++r) out[j] += tmp[r] * L.B->data[r * out_d + j];
    }

    void predict_world_fast(const float* s, const float* a,
                            float* out_s, float* out_gates, bool use_lora) const {
        int in_pred = latent_dim + a_dim;
        float* tmp = buf_lora.data();

        // 1. encode + concat
        if (split_dim <= 0) {
            linear_fast(*enc1, s, buf_eh.data(), false, tmp);
            for (int i = 0; i < enc_hidden; ++i) buf_eh[i] = std::max(0.0f, buf_eh[i]);
            linear_fast(*enc2, buf_eh.data(), buf_zin.data(), false, tmp);
        } else {
            linear_fast(*enc1, s, buf_eh.data(), false, tmp);
            for (int i = 0; i < enc_hidden; ++i) buf_eh[i] = std::max(0.0f, buf_eh[i]);
            linear_fast(*enc2, buf_eh.data(), buf_zin.data(), false, tmp);
            linear_fast(*enc1b, s + split_dim, buf_eh.data(), false, tmp);
            for (int i = 0; i < enc_hidden; ++i) buf_eh[i] = std::max(0.0f, buf_eh[i]);
            linear_fast(*enc2b, buf_eh.data(), buf_zin.data() + latent_a, false, tmp);
        }
        for (int i = 0; i < a_dim; ++i) buf_zin[latent_dim + i] = a[i];
        for (int i = 0; i < in_pred; ++i) buf_znorm[i] = buf_zin[i] * input_scale;

        // 2. f1 / f2 / f3 / gate
        linear_fast(*f1, buf_zin.data(), buf_f1.data(), use_lora, tmp);

        linear_fast(*f2_1, buf_znorm.data(), buf_f2h.data(), use_lora, tmp);
        for (int i = 0; i < f2_hidden; ++i) buf_f2h[i] = std::tanh(buf_f2h[i]);
        linear_fast(*f2_2, buf_f2h.data(), buf_f2.data(), use_lora, tmp);
        for (int i = 0; i < latent_dim; ++i) buf_f2[i] = std::tanh(buf_f2[i]) * f2_out_scale;

        linear_fast(*f3_1, buf_znorm.data(), buf_f3h.data(), use_lora, tmp);
        for (int i = 0; i < f3_hidden; ++i) buf_f3h[i] = std::max(0.0f, buf_f3h[i]);
        linear_fast(*f3_2, buf_f3h.data(), buf_f3.data(), use_lora, tmp);

        bool gl = gate_lora && use_lora;
        linear_fast(*g_1, buf_znorm.data(), buf_gh.data(), gl, tmp);
        for (int i = 0; i < gate_hidden; ++i) buf_gh[i] = std::max(0.0f, buf_gh[i]);
        linear_fast(*g_2, buf_gh.data(), out_gates, gl, tmp);
        float g0 = 1.0f / (1.0f + std::exp(-std::clamp(out_gates[0], -60.0f, 60.0f)));
        float g1 = 1.0f / (1.0f + std::exp(-std::clamp(out_gates[1], -60.0f, 60.0f)));
        out_gates[0] = g0;
        out_gates[1] = g1;

        // 3. 残差合成 + readout（支持 out_s == s 原地覆盖）
        for (int i = 0; i < latent_dim; ++i)
            buf_zin[i] += buf_f1[i] + g0 * buf_f2[i] + g1 * buf_f3[i];
        if (split_dim <= 0) {
            linear_fast(*readout, buf_zin.data(), out_s, false, tmp);
        } else {
            linear_fast(*readout, buf_zin.data(), out_s, false, tmp);
            linear_fast(*readout_b, buf_zin.data() + latent_a, out_s + split_dim, false, tmp);
        }
    }




    // ---- 世界模型前向 ----
    jepa_out forward_jepa(const tensor_ptr& x_sa, bool use_lora) {
        auto s_cur = slice_cols(x_sa, 0, s_dim);
        auto a_cur = slice_cols(x_sa, s_dim, a_dim);
        auto z_enc = encode(s_cur);
        auto zin = concat_cols(z_enc, a_cur);
        auto z_norm = scale_tensor(zin, input_scale);

        auto out_f1 = f1->forward(zin, use_lora);
        auto out_f2 = scale_tensor(act_tanh(f2_2->forward(act_tanh(f2_1->forward(z_norm, use_lora)), use_lora)), f2_out_scale);
        auto out_f3 = f3_2->forward(act_relu(f3_1->forward(z_norm, use_lora)), use_lora);
        bool gl = gate_lora && use_lora;
        auto gates  = act_sigmoid(g_2->forward(act_relu(g_1->forward(z_norm, gl)), gl));

        auto dz = add(out_f1, add(gate_mul(gates, 0, out_f2), gate_mul(gates, 1, out_f3)));
        auto z_pred = add(z_enc, dz);
        auto s_hat = decode(z_pred);
        return {z_pred, s_hat, gates, z_enc};
    }

    std::pair<tensor_ptr, tensor_ptr> predict_world(const tensor_ptr& x_sa, bool use_lora) {
        auto o = forward_jepa(x_sa, use_lora);
        return {o.s_hat, o.gates};
    }

    // 梦境进化 + RL 精修，输出当前最优动作
    float_vec plan_action(const float_vec& cur_state, const sandbox_env& env) {
        tensor::grad_enabled = false;

        auto eval_ind = [&](dream_individual& ind) {
            float_vec st = cur_state;
            float total_rew = 0.0f;
            ind.dream_states.clear();
            ind.dream_f3_wakes.clear();

            for (int h = 0; h < dream_horizon; ++h) {
                float_vec feat = env.extract_policy_features(st, h);
                float_vec logits(a_dim, 0.0f);
                int f_sz = static_cast<int>(feat.size());
                for (int a = 0; a < a_dim; ++a) {
                    float sum = 0.0f;
                    for (int f = 0; f < f_sz; ++f) sum += ind.genes.at(a * (f_sz + 1) + f) * feat.at(f);
                    sum += ind.genes.at(a * (f_sz + 1) + f_sz);
                    logits.at(a) = sum;
                }
                float_vec act = env.decode_action(logits);

                float gt[2];
                predict_world_fast(st.data(), act.data(), st.data(), gt, lora_enabled);

                env.refresh_static(st);   // 静态事实（f0 切片）当场重查
                float f3_wake = gt[1];

                ind.dream_states.push_back(st);
                ind.dream_f3_wakes.push_back(f3_wake);

                auto [step_rew, dead] = env.evaluate_dream_step(st, act, h);
                total_rew += step_rew - ind.genes.back() * f3_wake * 0.25f;
                if (dead) break;
            }
            ind.fitness = total_rew;
        };

        if (!ga_rl_enabled) {
            // GA/RL 关：不繁衍、不做 RL；但梦境照样刷新冠军这一条（梦境线保持活的）
            eval_ind(population.at(0));
            float_vec feat0 = env.extract_policy_features(cur_state, 0);
            float_vec logits0(a_dim, 0.0f);
            int f_sz = static_cast<int>(feat0.size());
            for (int a = 0; a < a_dim; ++a) {
                float sum = 0.0f;
                for (int f = 0; f < f_sz; ++f) sum += population.at(0).genes.at(a * (f_sz + 1) + f) * feat0.at(f);
                sum += population.at(0).genes.at(a * (f_sz + 1) + f_sz);
                logits0.at(a) = sum;
            }
            return env.decode_action(logits0);
        }

        for (auto& ind : population) eval_ind(ind);
        std::sort(population.begin(), population.end(), [](const auto& a, const auto& b) { return a.fitness > b.fitness; });

        // 拉马克 RL 数值梯度微调冠军
        dream_individual cand = population.at(0);
        std::normal_distribution<float> nudge(0.0f, rl_nudge_std);
        for (int k = 0; k < gene_dim; ++k) cand.genes.at(k) += nudge(rng);
        env.clamp_genome(cand.genes);
        eval_ind(cand);
        if (cand.fitness > population.at(0).fitness) population.at(0) = cand;

        // 遗传算法繁衍下一代
        std::uniform_int_distribution<int> pick_elite(0, std::max(0, elite_count - 1));
        std::normal_distribution<float> mut(0.0f, mut_std);
        int keep_end = std::max(elite_count, pop_size - fresh_blood);
        for (int i = elite_count; i < keep_end; ++i) {
            int p1 = pick_elite(rng), p2 = pick_elite(rng);
            for (int k = 0; k < gene_dim; ++k)
                population.at(i).genes.at(k) = ((k % 2 == 0) ? population.at(p1).genes.at(k) : population.at(p2).genes.at(k)) + mut(rng);
            env.clamp_genome(population.at(i).genes);
        }
        for (int i = keep_end; i < pop_size; ++i) {
            population.at(i).genes = env.sample_prior_genome(rng);
            env.clamp_genome(population.at(i).genes);
        }
        generation++;

        // 返回冠军在真实当前状态下的决策
        float_vec feat0 = env.extract_policy_features(cur_state, 0);
        float_vec logits0(a_dim, 0.0f);
        int f_sz = static_cast<int>(feat0.size());
        for (int a = 0; a < a_dim; ++a) {
            float sum = 0.0f;
            for (int f = 0; f < f_sz; ++f) sum += population.at(0).genes.at(a * (f_sz + 1) + f) * feat0.at(f);
            sum += population.at(0).genes.at(a * (f_sz + 1) + f_sz);
            logits0.at(a) = sum;
        }
        return env.decode_action(logits0);
    }

    // 观测真实世界转移并执行惊讶度驱动的在线 LoRA 微调
    //   env：可选。传了之后会先 refresh_static 再比误差——
    //   把「静态事实」的跳变（如迷雾散开后的射线变长）从惊讶度里剔除，只量动力学误差。
    void observe_and_adapt(const float_vec& prev_s, const float_vec& act, const float_vec& real_next_s,
                           const sandbox_env* env = nullptr) {
        float_vec sa = prev_s;
        sa.insert(sa.end(), act.begin(), act.end());
        replay_buf.push_back({sa, real_next_s});
        if (static_cast<int>(replay_buf.size()) > replay_cap) replay_buf.pop_front();

        tensor::grad_enabled = false;
        float_vec pred_next(s_dim);
        float gt[2];
        predict_world_fast(prev_s.data(), act.data(), pred_next.data(), gt, lora_enabled);
        last_f2_wake = gt[0];
        last_f3_wake = gt[1];
        if (env) env->refresh_static(pred_next);

        float err = 0.0f;
        for (int i = 0; i < s_dim; ++i) err += std::abs(pred_next.at(i) - real_next_s.at(i));
        last_pred_err = err / static_cast<float>(s_dim);
        lora_adapting_now = false;

        if (lora_enabled && last_pred_err > lora_thresh && static_cast<int>(replay_buf.size()) >= 12) {
            tensor::grad_enabled = true;
            lora_adapting_now = true;
            int B_sz = static_cast<int>(replay_buf.size());
            int A_sz = static_cast<int>(anchor_sa.size());
            auto bx = make_tensor(B_sz + A_sz, s_dim + a_dim);
            auto by = make_tensor(B_sz + A_sz, s_dim);
            for (int i = 0; i < B_sz; ++i) {
                for (int j = 0; j < s_dim + a_dim; ++j) bx->data.at(i * (s_dim + a_dim) + j) = replay_buf.at(i).sa.at(j);
                for (int j = 0; j < s_dim; ++j)         by->data.at(i * s_dim + j) = replay_buf.at(i).next_s.at(j);
            }
            for (int k = 0; k < A_sz; ++k) {   // 锚点混进来防灾难性遗忘
                for (int j = 0; j < s_dim + a_dim; ++j) bx->data.at((B_sz + k) * (s_dim + a_dim) + j) = anchor_sa.at(k).at(j);
                for (int j = 0; j < s_dim; ++j)         by->data.at((B_sz + k) * s_dim + j) = anchor_next.at(k).at(j);
            }
            for (int it = 0; it < lora_iters; ++it) {
                auto o = forward_jepa(bx, true);
                auto z_tgt = ema_encode(by);
                auto l_lat  = mse_plain(o.z_pred, z_tgt);
                auto l_read = scale_tensor(mse_plain(o.s_hat, by), 0.2f);   // 在线 readout 权重压小
                auto l_gate = gate_tax_loss(o.gates, tax2, tax3);
                auto bloss = add(add(l_lat, l_read), l_gate);
                lora_opt->zero_grad();
                bloss->backward();
                lora_opt->step();
                base_opt->zero_grad();   // base 只被写梯度、不被 lora_opt 更新：用完清掉
                lora_updates++;
            }
        }
    }

    void reset_adaptation() {
        f1->reset_lora(); f2_1->reset_lora(); f2_2->reset_lora();
        f3_1->reset_lora(); f3_2->reset_lora();
        g_1->reset_lora();g_2->reset_lora();
        lora_opt->reset_state();
        replay_buf.clear();
        lora_updates = 0;
        generation = 1;
    }
};
