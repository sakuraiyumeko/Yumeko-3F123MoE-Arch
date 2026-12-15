#pragma once
#include "micro_autograd.hpp"
#include "sandbox_env.hpp"
#include <deque>
#include <utility>

// ============================================================================
// taylor_agent —— 通用双脑
//    世界模型: f1(线性惯性) + f2(有界受力) + f3(突变脉冲) + gate(门控) + 在线 LoRA
//    策略脑  : 梦境 GA + 冠军拉马克 RL
// 只认识 sandbox_env 这层接口，不认识任何具体沙盒。
// ============================================================================
struct dream_individual {
    float_vec genes; // 最后1个基因固定为 f3_thrift (算力吝啬度)；布局见 sandbox_env.hpp
    float fitness = -1e9f;
    std::vector<float_vec> dream_states;
    float_vec dream_f3_wakes;
};

class taylor_agent {
public:
    // 超参数 (从 TOML 加载)
    int f2_hidden = 12, f3_hidden = 24, gate_hidden = 16;
    float input_scale = 0.15f, pretrain_lr = 0.02f, tax2 = 0.002f, tax3 = 0.015f;
    int pretrain_epochs = 6000;

    bool lora_enabled = true;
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

private:
    int s_dim = 0, a_dim = 0, gene_dim = 0;
    std::unique_ptr<lora_linear> f1;
    std::unique_ptr<lora_linear> f2_1, f2_2;
    std::unique_ptr<lora_linear> f3_1, f3_2;
    std::unique_ptr<lora_linear> g_1, g_2;

    std::unique_ptr<adam_opt> base_opt;
    std::unique_ptr<adam_opt> lora_opt;

    struct transition { float_vec sa; float_vec next_s; };
    std::deque<transition> replay_buf;
    std::mt19937 rng{42};

public:
    void init(const toml_config& cfg, sandbox_env& env) {
        f2_hidden       = cfg.get_i("jepa.f2_hidden", 12);
        f3_hidden       = cfg.get_i("jepa.f3_hidden", 24);
        gate_hidden     = cfg.get_i("jepa.gate_hidden", 16);
        input_scale     = cfg.get_f("jepa.input_scale", 0.15f);
        pretrain_epochs = cfg.get_i("jepa.pretrain_epochs", 6000);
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

        pop_size        = cfg.get_i("ga_rl.pop_size", 24);
        elite_count     = cfg.get_i("ga_rl.elite_count", 4);
        fresh_blood     = cfg.get_i("ga_rl.fresh_blood", 4);
        dream_horizon   = cfg.get_i("ga_rl.dream_horizon", 48);
        mut_std         = cfg.get_f("ga_rl.mutation_std", 0.30f);
        rl_nudge_std    = cfg.get_f("ga_rl.rl_nudge_std", 0.06f);

        s_dim = env.state_dim();
        a_dim = env.action_dim();
        int in_dim = s_dim + a_dim;

        f1   = std::make_unique<lora_linear>(in_dim, s_dim, lora_rank);
        f2_1 = std::make_unique<lora_linear>(in_dim, f2_hidden, lora_rank);
        f2_2 = std::make_unique<lora_linear>(f2_hidden, s_dim, lora_rank);
        f3_1 = std::make_unique<lora_linear>(in_dim, f3_hidden, lora_rank + 1);
        f3_2 = std::make_unique<lora_linear>(f3_hidden, s_dim, lora_rank + 1);
        g_1  = std::make_unique<lora_linear>(in_dim, gate_hidden, 1);
        g_2  = std::make_unique<lora_linear>(gate_hidden, 2, 1);

        tensor_list base_p, lora_p;
        f1->collect_base(base_p); f2_1->collect_base(base_p); f2_2->collect_base(base_p);
        f3_1->collect_base(base_p); f3_2->collect_base(base_p); g_1->collect_base(base_p); g_2->collect_base(base_p);

        f1->collect_lora(lora_p); f2_1->collect_lora(lora_p); f2_2->collect_lora(lora_p);
        f3_1->collect_lora(lora_p); f3_2->collect_lora(lora_p);

        base_opt = std::make_unique<adam_opt>(base_p, pretrain_lr);
        lora_opt = std::make_unique<adam_opt>(lora_p, lora_lr, lora_wd);

        // 1. 出厂预训练 JEPA f1~f3 世界模型
        tensor_ptr X_sa, Y_next;
        env.generate_pretrain_data(300, X_sa, Y_next);
        tensor::grad_enabled = true;
        for (int ep = 0; ep < pretrain_epochs; ++ep) {
            auto [pred, gates] = predict_world(X_sa, false);
            auto loss = mse_gate_loss(pred, Y_next, gates, tax2, tax3);
            base_opt->zero_grad();
            loss->backward();
            base_opt->step();
        }

        // 2. 初始化策略基因种群
        population.resize(pop_size);
        for (int i = 0; i < pop_size; ++i) {
            population.at(i).genes = env.sample_prior_genome(rng);
            env.clamp_genome(population.at(i).genes);
        }
        gene_dim = static_cast<int>(population.at(0).genes.size());
    }

    std::pair<tensor_ptr, tensor_ptr> predict_world(const tensor_ptr& x_sa, bool use_lora) {
        auto x_norm = scale_tensor(x_sa, input_scale);
        auto out_f1 = f1->forward(x_sa, use_lora);
        auto out_f2 = act_tanh(f2_2->forward(act_tanh(f2_1->forward(x_norm, use_lora)), use_lora));
        auto out_f3 = f3_2->forward(act_relu(f3_1->forward(x_norm, use_lora)), use_lora);
        auto gates  = act_sigmoid(g_2->forward(act_relu(g_1->forward(x_norm, false)), false));

        auto st_cur = slice_cols(x_sa, 0, s_dim);
        auto dz = add(out_f1, add(gate_mul(gates, 0, out_f2), gate_mul(gates, 1, out_f3)));
        return {add(st_cur, dz), gates};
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

                auto in_t = make_tensor(1, s_dim + a_dim);
                for (int i = 0; i < s_dim; ++i) in_t->data.at(i) = st.at(i);
                for (int i = 0; i < a_dim; ++i) in_t->data.at(s_dim + i) = act.at(i);

                auto [nxt_t, gt_t] = predict_world(in_t, lora_enabled);
                for (int i = 0; i < s_dim; ++i) st.at(i) = nxt_t->data.at(i);
                env.refresh_static(st);   // 静态事实（f0 切片）当场重查
                float f3_wake = gt_t->data.at(1);

                ind.dream_states.push_back(st);
                ind.dream_f3_wakes.push_back(f3_wake);

                auto [step_rew, dead] = env.evaluate_dream_step(st, act, h);
                total_rew += step_rew - ind.genes.back() * f3_wake * 0.25f;
                if (dead) break;
            }
            ind.fitness = total_rew;
        };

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
    void observe_and_adapt(const float_vec& prev_s, const float_vec& act, const float_vec& real_next_s) {
        float_vec sa = prev_s;
        sa.insert(sa.end(), act.begin(), act.end());
        replay_buf.push_back({sa, real_next_s});
        if (static_cast<int>(replay_buf.size()) > replay_cap) replay_buf.pop_front();

        tensor::grad_enabled = false;
        auto chk_in = make_tensor(1, s_dim + a_dim);
        chk_in->data = sa;
        auto [chk_out, gt_out] = predict_world(chk_in, lora_enabled);
        last_f2_wake = gt_out->data.at(0);
        last_f3_wake = gt_out->data.at(1);

        float err = 0.0f;
        for (int i = 0; i < s_dim; ++i) err += std::abs(chk_out->data.at(i) - real_next_s.at(i));
        last_pred_err = err / static_cast<float>(s_dim);
        lora_adapting_now = false;

        if (lora_enabled && last_pred_err > lora_thresh && static_cast<int>(replay_buf.size()) >= 12) {
            tensor::grad_enabled = true;
            lora_adapting_now = true;
            int B_sz = static_cast<int>(replay_buf.size());
            auto bx = make_tensor(B_sz, s_dim + a_dim);
            auto by = make_tensor(B_sz, s_dim);
            for (int i = 0; i < B_sz; ++i) {
                for (int j = 0; j < s_dim + a_dim; ++j) bx->data.at(i * (s_dim + a_dim) + j) = replay_buf.at(i).sa.at(j);
                for (int j = 0; j < s_dim; ++j)         by->data.at(i * s_dim + j) = replay_buf.at(i).next_s.at(j);
            }
            for (int it = 0; it < lora_iters; ++it) {
                auto [bp, bg] = predict_world(bx, true);
                auto bloss = mse_gate_loss(bp, by, bg, tax2, tax3);
                lora_opt->zero_grad();
                bloss->backward();
                lora_opt->step();
                lora_updates++;
            }
        }
    }

    void reset_adaptation() {
        f1->reset_lora(); f2_1->reset_lora(); f2_2->reset_lora();
        f3_1->reset_lora(); f3_2->reset_lora();
        lora_opt->reset_state();
        replay_buf.clear();
        lora_updates = 0;
        generation = 1;
    }
};
