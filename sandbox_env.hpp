#pragma once
#include "micro_autograd.hpp"
#include <random>
#include <utility>

// ============================================================================
// sandbox_env —— 沙盒 与 双脑之间唯一的契约
//
// 想接自己的沙盒？继承 sandbox_env、实现下面 7 个纯虚函数，把它交给
// taylor_agent::init(cfg, env)　就行。taylor_agent.hpp 里没有一行 flappy 的代码。
//
// ── 维度记号 ────────────────────────────────────────────────────────────────
//   s = state_dim()                          状态向量长度
//   a = action_dim()                         动作向量长度
//   F = extract_policy_features(...).size()  特征维数（由沙盒自己定）
//
// ── 策略基因布局（taylor_agent 严格按这个下标读你的 genes）──────────────────
//   基因总长度  genome_size(a, F) = a * (F + 1) + 1
//     genes[a * (F + 1) + f]    动作 a 对特征 f 的权重      (0 <= f < F)
//     genes[a * (F + 1) + F]    动作 a 的偏置
//     genes.back()              f3_thrift —— 算力吝啬度（乘在 f3 唤醒度上扣分）
//   sample_prior_genome() / clamp_genome() 由沙盒写，但必须遵守这个布局。
//   （注意：taylor_agent 会在每个 action 的特征段后【追加 latent_dim 维 z 的权重】来让策略
//     也能吃到 JEPA 的 latent——总长会扩成 a*(F+latent_dim+1)+1。沙盒仍按旧布局 a*(F+1)+1
//     写 sample/clamp 即可：taylor_agent 会 expand；clamp_genome 需能接受更长的向量
//     （flappy/dummy 已按长度自适应，grid/plane 本来就是通用循环）。）
//
// ── 调用时序（taylor_agent 每帧做的事）───────────────────────────────────────
//   init(cfg, env):
//       generate_pretrain_data(n, X, Y)  → 预训练 f1~f3 世界模型
//       sample_prior_genome() × pop_size → 初始策略种群
//
//   plan_action(state):
//       for 每个基因 × for h ∈ [0, dream_horizon):
//           feat   = extract_policy_features(state, h)
//           logits = 线性策略(该基因, feat)
//           act    = decode_action(logits)
//           next   = 世界模型(state, act)          ← 纯脑补，不问你
//           (rew, dead) = evaluate_dream_step(next, act, h)
//       然后 GA 繁衍 + 冠军 RL 微调，返回冠军对当前真实 state 的动作
//
//   observe_and_adapt(): 只拿真实转移做 LoRA 微调，不调用沙盒。
// ============================================================================
struct sandbox_env {
    virtual ~sandbox_env() = default;

    virtual int state_dim() const = 0;
    virtual int action_dim() const = 0;

    // 1. 出厂预训练样本。必须填满：
    //    X_sa     : n_samples × (s + a)   每行 = [state | action]
    //    Y_next_s : n_samples × s         每行 = 下一帧的 state
    virtual void generate_pretrain_data(int n_samples, tensor_ptr& X_sa, tensor_ptr& Y_next_s) = 0;

    // 2. 感知特征。step = 梦境内的步号（0 = 当前真实时刻）。
    //    只有需要按时间推算环境的沙盒才用它（flappy 要算 h 步之后管子的位置）；
    //    用不到就忽略。
    virtual float_vec extract_policy_features(const float_vec& state, int step) const = 0;

    // 3. 动作解码：a 维 logits → a 维动作。
    virtual float_vec decode_action(const float_vec& policy_logits) const = 0;

    // 4. 梦境单步评价：给定刚推演出的 next_state 和这一步的 action，
    //    返回 {本步奖励, 是否终止}。终止 = 这个基因的梦到此为止。
    virtual std::pair<float, bool> evaluate_dream_step(const float_vec& next_state,
                                                       const float_vec& action,
                                                       int step) const = 0;

    // 4b.（可选钩子）state 里有些位是「静态事实」——比如迷宫墙垣，从 f0 数据库按坐标查出来的。
    //     梦境每推演一步、真实每走一步之后，taylor_agent 都会调它；
    //     在这里用 state 里的坐标把那些位重新查一遍（当场查表，零幻觉）。
    //     默认什么都不做 —— 没有静态事实的沙盒（比如 flappy）不用管。
    virtual void refresh_static(float_vec& state) const {}

    // 4c.（可选）势能式奖励：覆写 uses_potential() 返回 true 并提供 Φ(s)。
    //     这时每步奖励 = γ·Φ(s') − Φ(s)（taylor_agent 在 dream 循环里算），
    //     原地的净收益 ≈ 0 → 不会“蹲在目标旁边刷分”。
    //     evaluate_dream_step() 在那时只需返回「时间成本 / 终局奖励」。
    virtual bool uses_potential() const { return false; }
    virtual float potential(const float_vec& state) const { return 0.0f; }

    // 5. 策略基因：先验采样 / 边界约束。布局见文件头。
    virtual float_vec sample_prior_genome(std::mt19937& rng) const = 0;
    virtual void clamp_genome(float_vec& genes) const = 0;

    // 布局助手：给定 a 和 F，返回一个合法的基因总长度
    static int genome_size(int action_dim, int feature_dim) {
        return action_dim * (feature_dim + 1) + 1;
    }
};
