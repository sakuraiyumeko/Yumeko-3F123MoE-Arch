#pragma once
#include "micro_autograd.hpp"
#include <algorithm>
#include <functional>
#include <random>
#include <vector>

// ============================================================================
// ga_rl.hpp —— 已退役的策略脑：GA + RL
//
//   它当初的位置是「每帧直接驱动行为」；后来发现：
//     · 这个位置本来不该是它（GA/RL 原本是想做「预训练模型的筛选器」）
//     · 每帧 24 × 48 步的梦境评估开销太大，承受不起
//   所以从核心里剥出来：代码留着，taylor_agent 不再调用。
//   （行为域现在是 taylor_agent 里的 f1-f2-f3 actor，用梯度训练。）
// ============================================================================

struct dream_individual {
    float_vec genes;                      // 线性策略基因（布局见 sandbox_env.hpp）
    float fitness = -1e9f;
    std::vector<float_vec> dream_states;  // 梦境轨迹（给显示用）
    float_vec dream_f3_wakes;             // 每步 f3 唤醒度
};

// 旧版 GA/RL 的一代完整流程：
//   评估全员 → 排序 → 冠军拉马克 RL 扰动 → 精英交叉 + 变异 → 注入新鲜血液
//   eval_fn(genes)   -> 适应度
//   sample_fn()      -> 新基因（新鲜血液）
//   clamp_fn(genes)  -> 约束到合法范围
inline void ga_rl_generation(std::vector<dream_individual>& population,
                             std::mt19937& rng,
                             const std::function<float(const float_vec&)>& eval_fn,
                             const std::function<float_vec()>& sample_fn,
                             const std::function<void(float_vec&)>& clamp_fn,
                             int elite_count, int fresh_blood,
                             float mut_std, float rl_nudge_std)
{
    for (auto& ind : population) ind.fitness = eval_fn(ind.genes);
    std::sort(population.begin(), population.end(),
              [](const dream_individual& a, const dream_individual& b) { return a.fitness > b.fitness; });

    // 拉马克 RL：冠军加高斯扰动，变好就留
    dream_individual cand = population.at(0);
    std::normal_distribution<float> nudge(0.0f, rl_nudge_std);
    for (size_t k = 0; k < cand.genes.size(); ++k) cand.genes.at(k) += nudge(rng);
    clamp_fn(cand.genes);
    cand.fitness = eval_fn(cand.genes);
    if (cand.fitness > population.at(0).fitness) population.at(0) = cand;

    const int pop_size = static_cast<int>(population.size());
    const int gene_dim = static_cast<int>(population.at(0).genes.size());
    std::uniform_int_distribution<int> pick_elite(0, std::max(0, elite_count - 1));
    std::normal_distribution<float> mut(0.0f, mut_std);
    const int keep_end = std::max(elite_count, pop_size - fresh_blood);
    for (int i = elite_count; i < keep_end; ++i) {
        int p1 = pick_elite(rng), p2 = pick_elite(rng);
        for (int k = 0; k < gene_dim; ++k)
            population.at(i).genes.at(k) =
                ((k % 2 == 0) ? population.at(p1).genes.at(k) : population.at(p2).genes.at(k)) + mut(rng);
        clamp_fn(population.at(i).genes);
    }
    for (int i = keep_end; i < pop_size; ++i) {
        population.at(i).genes = sample_fn();
        clamp_fn(population.at(i).genes);
    }
}
