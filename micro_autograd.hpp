#pragma once
#include <vector>
#include <array>
#include <cmath>
#include <memory>
#include <functional>
#include <random>
#include <algorithm>
#include <string>
#include <fstream>
#include <sstream>
#include <unordered_map>

// ============================================================================
// 1. 零依赖极简 TOML 配置读取器
// ============================================================================
struct toml_config {
    std::unordered_map<std::string, float> kv_num;
    std::unordered_map<std::string, bool> kv_bool;

    bool load(const std::string& path) {
        std::ifstream file(path);
        if (!file.is_open()) return false;
        std::string line, section;
        while (std::getline(file, line)) {
            auto comment_pos = line.find('#');
            if (comment_pos != std::string::npos) line = line.substr(0, comment_pos);
            auto trim = [](std::string s) {
                size_t a = s.find_first_not_of(" \t\r\n");
                if (a == std::string::npos) return std::string("");
                size_t b = s.find_last_not_of(" \t\r\n");
                return s.substr(a, b - a + 1);
            };
            line = trim(line);
            if (line.empty()) continue;
            if (line.front() == '[' && line.back() == ']') {
                section = trim(line.substr(1, line.size() - 2)) + ".";
                continue;
            }
            auto eq = line.find('=');
            if (eq != std::string::npos) {
                std::string k = section + trim(line.substr(0, eq));
                std::string v = trim(line.substr(eq + 1));
                if (v == "true" || v == "false") kv_bool[k] = (v == "true");
                else kv_num[k] = std::stof(v);
            }
        }
        return true;
    }

    float get_f(const std::string& k, float def) const {
        auto it = kv_num.find(k);
        return (it != kv_num.end()) ? it->second : def;
    }
    int get_i(const std::string& k, int def) const {
        return static_cast<int>(get_f(k, static_cast<float>(def)) + 0.5f);
    }
    bool get_b(const std::string& k, bool def) const {
        auto it = kv_bool.find(k);
        return (it != kv_bool.end()) ? it->second : def;
    }
};

// ============================================================================
// 2. 零泄漏、支持纯推理零开销开关的自动微分引擎
// ============================================================================
struct tensor {
    inline static bool grad_enabled = true;

    int rows, cols;
    std::vector<float> data, grad;
    std::vector<std::shared_ptr<tensor>> prev;
    std::function<void()> backward_fn;
    int visited_gen = 0;

    tensor(int r, int c, bool rand_init = false, float scale = 1.0f)
        : rows(r), cols(c), data(r * c, 0.0f), grad(r * c, 0.0f) {
        if (rand_init) {
            static std::mt19937 gen(42);
            std::normal_distribution<float> dist(0.0f, std::sqrt(2.0f / r) * scale);
            for (auto& v : data) v = dist(gen);
        }
    }

    void backward() {
        static int gen_id = 0;
        gen_id++;
        std::vector<tensor*> topo;
        topo.reserve(256);
        std::function<void(tensor*)> build = [&](tensor* v) {
            if (!v || v->visited_gen == gen_id) return;
            v->visited_gen = gen_id;
            for (auto& p : v->prev) build(p.get());
            topo.push_back(v);
        };
        build(this);
        std::fill(grad.begin(), grad.end(), 1.0f);
        for (auto it = topo.rbegin(); it != topo.rend(); ++it) {
            if ((*it)->backward_fn) (*it)->backward_fn();
        }
    }
};

using tensor_ptr  = std::shared_ptr<tensor>;
using tensor_list = std::vector<tensor_ptr>;
using float_vec   = std::vector<float>;

inline tensor_ptr make_tensor(int r, int c, bool rand_init = false, float scale = 1.0f) {
    return std::make_shared<tensor>(r, c, rand_init, scale);
}

// 断开计算图：只拷数据、不挂 prev（梯度到此为止）——给 readout 探针用
inline tensor_ptr detach(const tensor_ptr& A) {
    auto out = make_tensor(A->rows, A->cols);
    out->data = A->data;
    return out;
}

inline tensor_ptr scale_tensor(const tensor_ptr& A, float s) {
    auto out = make_tensor(A->rows, A->cols);
    tensor *pA = A.get(), *pO = out.get();
    for (size_t i = 0; i < pA->data.size(); ++i) pO->data.at(i) = pA->data.at(i) * s;
    if (tensor::grad_enabled) {
        out->prev = {A};
        out->backward_fn = [pA, pO, s]() {
            for (size_t i = 0; i < pA->data.size(); ++i) pA->grad.at(i) += pO->grad.at(i) * s;
        };
    }
    return out;
}

inline tensor_ptr slice_cols(const tensor_ptr& A, int col_start, int col_count) {
    auto out = make_tensor(A->rows, col_count);
    tensor *pA = A.get(), *pO = out.get();
    for (int i = 0; i < pA->rows; ++i)
        for (int j = 0; j < col_count; ++j)
            pO->data.at(i * col_count + j) = pA->data.at(i * pA->cols + col_start + j);
    if (tensor::grad_enabled) {
        out->prev = {A};
        out->backward_fn = [pA, pO, col_start, col_count]() {
            for (int i = 0; i < pA->rows; ++i)
                for (int j = 0; j < col_count; ++j)
                    pA->grad.at(i * pA->cols + col_start + j) += pO->grad.at(i * col_count + j);
        };
    }
    return out;
}

// 逐元素 clamp（可微：区间内直通、区间外梯度为 0）—— 给「可微动作解码」用
inline tensor_ptr clamp_tensor(const tensor_ptr& X, float lo, float hi) {
    auto out = make_tensor(X->rows, X->cols);
    tensor *pX = X.get(), *pO = out.get();
    for (size_t i = 0; i < pX->data.size(); ++i) pO->data.at(i) = std::clamp(pX->data.at(i), lo, hi);
    if (tensor::grad_enabled) {
        out->prev = {X};
        out->backward_fn = [pX, pO, lo, hi]() {
            for (size_t i = 0; i < pX->data.size(); ++i)
                if (pX->data.at(i) > lo && pX->data.at(i) < hi) pX->grad.at(i) += pO->grad.at(i);
        };
    }
    return out;
}

// 逐列缩放（每列乘不同系数）—— 给 latent_scale 归一化用
inline tensor_ptr scale_cols(const tensor_ptr& A, const std::vector<float>& s) {
    auto out = make_tensor(A->rows, A->cols);
    tensor *pA = A.get(), *pO = out.get();
    for (int i = 0; i < pA->rows; ++i)
        for (int j = 0; j < pA->cols; ++j)
            pO->data.at(i * pA->cols + j) = pA->data.at(i * pA->cols + j) * s.at(j);
    if (tensor::grad_enabled) {
        out->prev = {A};
        out->backward_fn = [pA, pO, s]() {
            for (int i = 0; i < pA->rows; ++i)
                for (int j = 0; j < pA->cols; ++j)
                    pA->grad.at(i * pA->cols + j) += pO->grad.at(i * pA->cols + j) * s.at(j);
        };
    }
    return out;
}

inline tensor_ptr matmul(const tensor_ptr& A, const tensor_ptr& B) {
    auto out = make_tensor(A->rows, B->cols);
    tensor *pA = A.get(), *pB = B.get(), *pO = out.get();
    for (int i = 0; i < pA->rows; ++i)
        for (int k = 0; k < pA->cols; ++k) {
            float aik = pA->data.at(i * pA->cols + k);
            for (int j = 0; j < pB->cols; ++j)
                pO->data.at(i * pB->cols + j) += aik * pB->data.at(k * pB->cols + j);
        }
    if (tensor::grad_enabled) {
        out->prev = {A, B};
        out->backward_fn = [pA, pB, pO]() {
            for (int i = 0; i < pA->rows; ++i)
                for (int k = 0; k < pA->cols; ++k) {
                    float aik = pA->data.at(i * pA->cols + k);
                    float grad_ik = 0.0f;
                    for (int j = 0; j < pB->cols; ++j) {
                        float g = pO->grad.at(i * pB->cols + j);
                        grad_ik += g * pB->data.at(k * pB->cols + j);
                        pB->grad.at(k * pB->cols + j) += aik * g;
                    }
                    pA->grad.at(i * pA->cols + k) += grad_ik;
                }
        };
    }
    return out;
}

inline tensor_ptr add_bias(const tensor_ptr& A, const tensor_ptr& b) {
    auto out = make_tensor(A->rows, A->cols);
    tensor *pA = A.get(), *pb = b.get(), *pO = out.get();
    for (int i = 0; i < pA->rows; ++i)
        for (int j = 0; j < pA->cols; ++j)
            pO->data.at(i * pA->cols + j) = pA->data.at(i * pA->cols + j) + pb->data.at(j);
    if (tensor::grad_enabled) {
        out->prev = {A, b};
        out->backward_fn = [pA, pb, pO]() {
            for (int i = 0; i < pA->rows; ++i)
                for (int j = 0; j < pA->cols; ++j) {
                    float g = pO->grad.at(i * pA->cols + j);
                    pA->grad.at(i * pA->cols + j) += g;
                    pb->grad.at(j) += g;
                }
        };
    }
    return out;
}

inline tensor_ptr add(const tensor_ptr& A, const tensor_ptr& B) {
    auto out = make_tensor(A->rows, A->cols);
    tensor *pA = A.get(), *pB = B.get(), *pO = out.get();
    for (size_t i = 0; i < pA->data.size(); ++i) pO->data.at(i) = pA->data.at(i) + pB->data.at(i);
    if (tensor::grad_enabled) {
        out->prev = {A, B};
        out->backward_fn = [pA, pB, pO]() {
            for (size_t i = 0; i < pA->data.size(); ++i) { pA->grad.at(i) += pO->grad.at(i); pB->grad.at(i) += pO->grad.at(i); }
        };
    }
    return out;
}

inline tensor_ptr gate_mul(const tensor_ptr& gate, int col, const tensor_ptr& X) {
    auto out = make_tensor(X->rows, X->cols);
    tensor *pg = gate.get(), *pX = X.get(), *pO = out.get();
    for (int i = 0; i < pX->rows; ++i) {
        float gv = pg->data.at(i * pg->cols + col);
        for (int j = 0; j < pX->cols; ++j) pO->data.at(i * pX->cols + j) = gv * pX->data.at(i * pX->cols + j);
    }
    if (tensor::grad_enabled) {
        out->prev = {gate, X};
        out->backward_fn = [pg, col, pX, pO]() {
            for (int i = 0; i < pX->rows; ++i) {
                float gv = pg->data.at(i * pg->cols + col);
                for (int j = 0; j < pX->cols; ++j) {
                    float og = pO->grad.at(i * pX->cols + j);
                    pg->grad.at(i * pg->cols + col) += og * pX->data.at(i * pX->cols + j);
                    pX->grad.at(i * pX->cols + j) += og * gv;
                }
            }
        };
    }
    return out;
}

inline tensor_ptr act_tanh(const tensor_ptr& X) {
    auto out = make_tensor(X->rows, X->cols);
    tensor *pX = X.get(), *pO = out.get();
    for (size_t i = 0; i < pX->data.size(); ++i) pO->data.at(i) = std::tanh(pX->data.at(i));
    if (tensor::grad_enabled) {
        out->prev = {X};
        out->backward_fn = [pX, pO]() {
            for (size_t i = 0; i < pX->data.size(); ++i) pX->grad.at(i) += pO->grad.at(i) * (1.0f - pO->data.at(i) * pO->data.at(i));
        };
    }
    return out;
}

inline tensor_ptr act_relu(const tensor_ptr& X) {
    auto out = make_tensor(X->rows, X->cols);
    tensor *pX = X.get(), *pO = out.get();
    for (size_t i = 0; i < pX->data.size(); ++i) pO->data.at(i) = std::max(0.0f, pX->data.at(i));
    if (tensor::grad_enabled) {
        out->prev = {X};
        out->backward_fn = [pX, pO]() {
            for (size_t i = 0; i < pX->data.size(); ++i) pX->grad.at(i) += (pX->data.at(i) > 0.0f) ? pO->grad.at(i) : 0.0f;
        };
    }
    return out;
}

inline tensor_ptr act_sigmoid(const tensor_ptr& X) {
    auto out = make_tensor(X->rows, X->cols);
    tensor *pX = X.get(), *pO = out.get();
    for (size_t i = 0; i < pX->data.size(); ++i) {
        float z = std::clamp(-pX->data.at(i), -60.0f, 60.0f);   // 防 exp 溢出成 inf
        pO->data.at(i) = 1.0f / (1.0f + std::exp(z));
    }
    if (tensor::grad_enabled) {
        out->prev = {X};
        out->backward_fn = [pX, pO]() {
            for (size_t i = 0; i < pX->data.size(); ++i) pX->grad.at(i) += pO->grad.at(i) * pO->data.at(i) * (1.0f - pO->data.at(i));
        };
    }
    return out;
}

inline tensor_ptr mse_gate_loss(const tensor_ptr& pred, const tensor_ptr& target, const tensor_ptr& gate, float tax2, float tax3) {
    auto loss = make_tensor(1, 1);
    loss->prev = {pred, gate};
    tensor *pp = pred.get(), *pt = target.get(), *pg = gate.get(), *pl = loss.get();
    float n = static_cast<float>(pp->data.size()), sum = 0.0f, tax_sum = 0.0f;
    for (size_t i = 0; i < pp->data.size(); ++i) { float d = pp->data.at(i) - pt->data.at(i); sum += d * d; }
    for (int i = 0; i < pg->rows; ++i) tax_sum += tax2 * pg->data.at(i * 2 + 0) + tax3 * pg->data.at(i * 2 + 1);
    pl->data.at(0) = sum / n + tax_sum / pg->rows;
    loss->backward_fn = [pp, pt, pg, pl, n, tax2, tax3]() {
        float g0 = pl->grad.at(0);
        for (size_t i = 0; i < pp->data.size(); ++i)
            pp->grad.at(i) += (2.0f * (pp->data.at(i) - pt->data.at(i)) / n) * g0;
        for (int i = 0; i < pg->rows; ++i) {
            pg->grad.at(i * 2 + 0) += (tax2 / pg->rows) * g0;
            pg->grad.at(i * 2 + 1) += (tax3 / pg->rows) * g0;
        }
    };
    return loss;
}

// ============================================================================
// 2b. Phase 2 — JEPA 需要的额外算子
// ============================================================================

// 列拼接: [A | B]  (rows 相同)
inline tensor_ptr concat_cols(const tensor_ptr& A, const tensor_ptr& B) {
    auto out = make_tensor(A->rows, A->cols + B->cols);
    tensor *pA = A.get(), *pB = B.get(), *pO = out.get();
    for (int i = 0; i < pA->rows; ++i) {
        for (int j = 0; j < pA->cols; ++j) pO->data.at(i * pO->cols + j) = pA->data.at(i * pA->cols + j);
        for (int j = 0; j < pB->cols; ++j) pO->data.at(i * pO->cols + pA->cols + j) = pB->data.at(i * pB->cols + j);
    }
    if (tensor::grad_enabled) {
        out->prev = {A, B};
        out->backward_fn = [pA, pB, pO]() {
            for (int i = 0; i < pA->rows; ++i) {
                for (int j = 0; j < pA->cols; ++j) pA->grad.at(i * pA->cols + j) += pO->grad.at(i * pO->cols + j);
                for (int j = 0; j < pB->cols; ++j) pB->grad.at(i * pB->cols + j) += pO->grad.at(i * pO->cols + pA->cols + j);
            }
        };
    }
    return out;
}

// 纯 MSE（无 gate）
inline tensor_ptr mse_plain(const tensor_ptr& pred, const tensor_ptr& target) {
    auto loss = make_tensor(1, 1);
    loss->prev = {pred};
    tensor *pp = pred.get(), *pt = target.get(), *pl = loss.get();
    const float n = (float)pp->data.size();
    float sum = 0.0f;
    for (size_t i = 0; i < pp->data.size(); ++i) { float d = pp->data.at(i) - pt->data.at(i); sum += d * d; }
    pl->data.at(0) = sum / n;
    loss->backward_fn = [pp, pt, pl, n]() {
        float g0 = pl->grad.at(0) * 2.0f / n;
        for (size_t i = 0; i < pp->data.size(); ++i) pp->grad.at(i) += (pp->data.at(i) - pt->data.at(i)) * g0;
    };
    return loss;
}

// 逐维加权的 MSE：loss = Σ w[col]·(pred−target)² / N
inline tensor_ptr mse_weighted(const tensor_ptr& pred, const tensor_ptr& target, const std::vector<float>& w) {
    auto loss = make_tensor(1, 1);
    loss->prev = {pred};
    tensor *pp = pred.get(), *pt = target.get(), *pl = loss.get();
    const int cols = pp->cols;
    const float n = (float)pp->data.size();
    float sum = 0.0f;
    for (size_t i = 0; i < pp->data.size(); ++i) {
        int j = (int)(i % cols);
        float d = pp->data.at(i) - pt->data.at(i);
        sum += w.at(j) * d * d;
    }
    pl->data.at(0) = sum / n;
    loss->backward_fn = [pp, pt, pl, n, cols, w]() {
        float g0 = pl->grad.at(0) * 2.0f / n;
        for (size_t i = 0; i < pp->data.size(); ++i) {
            int j = (int)(i % cols);
            pp->grad.at(i) += w.at(j) * (pp->data.at(i) - pt->data.at(i)) * g0;
        }
    };
    return loss;
}

// 门控算力税（只要税，不要 mse）
inline tensor_ptr gate_tax_loss(const tensor_ptr& gate, float tax2, float tax3) {
    auto loss = make_tensor(1, 1);
    loss->prev = {gate};
    tensor *pg = gate.get(), *pl = loss.get();
    const int rows = pg->rows;
    float tax_sum = 0.0f;
    for (int i = 0; i < rows; ++i) tax_sum += tax2 * pg->data.at(i * 2 + 0) + tax3 * pg->data.at(i * 2 + 1);
    pl->data.at(0) = tax_sum / rows;
    loss->backward_fn = [pg, pl, rows, tax2, tax3]() {
        float g0 = pl->grad.at(0);
        for (int i = 0; i < rows; ++i) {
            pg->grad.at(i * 2 + 0) += (tax2 / rows) * g0;
            pg->grad.at(i * 2 + 1) += (tax3 / rows) * g0;
        }
    };
    return loss;
}

// VICReg 的两项：variance hinge + off-diagonal covariance（手推 backward）
//   L = var_w * (1/d)·Σ_j max(0, γ − std_j)  +  cov_w * (1/d)·Σ_{a≠b} C_ab²
inline tensor_ptr vicreg_loss(const tensor_ptr& z, float gamma, float var_w, float cov_w, float eps = 1e-4f) {
    auto loss = make_tensor(1, 1);
    loss->prev = {z};
    tensor* pz = z.get();
    tensor* pl = loss.get();
    const int n = pz->rows, d = pz->cols;

    std::vector<float> mu(d, 0.0f);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < d; ++j) mu[j] += pz->data.at(i * d + j);
    for (int j = 0; j < d; ++j) mu[j] /= (float)n;

    std::vector<float> X(pz->data.size());
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < d; ++j) X[i * d + j] = pz->data.at(i * d + j) - mu[j];

    std::vector<float> sd(d, 0.0f);
    for (int j = 0; j < d; ++j) {
        float v = 0.0f;
        for (int i = 0; i < n; ++i) { float c = X[i * d + j]; v += c * c; }
        v /= (float)n;
        sd[j] = std::sqrt(v + eps);
    }

    float var_term = 0.0f;
    for (int j = 0; j < d; ++j) var_term += std::abs(gamma - sd[j]);   // 两侧：太小、太大都罚
    var_term /= (float)d;

    std::vector<float> C(d * d, 0.0f);
    for (int a = 0; a < d; ++a)
        for (int b = 0; b < d; ++b) {
            float s = 0.0f;
            for (int i = 0; i < n; ++i) s += X[i * d + a] * X[i * d + b];
            C[a * d + b] = s / (float)n;
        }

    float cov_term = 0.0f;
    for (int a = 0; a < d; ++a)
        for (int b = 0; b < d; ++b) if (a != b) cov_term += C[a * d + b] * C[a * d + b];
    cov_term /= (float)d;

    pl->data.at(0) = var_w * var_term + cov_w * cov_term;

    // ---- backward ----
    std::vector<float> gX(pz->data.size(), 0.0f);

    if (cov_w != 0.0f) {
        std::vector<float> M(d * d, 0.0f);            // ∂L/∂C（非对角）
        for (int a = 0; a < d; ++a)
            for (int b = 0; b < d; ++b) if (a != b) M[a * d + b] = cov_w * 2.0f * C[a * d + b] / (float)d;
        for (int i = 0; i < n; ++i)
            for (int a = 0; a < d; ++a) {
                float s = 0.0f;
                for (int b = 0; b < d; ++b) s += X[i * d + b] * M[a * d + b];
                gX[i * d + a] += 2.0f * s / (float)n;
            }
    }

    for (int j = 0; j < d; ++j) {
        // |γ − sd| 的梯度：sd < γ → 负（往上推）；sd > γ → 正（往下压）
        float coef = (sd[j] >= gamma ? 1.0f : -1.0f) * var_w / (float)d / ((float)n * sd[j]);
        for (int i = 0; i < n; ++i) gX[i * d + j] += coef * X[i * d + j];
    }

    // 中心化：每列减去列均值（梯度也要投影掉）
    for (int j = 0; j < d; ++j) {
        float m2 = 0.0f;
        for (int i = 0; i < n; ++i) m2 += gX[i * d + j];
        m2 /= (float)n;
        for (int i = 0; i < n; ++i) gX[i * d + j] -= m2;
    }

    loss->backward_fn = [pz, pl, gX]() {
        float g0 = pl->grad.at(0);
        for (size_t i = 0; i < gX.size(); ++i) pz->grad.at(i) += gX[i] * g0;
    };
    return loss;
}

// ============================================================================
// 3. LoRA 线性层 + Adam 优化器
// ============================================================================
struct lora_linear {
    tensor_ptr W, b, A, B;
    lora_linear(int in_f, int out_f, int rank = 2)
        : W(make_tensor(in_f, out_f, true)),
          b(make_tensor(1, out_f, false)),
          A(make_tensor(in_f, rank, true, 0.3f)),
          B(make_tensor(rank, out_f, false)) {}

    tensor_ptr forward(const tensor_ptr& x, bool use_lora) {
        auto base = add_bias(matmul(x, W), b);
        if (!use_lora) return base;
        return add(base, matmul(matmul(x, A), B));
    }
    void collect_base(tensor_list& p) { p.push_back(W); p.push_back(b); }
    void collect_lora(tensor_list& p) { p.push_back(A); p.push_back(B); }
    void reset_lora() {
        std::fill(B->data.begin(), B->data.end(), 0.0f);
        std::fill(A->grad.begin(), A->grad.end(), 0.0f);
        std::fill(B->grad.begin(), B->grad.end(), 0.0f);
    }
};

struct adam_opt {
    tensor_list params;
    std::vector<float_vec> m, v;
    float lr, weight_decay;
    int t = 0;
    adam_opt(tensor_list p, float learning_rate = 0.01f, float wd = 0.0f)
        : params(p), lr(learning_rate), weight_decay(wd) {
        for (auto& item : params) { m.emplace_back(item->data.size(), 0.0f); v.emplace_back(item->data.size(), 0.0f); }
    }
    void zero_grad() { for (auto& p : params) std::fill(p->grad.begin(), p->grad.end(), 0.0f); }
    void reset_state() {
        t = 0;
        for (auto& vec : m) std::fill(vec.begin(), vec.end(), 0.0f);
        for (auto& vec : v) std::fill(vec.begin(), vec.end(), 0.0f);
    }
    void step() {
        t++;
        for (size_t idx = 0; idx < params.size(); ++idx)
            for (size_t i = 0; i < params.at(idx)->data.size(); ++i) {
                float g = params.at(idx)->grad.at(i) + weight_decay * params.at(idx)->data.at(i);
                m.at(idx).at(i) = 0.9f * m.at(idx).at(i) + 0.1f * g;
                v.at(idx).at(i) = 0.999f * v.at(idx).at(i) + 0.001f * g * g;
                float mh = m.at(idx).at(i) / (1.0f - std::pow(0.9f, t));
                float vh = v.at(idx).at(i) / (1.0f - std::pow(0.999f, t));
                params.at(idx)->data.at(i) -= lr * mh / (std::sqrt(vh) + 1e-8f);
            }
    }
};
