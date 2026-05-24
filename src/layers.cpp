#include "layers.h"
#include <cmath>
#include <iostream>
#include <algorithm>

// ==================== Tensor4D ====================
Tensor4D::Tensor4D(int n, int c, int h, int w) : N(n), C(c), H(h), W(w) {
    data.resize(N * C);
    for (int i = 0; i < N * C; ++i) {
        data[i] = Eigen::MatrixXf::Zero(H, W);
    }
}

Eigen::MatrixXf& Tensor4D::operator()(int n, int c) {
    return data[n * C + c];
}

const Eigen::MatrixXf& Tensor4D::operator()(int n, int c) const {
    return data[n * C + c];
}

void Tensor4D::setZero() {
    for (auto& mat : data) {
        mat.setZero();
    }
}

// ==================== ConvLayer ====================
ConvLayer::ConvLayer(int in_channels, int out_channels, int kernel_size)
    : in_c_(in_channels), out_c_(out_channels), k_(kernel_size) {
    init_weights();
}

void ConvLayer::init_weights() {
    weights_.resize(out_c_, std::vector<Eigen::MatrixXf>(in_c_));
    grad_weights_.resize(out_c_, std::vector<Eigen::MatrixXf>(in_c_));
    bias_.resize(out_c_, 0.0f);
    grad_bias_.resize(out_c_, 0.0f);

    float scale = std::sqrt(2.0f / (in_c_ * k_ * k_));
    for (int oc = 0; oc < out_c_; ++oc) {
        for (int ic = 0; ic < in_c_; ++ic) {
            weights_[oc][ic] = Eigen::MatrixXf::Random(k_, k_) * scale;
            grad_weights_[oc][ic] = Eigen::MatrixXf::Zero(k_, k_);
        }
    }
}

Tensor4D ConvLayer::forward(const Tensor4D& input) {
    input_cache_ = input;
    int N = input.N;
    int H_out = input.H - k_ + 1;
    int W_out = input.W - k_ + 1;

    Tensor4D output(N, out_c_, H_out, W_out);
    output.setZero();

    for (int n = 0; n < N; ++n) {
        for (int oc = 0; oc < out_c_; ++oc) {
            for (int ic = 0; ic < in_c_; ++ic) {
                // conv2d between input(n,ic) and weights_[oc][ic]
                for (int i = 0; i < H_out; ++i) {
                    for (int j = 0; j < W_out; ++j) {
                        float sum = 0.0f;
                        for (int ki = 0; ki < k_; ++ki) {
                            for (int kj = 0; kj < k_; ++kj) {
                                sum += input(n, ic)(i + ki, j + kj) * weights_[oc][ic](ki, kj);
                            }
                        }
                        output(n, oc)(i, j) += sum;
                    }
                }
            }
            // add bias
            for (int i = 0; i < H_out; ++i) {
                for (int j = 0; j < W_out; ++j) {
                    output(n, oc)(i, j) += bias_[oc];
                }
            }
        }
    }
    return output;
}

Tensor4D ConvLayer::backward(const Tensor4D& grad_output) {
    int N = grad_output.N;
    int H_out = grad_output.H;
    int W_out = grad_output.W;

    Tensor4D grad_input(N, in_c_, input_cache_.H, input_cache_.W);
    grad_input.setZero();

    // clear gradients
    for (int oc = 0; oc < out_c_; ++oc) {
        for (int ic = 0; ic < in_c_; ++ic) {
            grad_weights_[oc][ic].setZero();
        }
        grad_bias_[oc] = 0.0f;
    }

    for (int n = 0; n < N; ++n) {
        for (int oc = 0; oc < out_c_; ++oc) {
            for (int i = 0; i < H_out; ++i) {
                for (int j = 0; j < W_out; ++j) {
                    float grad = grad_output(n, oc)(i, j);
                    grad_bias_[oc] += grad;

                    for (int ic = 0; ic < in_c_; ++ic) {
                        for (int ki = 0; ki < k_; ++ki) {
                            for (int kj = 0; kj < k_; ++kj) {
                                float in_val = input_cache_(n, ic)(i + ki, j + kj);
                                grad_weights_[oc][ic](ki, kj) += grad * in_val;
                                grad_input(n, ic)(i + ki, j + kj) += grad * weights_[oc][ic](ki, kj);
                            }
                        }
                    }
                }
            }
        }
    }
    return grad_input;
}

void ConvLayer::update(float lr) {
    for (int oc = 0; oc < out_c_; ++oc) {
        for (int ic = 0; ic < in_c_; ++ic) {
            weights_[oc][ic] -= lr * grad_weights_[oc][ic];
        }
        bias_[oc] -= lr * grad_bias_[oc];
    }
}

void ConvLayer::save(std::ofstream& file) {
    int type = 1;
    file.write(reinterpret_cast<char*>(&type), sizeof(type));
    file.write(reinterpret_cast<char*>(&out_c_), sizeof(out_c_));
    file.write(reinterpret_cast<char*>(&in_c_), sizeof(in_c_));
    file.write(reinterpret_cast<char*>(&k_), sizeof(k_));
    for (int oc = 0; oc < out_c_; ++oc) {
        for (int ic = 0; ic < in_c_; ++ic) {
            file.write(reinterpret_cast<char*>(weights_[oc][ic].data()), k_ * k_ * sizeof(float));
        }
    }
    file.write(reinterpret_cast<char*>(bias_.data()), out_c_ * sizeof(float));
}

void ConvLayer::load(std::ifstream& file) {
    int type;
    file.read(reinterpret_cast<char*>(&type), sizeof(type));
    int read_out_c, read_in_c, read_k;
    file.read(reinterpret_cast<char*>(&read_out_c), sizeof(read_out_c));
    file.read(reinterpret_cast<char*>(&read_in_c), sizeof(read_in_c));
    file.read(reinterpret_cast<char*>(&read_k), sizeof(read_k));
    for (int oc = 0; oc < out_c_; ++oc) {
        for (int ic = 0; ic < in_c_; ++ic) {
            file.read(reinterpret_cast<char*>(weights_[oc][ic].data()), k_ * k_ * sizeof(float));
        }
    }
    file.read(reinterpret_cast<char*>(bias_.data()), out_c_ * sizeof(float));
}

// ==================== MaxPoolLayer ====================
MaxPoolLayer::MaxPoolLayer(int pool_size, int stride)
    : pool_size_(pool_size), stride_(stride) {}

Tensor4D MaxPoolLayer::forward(const Tensor4D& input) {
    input_cache_ = input;
    int N = input.N;
    int H_out = (input.H - pool_size_) / stride_ + 1;
    int W_out = (input.W - pool_size_) / stride_ + 1;

    Tensor4D output(N, input.C, H_out, W_out);
    masks_.clear();
    masks_.resize(N, std::vector<std::vector<std::pair<int,int>>>(input.C));

    for (int n = 0; n < N; ++n) {
        for (int c = 0; c < input.C; ++c) {
            masks_[n][c].resize(H_out * W_out);
            int idx = 0;
            for (int i = 0; i < H_out; ++i) {
                for (int j = 0; j < W_out; ++j) {
                    float max_val = -1e30f;
                    int max_h = 0, max_w = 0;
                    for (int pi = 0; pi < pool_size_; ++pi) {
                        for (int pj = 0; pj < pool_size_; ++pj) {
                            int h = i * stride_ + pi;
                            int w = j * stride_ + pj;
                            float val = input(n, c)(h, w);
                            if (val > max_val) {
                                max_val = val;
                                max_h = h;
                                max_w = w;
                            }
                        }
                    }
                    output(n, c)(i, j) = max_val;
                    masks_[n][c][idx++] = {max_h, max_w};
                }
            }
        }
    }
    return output;
}

Tensor4D MaxPoolLayer::backward(const Tensor4D& grad_output) {
    int N = input_cache_.N;
    Tensor4D grad_input(N, input_cache_.C, input_cache_.H, input_cache_.W);
    grad_input.setZero();

    int H_out = grad_output.H;
    int W_out = grad_output.W;

    for (int n = 0; n < N; ++n) {
        for (int c = 0; c < input_cache_.C; ++c) {
            int idx = 0;
            for (int i = 0; i < H_out; ++i) {
                for (int j = 0; j < W_out; ++j) {
                    int mh = masks_[n][c][idx].first;
                    int mw = masks_[n][c][idx].second;
                    idx++;
                    grad_input(n, c)(mh, mw) += grad_output(n, c)(i, j);
                }
            }
        }
    }
    return grad_input;
}

// ==================== FCLayer ====================
FCLayer::FCLayer(int in_features, int out_features)
    : in_f_(in_features), out_f_(out_features) {
    init_weights();
}

void FCLayer::init_weights() {
    float scale = std::sqrt(2.0f / in_f_);
    weights_ = Eigen::MatrixXf::Random(out_f_, in_f_) * scale;
    bias_ = Eigen::VectorXf::Zero(out_f_);
    grad_weights_ = Eigen::MatrixXf::Zero(out_f_, in_f_);
    grad_bias_ = Eigen::VectorXf::Zero(out_f_);
}

Tensor4D FCLayer::forward(const Tensor4D& input) {
    int N = input.N;
    // cache original shape
    in_N_ = input.N;
    in_C_ = input.C;
    in_H_ = input.H;
    in_W_ = input.W;

    // flatten to N x in_f_ matrix
    input_mat_cache_.resize(N, in_f_);
    for (int n = 0; n < N; ++n) {
        int fidx = 0;
        for (int c = 0; c < input.C; ++c) {
            for (int i = 0; i < input.H; ++i) {
                for (int j = 0; j < input.W; ++j) {
                    input_mat_cache_(n, fidx++) = input(n, c)(i, j);
                }
            }
        }
    }

    Eigen::MatrixXf out = (input_mat_cache_ * weights_.transpose()).rowwise() + bias_.transpose();

    Tensor4D output(N, 1, 1, out_f_);
    for (int n = 0; n < N; ++n) {
        for (int i = 0; i < out_f_; ++i) {
            output(n, 0)(0, i) = out(n, i);
        }
    }
    return output;
}

Tensor4D FCLayer::backward(const Tensor4D& grad_output) {
    int N = grad_output.N;

    Eigen::MatrixXf grad_out(N, out_f_);
    for (int n = 0; n < N; ++n) {
        for (int i = 0; i < out_f_; ++i) {
            grad_out(n, i) = grad_output(n, 0)(0, i);
        }
    }

    grad_weights_ = grad_out.transpose() * input_mat_cache_;
    grad_bias_ = grad_out.colwise().sum().transpose();

    Eigen::MatrixXf grad_in = grad_out * weights_;

    // reshape back to original input shape
    Tensor4D grad_input(in_N_, in_C_, in_H_, in_W_);
    for (int n = 0; n < in_N_; ++n) {
        int fidx = 0;
        for (int c = 0; c < in_C_; ++c) {
            for (int i = 0; i < in_H_; ++i) {
                for (int j = 0; j < in_W_; ++j) {
                    grad_input(n, c)(i, j) = grad_in(n, fidx++);
                }
            }
        }
    }
    return grad_input;
}

void FCLayer::update(float lr) {
    weights_ -= lr * grad_weights_;
    bias_ -= lr * grad_bias_;
}

void FCLayer::save(std::ofstream& file) {
    int type = 2;
    file.write(reinterpret_cast<char*>(&type), sizeof(type));
    file.write(reinterpret_cast<char*>(&in_f_), sizeof(in_f_));
    file.write(reinterpret_cast<char*>(&out_f_), sizeof(out_f_));
    file.write(reinterpret_cast<char*>(weights_.data()), out_f_ * in_f_ * sizeof(float));
    file.write(reinterpret_cast<char*>(bias_.data()), out_f_ * sizeof(float));
}

void FCLayer::load(std::ifstream& file) {
    int type;
    file.read(reinterpret_cast<char*>(&type), sizeof(type));
    int read_in_f, read_out_f;
    file.read(reinterpret_cast<char*>(&read_in_f), sizeof(read_in_f));
    file.read(reinterpret_cast<char*>(&read_out_f), sizeof(read_out_f));
    file.read(reinterpret_cast<char*>(weights_.data()), out_f_ * in_f_ * sizeof(float));
    file.read(reinterpret_cast<char*>(bias_.data()), out_f_ * sizeof(float));
}

// ==================== ReLULayer ====================
Tensor4D ReLULayer::forward(const Tensor4D& input) {
    mask_ = input;
    Tensor4D output(input.N, input.C, input.H, input.W);
    for (int i = 0; i < (int)input.data.size(); ++i) {
        output.data[i] = input.data[i].cwiseMax(0.0f);
        mask_.data[i] = (input.data[i].array() > 0.0f).cast<float>();
    }
    return output;
}

Tensor4D ReLULayer::backward(const Tensor4D& grad_output) {
    Tensor4D grad_input(grad_output.N, grad_output.C, grad_output.H, grad_output.W);
    for (int i = 0; i < (int)grad_output.data.size(); ++i) {
        grad_input.data[i] = grad_output.data[i].cwiseProduct(mask_.data[i]);
    }
    return grad_input;
}

// ==================== SoftmaxCrossEntropyLayer ====================
Tensor4D SoftmaxCrossEntropyLayer::forward_with_labels(const Tensor4D& input,
                                                      const std::vector<int>& labels) {
    labels_ = labels;
    N_ = input.N;
    classes_ = input.W;  // assume flattened shape (N, 1, 1, classes)

    probs_.resize(N_, classes_);
    for (int n = 0; n < N_; ++n) {
        for (int i = 0; i < classes_; ++i) {
            probs_(n, i) = input(n, 0)(0, i);
        }
    }

    // softmax
    for (int n = 0; n < N_; ++n) {
        float max_val = probs_.row(n).maxCoeff();
        probs_.row(n) = (probs_.row(n).array() - max_val).exp();
        float sum = probs_.row(n).sum();
        probs_.row(n) /= sum;
    }

    // cross entropy loss
    loss_ = 0.0f;
    for (int n = 0; n < N_; ++n) {
        loss_ -= std::log(std::max(probs_(n, labels[n]), 1e-8f));
    }
    loss_ /= N_;

    Tensor4D output(N_, 1, 1, classes_);
    for (int n = 0; n < N_; ++n) {
        for (int i = 0; i < classes_; ++i) {
            output(n, 0)(0, i) = probs_(n, i);
        }
    }
    return output;
}

Tensor4D SoftmaxCrossEntropyLayer::forward(const Tensor4D& input) {
    // inference mode, no loss calculation
    N_ = input.N;
    classes_ = input.W;

    probs_.resize(N_, classes_);
    for (int n = 0; n < N_; ++n) {
        for (int i = 0; i < classes_; ++i) {
            probs_(n, i) = input(n, 0)(0, i);
        }
    }

    for (int n = 0; n < N_; ++n) {
        float max_val = probs_.row(n).maxCoeff();
        probs_.row(n) = (probs_.row(n).array() - max_val).exp();
        float sum = probs_.row(n).sum();
        probs_.row(n) /= sum;
    }

    Tensor4D output(N_, 1, 1, classes_);
    for (int n = 0; n < N_; ++n) {
        for (int i = 0; i < classes_; ++i) {
            output(n, 0)(0, i) = probs_(n, i);
        }
    }
    return output;
}

Tensor4D SoftmaxCrossEntropyLayer::backward(const Tensor4D& grad_output) {
    Tensor4D grad_input(N_, 1, 1, classes_);
    for (int n = 0; n < N_; ++n) {
        for (int i = 0; i < classes_; ++i) {
            float grad = probs_(n, i);
            if (i == labels_[n]) grad -= 1.0f;
            grad_input(n, 0)(0, i) = grad / N_;
        }
    }
    return grad_input;
}

std::vector<int> SoftmaxCrossEntropyLayer::predict(const Tensor4D& input) {
    // call forward to get probs
    forward(input);
    std::vector<int> preds;
    for (int n = 0; n < N_; ++n) {
        int pred;
        probs_.row(n).maxCoeff(&pred);
        preds.push_back(pred);
    }
    return preds;
}

std::vector<std::vector<float>> SoftmaxCrossEntropyLayer::predict_probs(const Tensor4D& input) {
    forward(input);
    std::vector<std::vector<float>> result;
    for (int n = 0; n < N_; ++n) {
        std::vector<float> probs;
        for (int i = 0; i < classes_; ++i) {
            probs.push_back(probs_(n, i));
        }
        result.push_back(probs);
    }
    return result;
}
