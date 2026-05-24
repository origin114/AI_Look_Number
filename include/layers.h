#ifndef LAYERS_H
#define LAYERS_H

#include <Eigen/Dense>
#include <vector>
#include <memory>
#include <fstream>

// 4D tensor: (batch, channel, height, width)
struct Tensor4D {
    int N, C, H, W;
    std::vector<Eigen::MatrixXf> data;  // size = N*C, each is HxW matrix

    Tensor4D() : N(0), C(0), H(0), W(0) {}
    Tensor4D(int n, int c, int h, int w);

    Eigen::MatrixXf& operator()(int n, int c);
    const Eigen::MatrixXf& operator()(int n, int c) const;
    void setZero();
};

// ==================== Layer base class ====================
class Layer {
public:
    virtual ~Layer() = default;
    virtual Tensor4D forward(const Tensor4D& input) = 0;
    virtual Tensor4D backward(const Tensor4D& grad_output) = 0;
    virtual void update(float lr) {}  // default: no params to update
    virtual void save(std::ofstream& file) {}  // default: no params to save
    virtual void load(std::ifstream& file) {}  // default: no params to load
};

// ==================== Convolution layer ====================
class ConvLayer : public Layer {
public:
    ConvLayer(int in_channels, int out_channels, int kernel_size);
    Tensor4D forward(const Tensor4D& input) override;
    Tensor4D backward(const Tensor4D& grad_output) override;
    void update(float lr) override;
    void save(std::ofstream& file) override;
    void load(std::ifstream& file) override;

private:
    int in_c_, out_c_, k_;
    std::vector<std::vector<Eigen::MatrixXf>> weights_;
    std::vector<float> bias_;
    std::vector<std::vector<Eigen::MatrixXf>> grad_weights_;
    std::vector<float> grad_bias_;
    Tensor4D input_cache_;

    void init_weights();
};

// ==================== Max pooling layer ====================
class MaxPoolLayer : public Layer {
public:
    MaxPoolLayer(int pool_size, int stride);
    Tensor4D forward(const Tensor4D& input) override;
    Tensor4D backward(const Tensor4D& grad_output) override;

private:
    int pool_size_, stride_;
    Tensor4D input_cache_;
    std::vector<std::vector<std::vector<std::pair<int,int>>>> masks_;
};

// ==================== Fully connected layer ====================
class FCLayer : public Layer {
public:
    FCLayer(int in_features, int out_features);
    Tensor4D forward(const Tensor4D& input) override;
    Tensor4D backward(const Tensor4D& grad_output) override;
    void update(float lr) override;
    void save(std::ofstream& file) override;
    void load(std::ifstream& file) override;

private:
    int in_f_, out_f_;
    Eigen::MatrixXf weights_;
    Eigen::VectorXf bias_;
    Eigen::MatrixXf grad_weights_;
    Eigen::VectorXf grad_bias_;
    Eigen::MatrixXf input_mat_cache_;
    int in_N_, in_C_, in_H_, in_W_;

    void init_weights();
};

// ==================== ReLU activation layer ====================
class ReLULayer : public Layer {
public:
    Tensor4D forward(const Tensor4D& input) override;
    Tensor4D backward(const Tensor4D& grad_output) override;

private:
    Tensor4D mask_;
};

// ==================== Softmax + CrossEntropy layer ====================
class SoftmaxCrossEntropyLayer : public Layer {
public:
    Tensor4D forward_with_labels(const Tensor4D& input, const std::vector<int>& labels);
    float get_loss() const { return loss_; }

    Tensor4D forward(const Tensor4D& input) override;
    Tensor4D backward(const Tensor4D& grad_output) override;

    std::vector<int> predict(const Tensor4D& input);
    std::vector<std::vector<float>> predict_probs(const Tensor4D& input);

private:
    Eigen::MatrixXf probs_;
    std::vector<int> labels_;
    float loss_;
    int N_, classes_;
};

#endif
