#ifndef NETWORK_H
#define NETWORK_H

#include "layers.h"
#include "mnist_loader.h"
#include <vector>
#include <memory>

class CNN {
public:
    CNN();
    ~CNN();

    void add_layer(Layer* layer);

    float train_step(const Tensor4D& input, const std::vector<int>& labels, float lr);

    std::vector<int> predict(const Tensor4D& input);
    std::vector<std::vector<float>> predict_probs(const Tensor4D& input);

    float evaluate(const MNISTDataset& dataset, int batch_size);

    void save_weights(const std::string& path);
    void load_weights(const std::string& path);

private:
    std::vector<Layer*> layers_;
    SoftmaxCrossEntropyLayer loss_layer_;
};

#endif
