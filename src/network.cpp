#include "network.h"
#include <fstream>
#include <iostream>

CNN::CNN() {}

CNN::~CNN() {
    for (auto layer : layers_) {
        delete layer;
    }
}

void CNN::add_layer(Layer* layer) {
    layers_.push_back(layer);
}

float CNN::train_step(const Tensor4D& input, const std::vector<int>& labels, float lr) {
    // forward pass
    Tensor4D x = input;
    for (auto layer : layers_) {
        x = layer->forward(x);
    }

    // compute loss
    loss_layer_.forward_with_labels(x, labels);
    float loss = loss_layer_.get_loss();

    // backward pass
    Tensor4D grad = loss_layer_.backward(Tensor4D());
    for (int i = layers_.size() - 1; i >= 0; --i) {
        grad = layers_[i]->backward(grad);
    }

    // update parameters
    for (auto layer : layers_) {
        layer->update(lr);
    }

    return loss;
}

std::vector<int> CNN::predict(const Tensor4D& input) {
    Tensor4D x = input;
    for (auto layer : layers_) {
        x = layer->forward(x);
    }
    return loss_layer_.predict(x);
}

std::vector<std::vector<float>> CNN::predict_probs(const Tensor4D& input) {
    Tensor4D x = input;
    for (auto layer : layers_) {
        x = layer->forward(x);
    }
    return loss_layer_.predict_probs(x);
}

float CNN::evaluate(const MNISTDataset& dataset, int batch_size) {
    int correct = 0;
    int total = dataset.images.size();

    for (int i = 0; i < total; i += batch_size) {
        int end = std::min(i + batch_size, total);
        int N = end - i;

        Tensor4D input(N, 1, 28, 28);
        for (int j = 0; j < N; ++j) {
            input(j, 0) = dataset.images[i + j];
        }

        auto preds = predict(input);
        for (int j = 0; j < N; ++j) {
            if (preds[j] == dataset.labels[i + j]) {
                ++correct;
            }
        }
    }
    return static_cast<float>(correct) / total;
}

void CNN::save_weights(const std::string& path) {
    std::ofstream file(path, std::ios::binary);
    if (!file) {
        std::cerr << "Failed to open " << path << " for writing" << std::endl;
        return;
    }
    char magic[4] = {'C', 'N', 'N', 'W'};
    int version = 1;
    file.write(magic, 4);
    file.write(reinterpret_cast<char*>(&version), sizeof(version));
    for (auto layer : layers_) {
        layer->save(file);
    }
    std::cout << "Model saved to " << path << std::endl;
}

void CNN::load_weights(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        std::cerr << "Failed to open " << path << " for reading" << std::endl;
        return;
    }
    char magic[4];
    file.read(magic, 4);
    if (magic[0] != 'C' || magic[1] != 'N' || magic[2] != 'N' || magic[3] != 'W') {
        std::cerr << "Invalid model file format" << std::endl;
        return;
    }
    int version;
    file.read(reinterpret_cast<char*>(&version), sizeof(version));
    for (auto layer : layers_) {
        layer->load(file);
    }
    std::cout << "Model loaded from " << path << std::endl;
}
