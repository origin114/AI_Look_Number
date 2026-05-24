#include "mnist_loader.h"
#include "layers.h"
#include "network.h"
#include "image_utils.h"
#include <iostream>
#include <vector>
#include <string>
#include <random>
#include <algorithm>

CNN* build_model() {
    CNN* net = new CNN();
    net->add_layer(new ConvLayer(1, 8, 3));
    net->add_layer(new ReLULayer());
    net->add_layer(new MaxPoolLayer(2, 2));
    net->add_layer(new ConvLayer(8, 16, 3));
    net->add_layer(new ReLULayer());
    net->add_layer(new MaxPoolLayer(2, 2));
    net->add_layer(new FCLayer(5 * 5 * 16, 128));
    net->add_layer(new ReLULayer());
    net->add_layer(new FCLayer(128, 10));
    return net;
}

static Eigen::MatrixXf random_shift(const Eigen::MatrixXf& img, int dy, int dx) {
    Eigen::MatrixXf shifted = Eigen::MatrixXf::Zero(28, 28);
    for (int y = 0; y < 28; ++y) {
        for (int x = 0; x < 28; ++x) {
            int src_y = y - dy;
            int src_x = x - dx;
            if (src_y >= 0 && src_y < 28 && src_x >= 0 && src_x < 28) {
                shifted(y, x) = img(src_y, src_x);
            }
        }
    }
    return shifted;
}

static Eigen::MatrixXf rotate_image(const Eigen::MatrixXf& img, float angle_deg) {
    float angle_rad = angle_deg * 3.14159265f / 180.0f;
    float cos_a = std::cos(angle_rad);
    float sin_a = std::sin(angle_rad);
    float cx = 13.5f, cy = 13.5f; // center of 28x28

    Eigen::MatrixXf result = Eigen::MatrixXf::Zero(28, 28);
    for (int y = 0; y < 28; ++y) {
        for (int x = 0; x < 28; ++x) {
            float src_x = cos_a * (x - cx) + sin_a * (y - cy) + cx;
            float src_y = -sin_a * (x - cx) + cos_a * (y - cy) + cy;

            int x0 = (int)std::floor(src_x);
            int y0 = (int)std::floor(src_y);
            int x1 = x0 + 1, y1 = y0 + 1;

            if (x0 < 0 || x1 >= 28 || y0 < 0 || y1 >= 28) continue;

            float dx = src_x - x0;
            float dy = src_y - y0;

            result(y, x) = img(y0, x0) * (1.0f - dx) * (1.0f - dy)
                         + img(y0, x1) * dx * (1.0f - dy)
                         + img(y1, x0) * (1.0f - dx) * dy
                         + img(y1, x1) * dx * dy;
        }
    }
    return result;
}

int train_mode(const std::string& data_dir) {
    std::cout << "Loading MNIST dataset..." << std::endl;
    auto train_data = MNISTLoader::load(data_dir + "train-images-idx3-ubyte",
                                         data_dir + "train-labels-idx1-ubyte");
    auto test_data = MNISTLoader::load(data_dir + "t10k-images-idx3-ubyte",
                                       data_dir + "t10k-labels-idx1-ubyte");

    if (train_data.images.empty() || test_data.images.empty()) {
        std::cerr << "Failed to load MNIST data!" << std::endl;
        return 1;
    }

    std::cout << "Train: " << train_data.images.size() << std::endl;
    std::cout << "Test: " << test_data.images.size() << std::endl;

    CNN* net = build_model();

    int epochs = 5;
    int batch_size = 64;
    float lr = 0.01f;

    int num_batches = (train_data.images.size() + batch_size - 1) / batch_size;

    std::random_device rd;
    std::mt19937 g(rd());
    std::uniform_int_distribution<int> shift_dist(-2, 2);

    for (int epoch = 0; epoch < epochs; ++epoch) {
        float total_loss = 0.0f;

        std::vector<int> indices(train_data.images.size());
        for (int i = 0; i < (int)indices.size(); ++i) indices[i] = i;
        std::shuffle(indices.begin(), indices.end(), g);

        for (int b = 0; b < num_batches; ++b) {
            int start = b * batch_size;
            int end = std::min(start + batch_size, (int)train_data.images.size());
            int N = end - start;

            Tensor4D input = Tensor4D(N, 1, 28, 28);
            std::vector<int> labels(N);
            for (int i = 0; i < N; ++i) {
                Eigen::MatrixXf img = train_data.images[indices[start + i]];
                // light shift augmentation
                int dy = shift_dist(g);
                int dx = shift_dist(g);
                if (dy != 0 || dx != 0) {
                    img = random_shift(img, dy, dx);
                }
                input(i, 0) = img;
                labels[i] = train_data.labels[indices[start + i]];
            }

            float loss = net->train_step(input, labels, lr);
            total_loss += loss;

            if (b % 100 == 0) {
                std::cout << "Epoch " << epoch + 1 << "/" << epochs
                          << " Batch " << b << "/" << num_batches
                          << " Loss: " << loss << std::endl;
            }
        }

        float avg_loss = total_loss / num_batches;
        float train_acc = net->evaluate(train_data, batch_size);
        float test_acc = net->evaluate(test_data, batch_size);

        std::cout << "=== Epoch " << epoch + 1 << " ===" << std::endl;
        std::cout << "Avg Loss: " << avg_loss << std::endl;
        std::cout << "Train Acc: " << train_acc * 100 << "%" << std::endl;
        std::cout << "Test Acc: " << test_acc * 100 << "%" << std::endl;
    }

    // Debug: test first 10 MNIST test images BEFORE saving
    std::cout << "=== Pre-save predict test ===" << std::endl;
    int pre_correct = 0;
    for (int i = 0; i < 10; ++i) {
        Tensor4D t(1, 1, 28, 28);
        t(0, 0) = test_data.images[i];
        auto p = net->predict(t);
        bool ok = (p[0] == test_data.labels[i]);
        if (ok) ++pre_correct;
        std::cout << "img=" << i << " label=" << test_data.labels[i] << " pred=" << p[0] << (ok ? " OK" : " WRONG") << std::endl;
    }
    std::cout << "Pre-save correct: " << pre_correct << "/10" << std::endl;

    net->save_weights("model.bin");
    std::cout << "Training complete. Model saved to model.bin" << std::endl;

    // Debug: reload and test again
    std::cout << "=== Post-load predict test ===" << std::endl;
    CNN* net2 = build_model();
    net2->load_weights("model.bin");
    int post_correct = 0;
    for (int i = 0; i < 10; ++i) {
        Tensor4D t(1, 1, 28, 28);
        t(0, 0) = test_data.images[i];
        auto p = net2->predict(t);
        bool ok = (p[0] == test_data.labels[i]);
        if (ok) ++post_correct;
        std::cout << "img=" << i << " label=" << test_data.labels[i] << " pred=" << p[0] << (ok ? " OK" : " WRONG") << std::endl;
    }
    std::cout << "Post-load correct: " << post_correct << "/10" << std::endl;
    delete net2;

    delete net;
    return 0;
}

void print_img_ascii(const Eigen::MatrixXf& img) {
    std::cout << "----- Input image (28x28) -----" << std::endl;
    for (int y = 0; y < 28; ++y) {
        for (int x = 0; x < 28; ++x) {
            float v = img(y, x);
            if (v > 0.8f) std::cout << "@@";
            else if (v > 0.5f) std::cout << "++";
            else if (v > 0.2f) std::cout << "..";
            else std::cout << "  ";
        }
        std::cout << std::endl;
    }
    std::cout << "-------------------------------" << std::endl;
}

int predict_mode(const std::string& image_path) {
    CNN* net = build_model();
    net->load_weights("model.bin");

    Eigen::MatrixXf img = read_bmp_gray28(image_path);

    Tensor4D input(1, 1, 28, 28);
    input(0, 0) = img;

    print_img_ascii(img);

    auto preds = net->predict(input);
    auto probs = net->predict_probs(input);

    std::cout << "Probabilities:" << std::endl;
    for (int i = 0; i < 10; ++i) {
        std::cout << "  " << i << ": " << probs[0][i] * 100.0f << "%" << std::endl;
    }
    std::cout << "Predicted digit: " << preds[0] << std::endl;

    delete net;
    std::cout << "Press Enter to exit..." << std::endl;
    std::cin.get();
    return 0;
}

int test_mnist_mode(const std::string& data_dir) {
    std::cout << "Loading MNIST test data..." << std::endl;
    auto test_data = MNISTLoader::load(data_dir + "t10k-images-idx3-ubyte",
                                        data_dir + "t10k-labels-idx1-ubyte");
    if (test_data.images.empty()) {
        std::cerr << "Failed to load MNIST test data!" << std::endl;
        return 1;
    }

    CNN* net = build_model();
    net->load_weights("model.bin");

    std::cout << "Testing first 20 MNIST images:" << std::endl;
    int correct = 0;
    for (int i = 0; i < 20; ++i) {
        Tensor4D input(1, 1, 28, 28);
        input(0, 0) = test_data.images[i];
        auto preds = net->predict(input);
        auto probs = net->predict_probs(input);
        bool ok = (preds[0] == test_data.labels[i]);
        if (ok) ++correct;
        std::cout << "Image " << i << ": label=" << test_data.labels[i]
                  << ", pred=" << preds[0]
                  << (ok ? " [OK]" : " [WRONG]")
                  << ", top_prob=" << probs[0][preds[0]] * 100.0f << "%" << std::endl;
    }
    std::cout << "Correct: " << correct << "/20" << std::endl;

    delete net;
    std::cout << "Press Enter to exit..." << std::endl;
    std::cin.get();
    return 0;
}

int main(int argc, char* argv[]) {
    if (argc >= 3 && std::strcmp(argv[1], "--predict") == 0) {
        return predict_mode(argv[2]);
    }

    if (argc >= 2 && std::strcmp(argv[1], "--test-mnist") == 0) {
        std::string data_dir = "./data/";
        if (argc > 2) data_dir = argv[2];
        return test_mnist_mode(data_dir);
    }

    std::string data_dir = "./data/";
    if (argc > 1) data_dir = argv[1];
    int ret = train_mode(data_dir);
    std::cout << "Press Enter to exit..." << std::endl;
    std::cin.get();
    return ret;
}
