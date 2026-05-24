#ifndef MNIST_LOADER_H
#define MNIST_LOADER_H

#include <vector>
#include <string>
#include <Eigen/Dense>

struct MNISTDataset {
    std::vector<Eigen::MatrixXf> images;  // each image 28x28
    std::vector<int> labels;               // 0-9
};

class MNISTLoader {
public:
    static MNISTDataset load(const std::string& image_path,
                             const std::string& label_path);

private:
    static int read_int(std::ifstream& file);
};

#endif
