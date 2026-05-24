#include "mnist_loader.h"
#include <fstream>
#include <iostream>

int MNISTLoader::read_int(std::ifstream& file) {
    unsigned char bytes[4];
    file.read(reinterpret_cast<char*>(bytes), 4);
    // MNIST is big-endian, compose int manually
    return (static_cast<int>(bytes[0]) << 24) |
           (static_cast<int>(bytes[1]) << 16) |
           (static_cast<int>(bytes[2]) <<  8) |
           (static_cast<int>(bytes[3]));
}

MNISTDataset MNISTLoader::load(const std::string& image_path,
                               const std::string& label_path) {
    MNISTDataset dataset;

    std::ifstream image_file(image_path, std::ios::binary);
    if (!image_file) {
        std::cerr << "Cannot open image file: " << image_path << std::endl;
        return dataset;
    }

    int magic_number = read_int(image_file);
    int num_images = read_int(image_file);
    int num_rows = read_int(image_file);
    int num_cols = read_int(image_file);

    std::cout << "MNIST images: " << num_images << ", "
              << num_rows << "x" << num_cols << std::endl;

    std::ifstream label_file(label_path, std::ios::binary);
    if (!label_file) {
        std::cerr << "Cannot open label file: " << label_path << std::endl;
        return dataset;
    }

    int label_magic = read_int(label_file);
    int num_labels = read_int(label_file);

    std::cout << "MNIST labels: " << num_labels << std::endl;

    dataset.images.reserve(num_images);
    dataset.labels.reserve(num_labels);

    for (int i = 0; i < num_images; ++i) {
        Eigen::MatrixXf img(num_rows, num_cols);
        for (int r = 0; r < num_rows; ++r) {
            for (int c = 0; c < num_cols; ++c) {
                unsigned char pixel;
                image_file.read(reinterpret_cast<char*>(&pixel), 1);
                img(r, c) = pixel / 255.0f;
            }
        }
        dataset.images.push_back(img);

        unsigned char label;
        label_file.read(reinterpret_cast<char*>(&label), 1);
        dataset.labels.push_back(static_cast<int>(label));
    }

    return dataset;
}
