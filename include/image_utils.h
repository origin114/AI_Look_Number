#ifndef IMAGE_UTILS_H
#define IMAGE_UTILS_H

#include <Eigen/Dense>
#include <string>

// Read a 24-bit BMP file and convert to 28x28 grayscale
Eigen::MatrixXf read_bmp_gray28(const std::string& path);

#endif
