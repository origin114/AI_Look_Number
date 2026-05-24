#include "image_utils.h"
#include <fstream>
#include <iostream>
#include <vector>
#include <cmath>
#include <algorithm>

#pragma pack(push, 1)
struct BMPFileHeader {
    char type[2];
    uint32_t size;
    uint16_t reserved1;
    uint16_t reserved2;
    uint32_t offset;
};

struct BMPInfoHeader {
    uint32_t size;
    int32_t width;
    int32_t height;
    uint16_t planes;
    uint16_t bits;
    uint32_t compression;
    uint32_t image_size;
    int32_t x_pixels_per_meter;
    int32_t y_pixels_per_meter;
    uint32_t colors_used;
    uint32_t important_colors;
};
#pragma pack(pop)

static Eigen::MatrixXf preprocess_mnist_style(Eigen::MatrixXf img) {
    int h = img.rows();
    int w = img.cols();

    // Step 1: invert so digit is white (1) and background is black (0)
    img = 1.0f - img.array();

    // Step 2: find bounding box of digit with padding
    int min_y = h, max_y = -1, min_x = w, max_x = -1;
    float threshold = 0.3f;
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            if (img(y, x) > threshold) {
                min_y = std::min(min_y, y);
                max_y = std::max(max_y, y);
                min_x = std::min(min_x, x);
                max_x = std::max(max_x, x);
            }
        }
    }

    // If no digit found, just resize directly
    if (max_y < 0) {
        Eigen::MatrixXf resized(28, 28);
        for (int y = 0; y < 28; ++y) {
            for (int x = 0; x < 28; ++x) {
                int src_y = y * h / 28;
                int src_x = x * w / 28;
                src_y = std::min(src_y, h - 1);
                src_x = std::min(src_x, w - 1);
                resized(y, x) = img(src_y, src_x);
            }
        }
        return resized;
    }

    // add padding around bounding box (like MNIST: digit in ~20x20 area of 28x28)
    int pad_h = std::max(2, (max_y - min_y + 1) / 5);
    int pad_w = std::max(2, (max_x - min_x + 1) / 5);
    min_y = std::max(0, min_y - pad_h);
    max_y = std::min(h - 1, max_y + pad_h);
    min_x = std::max(0, min_x - pad_w);
    max_x = std::min(w - 1, max_x + pad_w);

    int bbox_h = max_y - min_y + 1;
    int bbox_w = max_x - min_x + 1;

    // Step 3: crop bounding box
    Eigen::MatrixXf cropped(bbox_h, bbox_w);
    for (int y = 0; y < bbox_h; ++y) {
        for (int x = 0; x < bbox_w; ++x) {
            cropped(y, x) = img(min_y + y, min_x + x);
        }
    }

    // Step 4: scale to 20x20 with bilinear interpolation for smooth edges
    int target_size = 20;
    float scale = std::min((float)target_size / bbox_h, (float)target_size / bbox_w);
    int new_h = std::max(1, (int)(bbox_h * scale));
    int new_w = std::max(1, (int)(bbox_w * scale));

    Eigen::MatrixXf scaled(new_h, new_w);
    for (int y = 0; y < new_h; ++y) {
        for (int x = 0; x < new_w; ++x) {
            float src_y = (y + 0.5f) * bbox_h / new_h - 0.5f;
            float src_x = (x + 0.5f) * bbox_w / new_w - 0.5f;
            int y0 = (int)std::floor(src_y);
            int x0 = (int)std::floor(src_x);
            int y1 = y0 + 1;
            int x1 = x0 + 1;
            float dy = src_y - y0;
            float dx = src_x - x0;
            y0 = std::max(0, std::min(y0, bbox_h - 1));
            y1 = std::max(0, std::min(y1, bbox_h - 1));
            x0 = std::max(0, std::min(x0, bbox_w - 1));
            x1 = std::max(0, std::min(x1, bbox_w - 1));
            float v00 = cropped(y0, x0);
            float v01 = cropped(y0, x1);
            float v10 = cropped(y1, x0);
            float v11 = cropped(y1, x1);
            float v0 = v00 * (1.0f - dx) + v01 * dx;
            float v1 = v10 * (1.0f - dx) + v11 * dx;
            scaled(y, x) = v0 * (1.0f - dy) + v1 * dy;
        }
    }

    // Step 6: center in 28x28 canvas
    Eigen::MatrixXf result = Eigen::MatrixXf::Zero(28, 28);
    int offset_y = (28 - new_h) / 2;
    int offset_x = (28 - new_w) / 2;
    for (int y = 0; y < new_h; ++y) {
        for (int x = 0; x < new_w; ++x) {
            result(offset_y + y, offset_x + x) = scaled(y, x);
        }
    }

    return result;
}

Eigen::MatrixXf read_bmp_gray28(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        std::cerr << "Failed to open BMP: " << path << std::endl;
        return Eigen::MatrixXf::Zero(28, 28);
    }

    BMPFileHeader file_header;
    file.read(reinterpret_cast<char*>(&file_header), sizeof(file_header));
    if (file_header.type[0] != 'B' || file_header.type[1] != 'M') {
        std::cerr << "Not a valid BMP file" << std::endl;
        return Eigen::MatrixXf::Zero(28, 28);
    }

    BMPInfoHeader info_header;
    file.read(reinterpret_cast<char*>(&info_header), sizeof(info_header));

    int width = info_header.width;
    int height = info_header.height;
    int bits = info_header.bits;

    std::cout << "BMP info: " << width << "x" << height << ", " << bits << "-bit" << std::endl;

    bool top_down = false;
    if (height < 0) {
        top_down = true;
        height = -height;
    }

    if (bits != 24 && bits != 8) {
        std::cerr << "Unsupported BMP bit depth: " << bits << std::endl;
        return Eigen::MatrixXf::Zero(28, 28);
    }

    std::vector<unsigned char> palette;
    if (bits == 8) {
        int num_colors = info_header.colors_used;
        if (num_colors == 0) num_colors = 256;
        palette.resize(num_colors * 4);
        std::streamoff palette_pos = sizeof(file_header) + info_header.size;
        file.seekg(palette_pos, std::ios::beg);
        file.read(reinterpret_cast<char*>(palette.data()), num_colors * 4);
    }

    // Jump to pixel data using offset from file header
    file.seekg(file_header.offset, std::ios::beg);

    int bytes_per_pixel = bits / 8;
    int row_stride = ((width * bytes_per_pixel + 3) / 4) * 4;
    std::vector<unsigned char> row(row_stride);

    Eigen::MatrixXf img(height, width);

    for (int y = 0; y < height; ++y) {
        file.read(reinterpret_cast<char*>(row.data()), row_stride);
        for (int x = 0; x < width; ++x) {
            float gray;
            if (bits == 24) {
                unsigned char b = row[x * 3 + 0];
                unsigned char g = row[x * 3 + 1];
                unsigned char r = row[x * 3 + 2];
                gray = (r + g + b) / 3.0f;
            } else {
                unsigned char idx = row[x];
                unsigned char b = palette[idx * 4 + 0];
                unsigned char g = palette[idx * 4 + 1];
                unsigned char r = palette[idx * 4 + 2];
                gray = (r + g + b) / 3.0f;
            }
            int yy = top_down ? y : (height - 1 - y);
            img(yy, x) = gray / 255.0f;
        }
    }

    // Debug: print min/max pixel values before preprocessing
    float min_val = img.minCoeff();
    float max_val = img.maxCoeff();
    std::cout << "BMP pixel range (before preprocess): [" << min_val << ", " << max_val << "]" << std::endl;

    // Apply MNIST-style preprocessing: crop, scale to 20x20, center in 28x28
    Eigen::MatrixXf processed = preprocess_mnist_style(img);

    std::cout << "After preprocess range: [" << processed.minCoeff() << ", " << processed.maxCoeff() << "]" << std::endl;

    return processed;
}
