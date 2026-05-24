# 手写数字识别 - C++ CNN 实现

基于 C++14 和 Eigen 的卷积神经网络手写数字识别，不依赖任何深度学习框架，从零实现 CNN 各层。

## 项目结构

```text
├── include/
│   ├── layers.h          # CNN 层定义（卷积、池化、全连接、ReLU、Softmax）
│   ├── network.h         # 网络组装、训练循环与评估
│   ├── mnist_loader.h    # MNIST 二进制数据加载
│   └── image_utils.h     # BMP 图片读取与 MNIST 风格预处理
├── src/
│   ├── main.cpp          # 入口程序（训练/预测/测试三种模式）
│   ├── layers.cpp        # 各层前向/反向传播实现
│   ├── network.cpp       # 训练循环、评估、模型保存加载
│   ├── mnist_loader.cpp  # MNIST 数据加载实现
│   └── image_utils.cpp   # BMP 读取、二值化、居中缩放
├── Eigen/                # Eigen3 矩阵库（header-only）
├── digit2.bmp            # 手写测试图片若干
├── digit3.bmp
├── download_mnist.py     # MNIST 数据集下载脚本
├── CMakeLists.txt
├── mnist_cnn.sln         # Visual Studio 2022 解决方案
└── README.md
```

## 依赖

- **Eigen3**（项目内置 `Eigen/` 目录，无需额外安装）
- **C++14** 兼容编译器
- **CMake** (>= 3.10) 或 **Visual Studio 2022**

## 快速开始

### 1. 下载 MNIST 数据集

将以下 4 个文件放入 `data/` 目录：

| 文件名 | 说明 |
| :--- | :--- |
| `train-images-idx3-ubyte` | 训练图像 (60,000) |
| `train-labels-idx1-ubyte` | 训练标签 |
| `t10k-images-idx3-ubyte` | 测试图像 (10,000) |
| `t10k-labels-idx1-ubyte` | 测试标签 |

下载地址：<http://yann.lecun.com/exdb/mnist/>

或使用 Python 脚本：`python download_mnist.py`

### 2. 编译

**VS2022**：直接打开 `mnist_cnn.sln`，Release 模式编译。

**CMake**：

```bash
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
cmake --build . --config Release
```

### 3. 训练

```text
# VS2022: 直接 Ctrl+F5 运行
# 命令行:
./mnist_cnn ./data/
```

训练 5 轮，完成后生成 `model.bin`。

### 4. 测试

```text
./mnist_cnn --test-mnist ./data/
```

对 MNIST 测试集前 20 张图片进行识别验证。

### 5. 预测手写图片

```text
./mnist_cnn --predict digit2.bmp
```

支持 24 位 BMP 图片，程序会自动进行二值化、裁剪、居中缩放等 MNIST 风格预处理。

## 网络结构

```text
Input: 28x28x1
  Conv(1, 8, 3x3)  -> 26x26x8
  ReLU
  MaxPool(2x2)     -> 13x13x8
  Conv(8, 16, 3x3) -> 11x11x16
  ReLU
  MaxPool(2x2)     -> 5x5x16
  FC(400, 128)
  ReLU
  FC(128, 10)
  Softmax + CrossEntropy
```

参数总量约 57k，5 轮训练后测试准确率 95%+。

## 核心类

| 类 | 职责 |
| :--- | :--- |
| `Tensor4D` | 4 维张量 (N, C, H, W) |
| `ConvLayer` | 卷积层（im2col-free） |
| `MaxPoolLayer` | 最大池化层 |
| `FCLayer` | 全连接层 |
| `ReLULayer` | ReLU 激活函数 |
| `SoftmaxCrossEntropyLayer` | Softmax + 交叉熵损失 |
| `CNN` | 网络组装、训练、评估、模型序列化 |

## License

MIT
