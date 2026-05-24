#!/usr/bin/env python3
"""下载 MNIST 数据集到 data/ 目录（使用 Google 镜像）"""

import os
import urllib.request
import gzip
import shutil

DATA_DIR = "data"
BASE_URL = "https://storage.googleapis.com/cvdf-datasets/mnist"

FILES = {
    "train-images-idx3-ubyte.gz": "train-images-idx3-ubyte",
    "train-labels-idx1-ubyte.gz": "train-labels-idx1-ubyte",
    "t10k-images-idx3-ubyte.gz": "t10k-images-idx3-ubyte",
    "t10k-labels-idx1-ubyte.gz": "t10k-labels-idx1-ubyte",
}

os.makedirs(DATA_DIR, exist_ok=True)

for gz_name, raw_name in FILES.items():
    gz_path = os.path.join(DATA_DIR, gz_name)
    raw_path = os.path.join(DATA_DIR, raw_name)

    if os.path.exists(raw_path):
        print(f"{raw_name} 已存在，跳过")
        continue

    url = f"{BASE_URL}/{gz_name}"
    print(f"下载 {url} ...")
    urllib.request.urlretrieve(url, gz_path)

    print(f"解压 {gz_name} ...")
    with gzip.open(gz_path, "rb") as f_in:
        with open(raw_path, "wb") as f_out:
            shutil.copyfileobj(f_in, f_out)

    os.remove(gz_path)
    print(f"完成: {raw_name}")

print("全部下载完成！")
