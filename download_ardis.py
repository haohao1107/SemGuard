"""
下载 ARDIS 数据集的辅助脚本
尝试多个镜像源，适用于 AutoDL 等国内服务器
"""
import os
import subprocess
import sys

DEST_DIR = "./data/ARDIS"
RAR_FILE = "ARDIS_DATASET_IV.rar"

# 多个下载源，依次尝试
URLS = [
    "https://mirror.ghproxy.com/https://github.com/ardisdataset/ARDIS/raw/master/ARDIS_DATASET_IV.rar",
    "https://ghfast.top/https://github.com/ardisdataset/ARDIS/raw/master/ARDIS_DATASET_IV.rar",
    "https://gh-proxy.com/https://github.com/ardisdataset/ARDIS/raw/master/ARDIS_DATASET_IV.rar",
    "https://github.com/ardisdataset/ARDIS/raw/master/ARDIS_DATASET_IV.rar",
]

def download():
    os.makedirs(DEST_DIR, exist_ok=True)

    for i, url in enumerate(URLS):
        print(f"\n[{i+1}/{len(URLS)}] 尝试下载: {url}")
        try:
            # 用 urllib 下载，设置超时
            import urllib.request
            urllib.request.urlretrieve(url, RAR_FILE)
            file_size = os.path.getsize(RAR_FILE)
            if file_size > 10000:  # RAR 文件应该 > 10KB
                print(f"✅ 下载成功! 文件大小: {file_size} bytes")
                return True
            else:
                print(f"❌ 文件太小 ({file_size} bytes)，可能下载失败")
                os.remove(RAR_FILE)
        except Exception as e:
            print(f"❌ 下载失败: {e}")
            if os.path.exists(RAR_FILE):
                os.remove(RAR_FILE)

    return False

def extract():
    print(f"\n解压 {RAR_FILE} 到 {DEST_DIR}/ ...")
    ret = os.system(f"unrar e {RAR_FILE} {DEST_DIR}/")
    if ret != 0:
        print("unrar 失败，尝试用 python-unrar 或 rarfile ...")
        try:
            import rarfile
            with rarfile.RarFile(RAR_FILE) as rf:
                rf.extractall(DEST_DIR)
            print("✅ 用 rarfile 解压成功")
        except ImportError:
            print("请安装 unrar: apt-get install -y unrar")
            print("或者安装 rarfile: pip install rarfile")
            sys.exit(1)

    os.remove(RAR_FILE)

def verify():
    expected = ["ARDIS_train_2828.csv", "ARDIS_train_labels.csv",
                "ARDIS_test_2828.csv", "ARDIS_test_labels.csv"]
    missing = [f for f in expected if not os.path.exists(os.path.join(DEST_DIR, f))]
    if missing:
        print(f"\n❌ 缺少文件: {missing}")
        return False
    print("\n✅ 所有 ARDIS 文件就绪:")
    for f in expected:
        path = os.path.join(DEST_DIR, f)
        print(f"   {path}  ({os.path.getsize(path)} bytes)")
    return True

if __name__ == "__main__":
    # 先检查是否已存在
    if verify():
        print("\n数据已存在，无需下载。")
        sys.exit(0)

    if not download():
        print("\n❌ 所有下载源均失败！")
        print("请手动下载后上传 4 个 CSV 文件到 ./data/ARDIS/")
        print("下载地址: https://github.com/ardisdataset/ARDIS")
        sys.exit(1)

    extract()

    if verify():
        print("\n🎉 ARDIS 数据准备完毕！")
        print("接下来请运行: python generating_poisoned_DA.py")
    else:
        print("\n❌ 解压后文件不完整，请检查。")
