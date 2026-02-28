import os
import logging
import yaml
from datetime import datetime
from typing import Dict, Optional
from PIL import Image
import numpy as np
import torch
from torchvision import transforms


def load_config(config_path: str = "config.yaml") -> Dict:
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"配置文件不存在：{config_path}")

    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    if config is None or not config:
        return {}

    # 设置默认值
    config.setdefault('logging', {'level': 'INFO'})
    return config


def init_logging(log_dir: str = "logs") -> logging.Logger:
    os.makedirs(log_dir, exist_ok=True)

    logger = logging.getLogger(__name__)
    logger.setLevel(logging.DEBUG)

    # 防止重复添加handler
    if logger.handlers:
        return logger

    # 日志格式
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )

    # 文件handler（按日期存储）
    log_date = datetime.now().strftime("%Y%m%d")
    file_handler = logging.FileHandler(
        os.path.join(log_dir, f"app_{log_date}.log"),
        encoding='utf-8'
    )
    file_handler.setFormatter(formatter)
    file_handler.setLevel(logging.INFO)

    # 控制台handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    console_handler.setLevel(logging.DEBUG)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    return logger


def create_dir(path: str) -> str:
    # 安全创建目录并返回绝对路径
    abs_path = os.path.abspath(path)
    os.makedirs(abs_path, exist_ok=True)
    return abs_path


def safe_filename(filename: str) -> str:
    # 生成安全文件名（替换Windows/Linux非法字符为下划线）
    replace_chars = ['<', '>', ':', '"', '/', '\\', '|', '?', '*']
    for char in replace_chars:
        filename = filename.replace(char, '_')
    return filename.strip()


def tensor_to_pil(image_tensor: torch.Tensor) -> Image.Image:
    # 将预处理后的张量转换回PIL图像（用于可视化）
    inverse_normalize = transforms.Normalize(
        mean=[-0.485 / 0.229, -0.456 / 0.224, -0.406 / 0.225],
        std=[1 / 0.229, 1 / 0.224, 1 / 0.225]
    )
    image_tensor = inverse_normalize(image_tensor)

    # 转换到CPU并转为numpy数组
    image_np = image_tensor.cpu().numpy().transpose(1, 2, 0)
    image_np = np.clip(image_np * 255, 0, 255).astype('uint8')

    return Image.fromarray(image_np)


def handle_image_exception(image_path: str, max_retry: int = 3) -> Optional[Image.Image]:
    # 带重试机制的图像加载函数
    for attempt in range(max_retry):
        try:
            img = Image.open(image_path).convert('RGB')
            img.load()  # 强制加载验证完整性
            return img
        except (IOError, OSError) as e:
            if attempt == max_retry - 1:
                logging.error(f"加载图像失败 {image_path}: {str(e)}")
                return None
            logging.warning(f"图像加载重试中 ({attempt + 1}/{max_retry}): {image_path}")


# 往后为单模块测试代码
if __name__ == "__main__":
    # 测试配置加载
    current_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(current_dir)
    config_path = os.path.join(parent_dir, "config.yaml")
    print("测试配置加载...")
    try:
        config = load_config(config_path)
        if not config:
            print("配置文件为空")
        else:
            print("配置加载成功:", config.keys())
    except Exception as e:
        print("配置加载失败:", str(e))

    # 测试目录创建
    print("\n测试目录创建...")
    test_dir = create_dir("test_utils")
    print(f"创建目录：{test_dir}")

    # 测试安全文件名
    print("\n测试文件名处理：")
    bad_name = 'invalid/name*?.jpg'
    safe_name = safe_filename(bad_name)
    print(f"原始: {bad_name} → 安全: {safe_name}")

    # 清理测试目录
    os.rmdir(test_dir)
    print(f"测试目录 {test_dir} 已清理, 模块测试完成")