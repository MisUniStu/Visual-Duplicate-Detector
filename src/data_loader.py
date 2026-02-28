import os
import concurrent.futures
from PIL import Image, ImageOps
import torchvision.transforms as transforms

# 允许的图像文件扩展名
SUPPORTED_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.gif', '.tiff', '.webp'}


def process_file(abs_path, return_all):
    # 并行处理单个文件的验证和去重逻辑
    try:
        real_path = os.path.realpath(abs_path)
        stat = os.stat(real_path)
        file_key = (stat.st_ino, stat.st_size)

        if not return_all:
            try:
                with Image.open(real_path) as img:
                    img.verify()  # 校验图像完整性
            except (IOError, SyntaxError, Image.DecompressionBombError):
                return None

        return (file_key, real_path)
    except (FileNotFoundError, PermissionError, OSError, ValueError):
        return None

def load_images(image_dir, return_all=False):
    if not os.path.isdir(image_dir):
        raise ValueError(f"无效的图片目录：{image_dir}")

    # 第一阶段：快速收集所有候选文件路径
    candidates = []
    for root, _, files in os.walk(image_dir):
        for filename in files:
            if os.path.splitext(filename)[1].lower() in SUPPORTED_EXTENSIONS:
                abs_path = os.path.join(root, filename)
                candidates.append(abs_path)

    # 第二阶段：并行处理文件验证和去重
    seen_files = {}
    with concurrent.futures.ThreadPoolExecutor() as executor:
        futures = [executor.submit(process_file, path, return_all) for path in candidates]
        for future in concurrent.futures.as_completed(futures):
            result = future.result()
            if result:
                file_key, real_path = result
                if file_key not in seen_files:
                    seen_files[file_key] = real_path


    # 按原始路径字母顺序排序
    return sorted(seen_files.values())


def preprocess_image(pil_image, input_size=224):
    # 自动校正EXIF方向
    img = ImageOps.exif_transpose(pil_image)

    # 处理调色板模式图像
    if img.mode == 'P':
        if 'transparency' in img.info:
            img = img.convert('RGBA')  # 保留透明度
        else:
            img = img.convert('RGB')  # 无透明度则转RGB

    # 定义完整预处理流程
    transform_pipeline = transforms.Compose([
        transforms.Resize(input_size + 32),  # 先放大到256
        transforms.CenterCrop(input_size),  # 中心裁剪到目标尺寸
        transforms.ToTensor(),  # 转换为张量
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],  # ImageNet标准均值
            std=[0.229, 0.224, 0.225]  # ImageNet标准方差
        )
    ])

    # 处理图像并添加批次维度
    return transform_pipeline(img)


# 往后为单模块测试代码（先随便拿个东西测一下）
if __name__ == "__main__":
    # 测试路径加载功能
    test_dir = "C:/Users/30676/Pictures"
    print(f"\n测试加载目录：{test_dir}")
    paths = load_images(test_dir)
    print(f"找到 {len(paths)} 张图片")
    if paths:
        print("示例路径：", paths[0])

    # 测试预处理功能
    if paths:
        print("\n测试预处理流程：")
        img = Image.open(paths[0]).convert('RGB')
        tensor = preprocess_image(img)
        print(f"输出张量形状：{tensor.shape}")
        print(f"数值范围：({tensor.min():.3f}, {tensor.max():.3f})")