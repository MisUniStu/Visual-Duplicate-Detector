#一个简易的小工具，用于清理爬虫爬取过程中没能正常保存元数据的图片
import os
import json
from src.utils import load_config

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
config_path = os.path.join(parent_dir, 'config.yaml')
config = load_config(config_path)

def validate_and_clean():
    meta_dir = config['crawler']['Meta_dir']  # 元数据文件路径
    img_folder = config['data']['raw_image_dir']  # 图片文件夹路径
    meta_file = config['crawler']['Meta_filename']  # 元数据文件名
    meta_path = os.path.join(meta_dir, meta_file)

    try:
        # 加载元数据文件
        with open(meta_path, 'r') as f:
            metadata = json.load(f)
    except FileNotFoundError:
        raise SystemExit(f"错误：元数据文件 {meta_path} 不存在")
    except json.JSONDecodeError:
        raise SystemExit(f"错误：元数据文件 {meta_path} 格式无效")

    valid_files = {entry['file_name'] for entry in metadata if 'file_name' in entry}
    image_exts = {'.jpg', '.jpeg', '.png', '.gif', '.bmp', '.webp'}

    deleted = []
    for filename in os.listdir(img_folder):
        file_path = os.path.join(img_folder, filename)

        # 有效性检查
        if not os.path.isfile(file_path): continue
        ext = os.path.splitext(filename)[1].lower()
        if ext not in image_exts: continue

        # 执行删除操作
        if filename not in valid_files:
            try:
                os.remove(file_path)
                deleted.append(filename)
            except Exception as e:
                print(f"删除 {filename} 失败: {str(e)}")

    # 输出统计结果
    print(f"扫描完成：共清理 {len(deleted)} 个无效文件")
    if deleted:
        print("已删除文件清单：")
        for name in deleted:
            print(f"  → {name}")


if __name__ == "__main__":
    validate_and_clean()
    print("操作执行完毕，请检查输出结果")