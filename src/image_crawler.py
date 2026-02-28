import requests
import os
import time
import json
import datetime
from urllib.parse import quote
from pathlib import Path
from src.utils import load_config

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
config_path = os.path.join(parent_dir, 'config.yaml')
config = load_config(config_path)

# 配置参数
API_KEY = config['crawler']['API_KEY']  # Pexels API密钥
SEARCH_QUERY = ["spring", "summer", "autumn", "winter"]  # 搜索关键词
START_PAGE = 1  # 起始页码
NUM_PAGES = 1  # 爬取页数
IMG_DIR = config['data']['raw_image_dir']  # 图片存储目录
META_DIR = config['crawler']['Meta_dir']  # 元数据存储目录
METADATA_FILE = config['crawler']['Meta_filename']  # 元数据文件名
DELAY = 0.8 # 下载延迟
MIN_DELAY = 0.2    # 最小等待时间（秒）
MAX_DELAY = 3.0    # 最大等待时间（秒）
INITIAL_DELAY_FACTOR = 0.6  # 初始延迟系数
INCREMENTAL_MODE = True  # 启用增量模式
CHECK_EXISTING = True  # 检查已存在文件

# 全局变量
existing_ids = set()  # 已存在图片ID集合
metadata_path = os.path.join(META_DIR, METADATA_FILE)


def setup_environment():
    # 初始化环境并加载已有元数据
    global existing_ids

    # 创建存储目录
    Path(IMG_DIR).mkdir(parents=True, exist_ok=True)
    Path(META_DIR).mkdir(parents=True, exist_ok=True)

    # 加载已有元数据
    if INCREMENTAL_MODE and os.path.exists(metadata_path):
        try:
            with open(metadata_path, "r") as f:
                existing_data = json.load(f)
                existing_ids = {item["id"] for item in existing_data}
                print(f"已加载历史记录：{len(existing_data)} 条，唯一ID数：{len(existing_ids)}")
        except json.JSONDecodeError:
            print("警告：元数据文件损坏，将创建新文件")
            existing_data = []
    else:
        existing_data = []

    # 检查本地文件完整性
    if CHECK_EXISTING and existing_data:
        actual_files = set(os.listdir(IMG_DIR))
        expected_files = {item["file_name"] for item in existing_data}
        missing_files = expected_files - actual_files
        if missing_files:
            print(f"警告：缺失 {len(missing_files)} 个已记录的图片文件")


def save_metadata(new_items):
    # 增量保存元数据到文件
    if not new_items:
        return

    # 合并新旧数据
    if INCREMENTAL_MODE and os.path.exists(metadata_path):
        with open(metadata_path, "r") as f:
            existing_data = json.load(f)
        combined_data = existing_data + new_items
    else:
        combined_data = new_items

    # 保存数据
    with open(metadata_path, "w") as f:
        json.dump(combined_data, f, indent=2, ensure_ascii=False)

    print(f"成功保存 {len(new_items)} 条新记录，总记录数：{len(combined_data)}")


def download_images():
    # 执行图片下载任务
    headers = {"Authorization": API_KEY}
    new_metadata = []
    queries_number = 0  # 当前关键词
    total_attempts = 0  # 总尝试次数
    downloaded = 0  # 下载次数
    failed_count = 0  # 总失败次数
    skipped = 0  # 跳过次数
    _failed_count = 0  # 总失败次数（补偿页计算用）
    _skipped = 0  # 跳过次数（补偿页计算用）
    download_recode = 0  # 存档点计算用
    recode_num = 1500  # 间隔多少张图片存档一次
    page = START_PAGE  # 起始页码
    end_pages = START_PAGE + NUM_PAGES - 1  # 动态总页数
    total_issues = 0  # 总问题次数
    current_delay = DELAY * INITIAL_DELAY_FACTOR  # 初始延迟
    download_times = []  # 记录最近下载时间用于分析
    max_retries = 3  # 最大重试次数
    retry_count = 0  # 当前重试次数

    while page <= end_pages:
        print(f"\n正在处理第 {page}/{end_pages} 页...")
        page_failed = 0  # 当前页失败次数

        # 构建API请求
        api_url = f"https://api.pexels.com/v1/search?query={quote(SEARCH_QUERY[queries_number])}&page={page}"

        try:
            response = requests.get(api_url, headers=headers)
            # 处理429 状态码
            if response.status_code == 429:
                # 获取Retry-After头信息
                retry_after = response.headers.get('Retry-After', 60)

                # 解析不同类型的时间格式
                try:
                    if retry_after.isdigit():
                        wait_seconds = int(retry_after)
                    else:
                        # 处理RFC1123日期格式
                        from email.utils import parsedate_to_datetime
                        wait_seconds = (parsedate_to_datetime(retry_after) - datetime.datetime.now()).total_seconds()
                        wait_seconds = max(wait_seconds, 10)  # 确保最小等待10秒
                except:
                    wait_seconds = 60  # 默认等待时间

                # 更新动态延迟并显示警告
                current_delay = min(max(wait_seconds, current_delay), MAX_DELAY)
                print(f"⚠ 触发速率限制，等待 {wait_seconds} 秒后重试 (重试 {retry_count + 1}/{max_retries})")

                # 执行等待并重试
                time.sleep(wait_seconds)
                retry_count += 1
                if retry_count <= max_retries:
                    continue  # 重新尝试当前页
                else:
                    print("❌ 达到最大重试次数，跳过本页")
                    page += 1
                    retry_count = 0
                    continue
            response.raise_for_status()
            data = response.json()

            if not data.get("photos"):
                save_metadata(new_metadata)  # 存档一次
                new_metadata = []
                queries_number += 1
                end_pages = end_pages - page + 1
                page = 1
                if queries_number >= len(SEARCH_QUERY):
                    print("没有更多图片可下载，且已无更多关键词可搜索。")
                    break
                else:
                    print("没有更多图片可下载，切换为下一关键词。")
                    continue

            for photo in data.get("photos", []):
                photo_id = photo["id"]

                # 增量检查
                if INCREMENTAL_MODE and photo_id in existing_ids:
                    _skipped += 1
                    total_attempts += 1
                    continue

                # 下载图片
                img_url = photo["src"]["large"]
                filename = f"{photo_id}.jpg"
                img_path = os.path.join(IMG_DIR, filename)

                try:
                    start_time = time.time()  # 开始计时
                    img_response = requests.get(img_url, stream=True)
                    img_response.raise_for_status()

                    with open(img_path, "wb") as f:
                        for chunk in img_response.iter_content(1024):
                            f.write(chunk)

                    # 计算下载时间并记录
                    download_duration = time.time() - start_time
                    download_times.append(download_duration)

                    # 记录元数据
                    new_metadata.append({
                        "file_name": filename,
                        "source_url": img_url,
                        "id": photo_id,
                    })
                    existing_ids.add(photo_id)
                    downloaded += 1
                    total_attempts += 1
                    print(f"✓ 成功下载 {filename}")

                except Exception as img_error:
                    print(f"× 下载失败 {filename}: {str(img_error)}")
                    _failed_count += 1
                    page_failed += 1
                    total_attempts += 1

                    # 动态调整延迟（新增核心逻辑）
                    if len(download_times) > 5:  # 基于最近5次的下载时间
                        avg_duration = sum(download_times[-5:]) / 5
                        # 延迟调整策略：基于平均下载时间调整
                        if avg_duration > 1.5:
                            current_delay = min(current_delay * 1.3, MAX_DELAY)
                        elif avg_duration > 1.0:
                            current_delay = min(current_delay * 1.1, MAX_DELAY)
                        elif avg_duration < 0.5:
                            current_delay = max(current_delay * 0.9, MIN_DELAY)
                        elif avg_duration < 0.3:
                            current_delay = max(current_delay * 0.7, MIN_DELAY)

            # 记录问题次数
            failed_count += _failed_count
            skipped += _skipped

            # 计算补偿页
            total_issues += _failed_count + _skipped
            if total_issues >= 15:
                print(f"累计失败与跳过共计次数已达{total_issues}次，额外增加补偿页")
                end_pages += 1
                total_issues -= 15
                if _failed_count >= 15:
                    _failed_count -= 15
                else:
                    temp = 15 - _failed_count
                    _failed_count = 0
                    _skipped -= temp

            # 检查是否需要存档
            if downloaded - download_recode >= recode_num:
                save_metadata(new_metadata)
                download_recode = downloaded
                new_metadata = []

            page += 1
            time.sleep(DELAY)  # 页请求间隔

        except requests.exceptions.RequestException as req_err:
            print(f"API请求失败: {str(req_err)}")
            break

    # 保存元数据
    save_metadata(new_metadata)

    # 输出统计
    print(f"\n任务完成：")
    print(f" - 新增下载: {downloaded}")
    print(f" - 跳过重复: {skipped}")
    print(f" - 失败次数: {failed_count}")


if __name__ == "__main__":
    setup_environment()
    download_images()