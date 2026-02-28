import concurrent.futures
import os
import numpy as np
import faiss
import hashlib

import torch
from tqdm import tqdm
from pathlib import Path
from typing import List, Optional
from sklearn.preprocessing import normalize

from src.feature_extractor import FeatureExtractor
from src.faiss_indexer import FaissIndexer
from src.data_loader import load_images, preprocess_image
from src.utils import handle_image_exception, init_logging

logger = init_logging()

class IncrementalTrainer:
    def __init__(self, config: dict):
        self.config = config
        self.parent_dir = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        self.index_path = self.parent_dir / config['index']['save_dir'] / 'faiss_index.index'
        self.feature_dir = self.parent_dir / config['data']['feature_dir']
        self.raw_image_dir = self.parent_dir / config['data']['raw_image_dir']
        self.batch_limit = config['training'].get('incremental_batch_size', 0)
        self.seen_hashes = set()
        self._load_existing_hashes()

        # 初始化特征提取器
        self.extractor = FeatureExtractor(config['model']['weights_path'])

        # 动态获取特征维度
        input_size = self.config['model']['input_size']
        dummy_input = torch.zeros((1, 3, input_size, input_size))  # 创建假数据张量
        with torch.no_grad():
            dummy_feature = self.extractor.extract(dummy_input)
        self.feature_dim = dummy_feature.shape[0]
    def _load_existing_data(self) -> Optional[tuple]:
        # 加载已有特征和索引
        feature_file = self.feature_dir / 'features.npy'
        path_file = self.feature_dir / 'valid_image_filenames.npy'

        if not (self.index_path.exists() and feature_file.exists()):
            return None

        old_features = np.load(feature_file).astype('float32')
        old_paths = np.load(path_file)
        index = faiss.read_index(str(self.index_path))

        # 加载已处理文件的哈希值
        self.seen_hashes.update(
            [self._file_hash(p) for p in old_paths]
        )
        return old_features, old_paths, index

    def _load_existing_hashes(self):
        # 加载已处理的文件哈希
        hashes_file = self.feature_dir / 'file_hashes.npy'
        if hashes_file.exists():
            existing_hashes = np.load(hashes_file)
            self.seen_hashes.update(existing_hashes.tolist())
            print(f"已加载 {len(existing_hashes)} 个文件哈希缓存")

    def _file_hash(self, path: str) -> str:
        # 带缓存的哈希计算
        file_path = self.raw_image_dir / path
        if not file_path.exists():
            return ""

        # 计算文件哈希
        with open(file_path, 'rb') as f:
            return hashlib.sha256(f.read()).hexdigest()

    def _process_new_images(self, new_images: List[str]) -> tuple:
        # 处理新增图片
        new_features = []
        new_paths = []

        for img_path in tqdm(new_images, desc="增量特征提取"):
            full_path = os.path.join(self.raw_image_dir, img_path)

            # 去重校验
            file_hash = self._file_hash(img_path)
            if file_hash in self.seen_hashes:
                continue

            try:
                img = handle_image_exception(full_path)
                if img is None:
                    logger.warning(f"无法加载图像，删除: {img_path}")
                    try:
                        os.remove(full_path)
                        logger.info(f"已删除无效图像: {full_path}")
                    except Exception as e:
                        logger.error(f"删除失败: {full_path}, 错误: {str(e)}")
                    self.seen_hashes.add(file_hash)
                    continue

                # 计算文件哈希
                file_hash = self._file_hash(img_path)
                if file_hash in self.seen_hashes:
                    try:
                        os.remove(full_path)
                        logger.info(f"已删除重复文件: {full_path}")
                    except Exception as e:
                        logger.error(f"删除失败: {full_path}, 错误: {e}")
                    continue

                # 计算图像内容哈希
                img_hash = hash(img.tobytes())
                if img_hash in self.seen_hashes:
                    logger.warning(f"重复内容图像已删除: {img_path}")
                    try:
                        os.remove(full_path)
                        logger.info(f"已删除重复图像文件: {full_path}")
                    except Exception as e:
                        logger.error(f"删除失败: {full_path}, 错误: {e}")
                    self.seen_hashes.add(file_hash)
                    continue

                processed_img = preprocess_image(img, self.config['model']['input_size'])
                feature = self.extractor.extract(processed_img)

                if np.all(feature == 0):
                    logger.warning(f"无效全零特征，跳过: {img_path}")
                    self.seen_hashes.add(file_hash)  # 记录文件哈希
                    continue

                new_features.append(feature)
                new_paths.append(img_path)
                self.seen_hashes.update([file_hash, img_hash])
            except Exception as e:
                print(f"处理失败 {img_path}: {str(e)}")

        return np.array(new_features), np.array(new_paths)

    def process_incremental(self):
        # 增量训练主流程
        # 加载已有数据
        existing_data = self._load_existing_data()

        image_abs_paths = load_images(str(self.raw_image_dir))

        # 转换为相对路径
        all_images = [os.path.relpath(p, self.raw_image_dir) for p in image_abs_paths]

        # 并行计算文件哈希
        file_hashes = {}
        with concurrent.futures.ThreadPoolExecutor() as executor:
            future_to_img = {executor.submit(self._file_hash, img): img for img in all_images}
            for future in concurrent.futures.as_completed(future_to_img):
                img = future_to_img[future]
                try:
                    file_hash = future.result()
                    file_hashes[img] = file_hash
                except Exception as e:
                    logger.error(f"计算文件哈希失败 {img}: {str(e)}")

        new_images = [
            img for img in all_images
            if file_hashes.get(img, '') not in self.seen_hashes and file_hashes.get(img, '') != ''
        ]

        if not new_images:
            print("无新增数据需要处理")
            return

        # 应用数量限制
        original_count = len(new_images)
        if self.batch_limit > 0:
            new_images = new_images[:self.batch_limit]
            print(f"应用数量限制 | 发现 {original_count} 新增 | 本次处理 {len(new_images)} 张")
            if original_count > self.batch_limit:
                print(f"注意: 剩余 {original_count - self.batch_limit} 张将在下次处理")

        # 提取新特征
        new_features, new_paths = self._process_new_images(new_images)
        new_features = normalize(new_features, norm='l2')

        if existing_data:
            # 合并特征并重建索引
            old_features, old_paths, old_index = existing_data
            merged_features = np.vstack([old_features, new_features])
            merged_paths = np.concatenate([old_paths, new_paths])

            # 重建索引
            self.indexer = FaissIndexer(merged_features.shape[1])
            self.indexer.build_index(merged_features, self.config['faiss'])
            self.indexer.save_index(str(self.index_path))
        else:
            # 首次构建
            self.indexer = FaissIndexer(new_features.shape[1])
            self.indexer.build_index(new_features, self.config['faiss'])
            self.indexer.save_index(str(self.index_path))
            merged_features = new_features
            merged_paths = new_paths

        # 保存合并后的数据
        np.save(self.feature_dir / 'features.npy', merged_features)
        np.save(self.feature_dir / 'valid_image_filenames.npy', merged_paths)
        np.save(self.feature_dir / 'file_hashes.npy', np.array(list(self.seen_hashes)))
        print(f"增量训练完成 | 新增数据量: {len(new_paths)} | 总数据量: {len(merged_paths)}")


# 使用示例
if __name__ == "__main__":
    from src.utils import load_config

    config = load_config('config.yaml')
    trainer = IncrementalTrainer(config)
    trainer.process_incremental()