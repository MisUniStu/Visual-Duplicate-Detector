#用于对项目运行稳定性与效率进行测试，测试报告将会生成在该模块所在文件夹
import os
import time
import json
import numpy as np
import random
import shutil
from pathlib import Path
from PIL import Image, ImageFilter
from sklearn.preprocessing import normalize
from tqdm import tqdm
from src.main import build_index
from src.faiss_indexer import FaissIndexer
from src.feature_extractor import FeatureExtractor
from src.data_loader import load_images, preprocess_image
from src.utils import load_config, init_logging, create_dir


class IndexTester:
    def __init__(self, index_type, config_path='config.yaml'):
        self.index_type = index_type.upper()
        self.config = load_config(config_path)
        self.config['faiss']['index_type'] = self.index_type
        self.test_results = {}
        self.logger = init_logging('test_logs')

        # 初始化测试目录
        self.test_dir = Path('tests') / f'test_{self.index_type}'
        self.test_dir = self.test_dir.resolve()

        # 显式创建所有子目录
        self._create_test_dirs()

        # 记录原始路径
        self.source_image_dir = self.config['data']['raw_image_dir']
        self.feature_dir = self.config['data']['feature_dir']
        self.index_dir = self.config['index']['save_dir']

        # 覆盖配置中的路径
        self.config['data']['raw_image_dir'] = str(self.test_dir / 'images')
        self.config['data']['feature_dir'] = str(self.test_dir / 'features')
        self.config['index']['save_dir'] = str(self.test_dir / 'index')

    def _create_test_dirs(self):
        # 显式创建所有测试用子目录
        self.test_dir.mkdir(parents=True, exist_ok=True)

        dirs_to_create = [
            self.test_dir / 'images',
            self.test_dir / 'features',
            self.test_dir / 'index'
        ]

        for d in dirs_to_create:
            # 删除现有目录及其内容
            if d.exists():
                shutil.rmtree(d, ignore_errors=True)
            # 创建新目录
            d.mkdir(parents=True, exist_ok=True)
            try:
                if not os.access(d, os.W_OK):
                    os.chmod(d, 0o755)
            except Exception as e:
                self.logger.warning(f"权限设置失败 {d}: {str(e)}")

    def _prepare_test_data(self, num_images=1000):
        # 生成基础测试数据集
        img_dir = Path(self.config['data']['raw_image_dir'])

        # 清空现有目录内容
        if img_dir.exists():
            shutil.rmtree(img_dir, ignore_errors=True)
        img_dir.mkdir(parents=True, exist_ok=True)

        # 从配置获取源图片目录
        source_dir = Path(self.source_image_dir)
        if not source_dir.exists():
            raise FileNotFoundError(f"源图片目录不存在: {source_dir}")

        # 加载源目录所有有效图片
        source_images = load_images(str(source_dir))
        if len(source_images) < num_images:
            raise RuntimeError(f"源目录图片不足: 需要 {num_images}, 实际 {len(source_images)}")

        # 固定随机种子保证可重复性
        random.seed(42)
        selected = random.sample(source_images, num_images)

        # 复制并重命名图片
        for idx, src_path in enumerate(selected):
            dst_name = f"test_{idx:06d}{Path(src_path).suffix}"
            shutil.copy2(src_path, img_dir / dst_name)

        (img_dir / 'invalid.jpg').write_text('invalid data')
        (img_dir / 'empty.jpg').write_bytes(b'')

        return selected

    def _add_patch(self, img):
        # 添加小面积单色块污染
        from PIL import ImageDraw
        # 延迟导入以避免依赖问题

        width, height = img.size
        img = img.copy()  # 创建原图的副本

        # 随机生成块参数
        patch_size = int(min(width, height) * 0.1)  # 块边长为原图最小边长的10%
        x = random.randint(0, width - patch_size)
        y = random.randint(0, height - patch_size)
        color = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))

        # 绘制矩形块
        draw = ImageDraw.Draw(img)
        draw.rectangle([x, y, x + patch_size, y + patch_size], fill=color)

        return img

    def _prepare_accuracy_testset(self, raw_images_dir=None):
        # 准备准确度评估数据集
        if raw_images_dir is None:
            raw_images_dir = self.config['data']['raw_image_dir']
            base_images = list(Path(raw_images_dir).glob('test_*.jpg'))
        # 从基础测试集随机抽取100张（确保随机性）
        else:
            base_images = list(Path(raw_images_dir).glob('*.jpg'))
        if len(base_images) < 100:
            raise ValueError("基础测试集不足100张图片")
        base_images = random.sample(base_images, 100)  # 随机抽样

        test_dir = self.test_dir / 'accuracy_test'
        create_dir(test_dir)

        # 定义四种变换
        transforms = [
            ('rotate', lambda img: img.rotate(30)),  # 旋转30度
            ('filter', lambda img: img.filter(ImageFilter.EDGE_ENHANCE)),  # 边缘增强滤镜
            ('crop', lambda img: img.crop((0.15 * img.width, 0.15 * img.height,
                                           0.85 * img.width, 0.85 * img.height))),  # 中心裁剪70%
            ('patch', self._add_patch)  # 添加单色块污损
        ]

        test_cases = []
        for img_path in base_images:
            try:
                img = Image.open(img_path)
                for name, transform in transforms:
                    # 应用变换
                    transformed = transform(img)

                    # 保存结果（文件名格式：原文件名_变换类型）
                    save_path = test_dir / f"{img_path.stem}_{name}.jpg"
                    transformed.save(save_path)

                    # 记录测试用例（测试图片路径，原始文件名，修改类型）
                    test_cases.append((save_path, img_path.name, name))

            except Exception as e:
                self.logger.error(f"处理图片 {img_path} 失败: {str(e)}")
                continue

        self.logger.info(f"生成准确度测试集完成，共{len(test_cases)}个样本")
        return test_cases

    def _validate_query_logic(self, indexer):
        # 查询功能完整性测试
        results = {'ordering_test': False, 'boundary_test': False}

        try:
            # 测试1: 结果排序验证
            dummy_feature = np.random.randn(1, 2048).astype('float32')
            distances, _ = indexer.search(dummy_feature, 10)
            assert np.all(np.diff(distances[0]) <= 0), "相似度未降序排列"
            results['ordering_test'] = True

            # 测试2: 边界值测试
            max_k = indexer.index.ntotal
            _, indices = indexer.search(dummy_feature, max_k + 10)
            valid = all(0 <= idx < max_k for idx in indices[0][:max_k])
            results['boundary_test'] = valid

        except Exception as e:
            self.logger.error(f"查询逻辑验证失败: {str(e)}")

        return results

    def _test_incremental_time(self):
        # 增量更新耗时测试
        try:
            num_initial = 5000
            num_incremental = 1000

            # 全量构建基准索引
            full_selected = self._prepare_test_data(num_initial)
            self.config['training']['incremental_mode'] = False
            build_index(self.config)
            full_index = FaissIndexer(self.config['faiss']['dimension'])
            full_index.load_index(str(Path(self.config['index']['save_dir']) / 'faiss_index.index'))

            # 增量构建测试索引
            source_dir = Path(self.source_image_dir)
            source_images = load_images(str(source_dir))
            remaining = [img for img in source_images if img not in full_selected]
            if len(remaining) < num_incremental:
                raise RuntimeError(f"源文件不足: 需要{num_incremental}, 剩余{len(remaining)}")

            random.seed(43)
            incremental_selected = random.sample(remaining, num_incremental)

            img_dir = Path(self.config['data']['raw_image_dir'])
            for idx, src_path in enumerate(incremental_selected, start=num_initial):  # 从5000开始编号
                dst_name = f"test_{idx:06d}{Path(src_path).suffix}"
                shutil.copy2(src_path, img_dir / dst_name)

            self.config['training']['incremental_mode'] = True
            self.config['training']['incremental_batch_size'] = num_incremental
            start_time = time.time()
            build_index(self.config)
            inc_index = FaissIndexer(self.config['faiss']['dimension'])
            elapsed_time = time.time() - start_time

            return {'incremental_build_time': elapsed_time}

        except Exception as e:
            self.logger.error(f"增量耗时测试失败: {str(e)}")
            return {'incremental_build_time': 0}

    def run_functional_full_tests(self):
        # 执行功能测试（全量更新）
        results = {}

        # 测试数据加载
        self._prepare_test_data(1000)
        start_time = time.time()
        image_paths = load_images(self.config['data']['raw_image_dir'])
        results['data_loading'] = {
            'time': time.time() - start_time,
            'count': len(image_paths),
            'duplicates': len(image_paths) != len(set(image_paths))
        }

        # 测试特征提取
        extractor = FeatureExtractor()
        test_img = Image.new('RGB', (256, 256))
        processed = preprocess_image(test_img, self.config['model']['input_size'])
        feature = extractor.extract(processed)
        results['feature_extraction'] = {
            'dimension': int(feature.shape[0]),
            'norm': float(np.linalg.norm(feature))
        }

        # 构建索引并测试
        self.config['training']['incremental_mode'] = False  # 显式设置全量模式
        build_start = time.time()
        build_index(self.config)
        results['index_build'] = {
            'time': time.time() - build_start,
            'index_type': self.index_type
        }

        # 验证索引文件
        index_path = Path(self.config['index']['save_dir']) / 'faiss_index.index'
        results['index_validation'] = {
            'exists': index_path.exists(),
            'size': index_path.stat().st_size if index_path.exists() else 0
        }

        indexer = FaissIndexer(self.config['faiss']['dimension'])
        indexer.load_index(str(Path(self.config['index']['save_dir']) / 'faiss_index.index'))
        results['query_validation'] = self._validate_query_logic(indexer)

        self.test_results['functional_full'] = results
        return results

    def run_functional_incremental_tests(self):
        # 执行功能测试（增量更新）
        results = {}
        self._prepare_test_data(1000)
        img_dir = Path(self.config['data']['raw_image_dir'])
        all_images = sorted(img_dir.glob('test_*.jpg'))
        split_idx = len(all_images) // 2

        # 移动后半部分到临时目录
        temp_dir = self.test_dir / 'temp_incremental'
        temp_dir.mkdir(exist_ok=True)
        for img in all_images[split_idx:]:
            img.rename(temp_dir / img.name)

        # 全量构建前半部分
        self.config['training']['incremental_mode'] = False  # 确保全量构建
        build_index(self.config)
        indexer = FaissIndexer(self.config['faiss']['dimension'])
        indexer.load_index(
            str(Path(self.config['index']['save_dir']) / 'faiss_index.index')
        )
        initial_index_size = indexer.index.ntotal

        # 移动回后半部分
        for img in temp_dir.glob('*'):
            img.rename(img_dir / img.name)
        temp_dir.rmdir()

        # 清除现有哈希缓存，确保新增图片被处理
        hashes_path = Path(self.config['data']['feature_dir']) / 'file_hashes.npy'
        if hashes_path.exists():
            hashes_path.unlink()

        # 增量构建
        self.config['training']['incremental_mode'] = True  # 确保增量模式
        self.config['training']['incremental_batch_size'] = 500
        build_start = time.time()
        build_index(self.config)
        build_time = time.time() - build_start

        # 验证索引
        indexer = FaissIndexer(self.config['faiss']['dimension'])
        indexer.load_index(str(Path(self.config['index']['save_dir']) / 'faiss_index.index'))
        final_index_size = indexer.index.ntotal

        results['incremental'] = {
            'build_time': build_time,
            'initial_count': initial_index_size,
            'final_count': final_index_size,
            'success': final_index_size == 1000
        }

        self.test_results['functional_incremental'] = results
        return results

    def run_performance_tests(self):
        # 执行性能测试
        results = {}

        # 特征提取速度
        test_images = [Image.new('RGB', (256, 256)) for _ in range(100)]
        extractor = FeatureExtractor()

        start_time = time.time()
        for img in test_images:
            processed = preprocess_image(img, self.config['model']['input_size'])
            _ = extractor.extract(processed)
        total_time = time.time() - start_time
        results['feature_extraction'] = {
            'time_per_image': total_time / len(test_images)
        }

        # 索引构建时间
        build_times = {}
        for size in [100, 1000, 10000]:
            self.config['training']['incremental_mode'] = False  # 确保全量构建
            self._prepare_test_data(size)
            start = time.time()
            build_index(self.config)
            build_times[size] = time.time() - start
        results['index_build_times'] = build_times

        # 查询性能
        indexer = FaissIndexer(self.config['faiss']['dimension'])
        indexer.load_index(str(Path(self.config['index']['save_dir']) / 'faiss_index.index'))
        query = np.random.randn(1, self.config['faiss']['dimension']).astype('float32')

        query_times = {}
        num_repeats = 1000
        for k in [1, 5, 10, 20]:
            # 预热，避免首次查询的初始化开销影响结果
            indexer.search(query, k)

            start = time.perf_counter()
            for _ in range(num_repeats):
                indexer.search(query, k)
            elapsed_ms = (time.perf_counter() - start) * 1000  # 总毫秒数
            avg_time = elapsed_ms / num_repeats  # 平均每次查询耗时
            query_times[k] = avg_time
        results['query_performance'] = query_times

        self.test_results['performance'] = results
        results['incremental_consistency'] = self._test_incremental_time()
        return results

    def run_accuracy_tests(self):
        # 执行准确度测试
        self._prepare_test_data(10000)
        build_index(self.config)
        test_cases = self._prepare_accuracy_testset()
        indexer = FaissIndexer(self.config['faiss']['dimension'])
        indexer.load_index(str(Path(self.config['index']['save_dir']) / 'faiss_index.index'))

        # 获取度量类型
        metric_type = self.config['faiss'].get('metric_type', 'INNER_PRODUCT')

        hit_counts = {
            'rotate': [],
            'filter': [],
            'crop': [],
            'patch': []
        }
        similarity_scores = {
            'rotate': [],
            'filter': [],
            'crop': [],
            'patch': []
        }

        for test_img, true_label, transform_type in tqdm(test_cases, desc='Accuracy Testing'):
            try:
                img = Image.open(test_img)
                processed = preprocess_image(img, self.config['model']['input_size'])
                feature = FeatureExtractor().extract(processed)
                feature = normalize(feature.reshape(1, -1), norm='l2')
                distances, indices = indexer.search(feature.astype('float32'), 5)
                true_label_stem = Path(true_label).stem
                parts = true_label_stem.split('_')
                true_idx = int(parts[1])
                found = False
                similarity = 0.0
                for i, idx in enumerate(indices[0]):
                    dist = distances[0][i]
                    if metric_type == 'INNER_PRODUCT':
                        current_similarity = dist
                    elif metric_type == 'L2':
                        current_similarity = 1 - (dist ** 2) / 2
                    else:
                        current_similarity = dist

                    if idx == true_idx:
                        found = True
                        similarity = float(current_similarity)
                        break
                hit_counts[transform_type].append(1 if found else 0)
                similarity_scores[transform_type].append(similarity)
            except Exception as e:
                self.logger.error(f"测试失败 {test_img}: {str(e)}")
                hit_counts[transform_type].append(0)
                similarity_scores[transform_type].append(0.0)

        results = {}
        for transform in hit_counts.keys():
            hits = hit_counts[transform]
            sims = similarity_scores[transform]

            hit_rate = sum(hits) / len(hits) if hits else 0.0
            avg_similarity = sum(sims) / len(sims) if sims else 0.0

            results[transform] = {
                'hit_rate': hit_rate,
                'average_similarity': avg_similarity,
                'sample_size': len(hits)
            }

        self.test_results['accuracy'] = results
        return results

    def run_system_acceptance_tests(self):
        # 系统成品测试
        results = {}

        # 具体操作与性能测试的耗时计算相同
        indexer = FaissIndexer(self.config['faiss']['dimension'])
        indexer.load_index(str(Path(self.index_dir) / 'faiss_index.index'))
        query = np.random.randn(1, self.config['faiss']['dimension']).astype('float32')
        query_times = {}
        num_repeats = 1000
        for k in [1, 5, 10, 20]:
            indexer.search(query, k)
            start = time.perf_counter()
            for _ in range(num_repeats):
                indexer.search(query, k)
            elapsed_ms = (time.perf_counter() - start) * 1000  # 总毫秒数
            avg_time = elapsed_ms / num_repeats  # 平均每次查询耗时
            query_times[k] = avg_time
        results['query_performance'] = query_times

        # 具体操作与准确度测试相似
        meta_path = Path(self.feature_dir) / 'valid_image_filenames.npy'
        valid_files = np.load(meta_path, allow_pickle=True)
        valid_files = [str(Path(p).resolve()) for p in valid_files]
        test_cases = self._prepare_accuracy_testset(self.source_image_dir)
        metric_type = self.config['faiss'].get('metric_type', 'INNER_PRODUCT')
        hit_counts = {'rotate': [], 'filter': [], 'crop': [], 'patch': []}
        similarity_scores = {'rotate': [], 'filter': [], 'crop': [], 'patch': []}
        for test_img, original_file, transform_type in tqdm(test_cases, desc='Accuracy Testing'):
            try:
                img = Image.open(test_img)
                processed = preprocess_image(img, self.config['model']['input_size'])
                feature = FeatureExtractor().extract(processed)
                feature = normalize(feature.reshape(1, -1), norm='l2')
                distances, indices = indexer.search(feature.astype('float32'), 5)
                original_abs = str(Path(original_file).resolve())
                true_idx = valid_files.index(original_abs)
                found = False
                similarity = 0.0
                for i, idx in enumerate(indices[0]):
                    dist = distances[0][i]
                    if metric_type == 'INNER_PRODUCT':
                        current_similarity = dist
                    elif metric_type == 'L2':
                        current_similarity = 1 - (dist ** 2) / 2
                    else:
                        current_similarity = dist
                    if idx == true_idx:
                        found = True
                        similarity = float(current_similarity)
                        break
                hit_counts[transform_type].append(1 if found else 0)
                similarity_scores[transform_type].append(similarity)
            except Exception as e:
                self.logger.error(f"测试失败 {test_img}: {str(e)}")
                hit_counts[transform_type].append(0)
                similarity_scores[transform_type].append(0.0)
        for transform in hit_counts.keys():
            hits = hit_counts[transform]
            sims = similarity_scores[transform]
            hit_rate = sum(hits) / len(hits) if hits else 0.0
            avg_similarity = sum(sims) / len(sims) if sims else 0.0
            results[transform] = {
                'hit_rate': hit_rate,
                'average_similarity': avg_similarity,
                'sample_size': len(hits)
            }
        self.test_results['system_acceptance'] = results
        return results

    def generate_report(self, test_type='general'):
        report = {
            'index_type': self.index_type,
            'config': self.config,
            'results': self.test_results
        }

        report_filename = f'test_report_{test_type}.json'
        report_path = self.test_dir / report_filename
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2)
        return report_path


if __name__ == '__main__':
    index_type = 'HNSW'  # 可选值：'FLAT', 'IVF_FLAT', 'HNSW'
    test_type = 'functional_full'  # 可选值：'functional_full', 'functional_incremental', 'performance', 'accuracy', 'system_acceptance'

    tester = IndexTester(index_type)

    if test_type == 'functional_full':
        print("执行功能测试（全量更新）...")
        tester.run_functional_full_tests()
    elif test_type == 'functional_incremental':
        print("执行功能测试（增量更新）...")
        tester.run_functional_incremental_tests()
    elif test_type == 'performance':
        print("执行性能测试...")
        tester.run_performance_tests()
    elif test_type == 'accuracy':
        print("执行准确度测试...")
        tester.run_accuracy_tests()
    elif test_type == 'system_acceptance':
        print("执行系统成品测试...")
        tester.run_system_acceptance_tests()

    report_path = tester.generate_report(test_type=test_type)
    print(f"\n测试完成，报告已保存至: {report_path}")