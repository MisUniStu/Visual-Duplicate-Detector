import faiss
import numpy as np
import os
import tempfile
import stat

class FaissIndexer:
    def __init__(self, dimension):
        self.dimension = dimension
        self.index = None

    def build_index(self, features, config):
        # 输入验证
        if not isinstance(features, np.ndarray):
            raise TypeError("输入特征必须是numpy数组")
        if features.dtype != np.float32:
            features = features.astype('float32')

        # 解析配置参数
        index_type = config.get('index_type', 'IVF_FLAT').upper()
        metric_type = config.get('metric_type', 'INNER_PRODUCT').upper()

        # 转换度量类型
        if metric_type == "INNER_PRODUCT":
            faiss_metric = faiss.METRIC_INNER_PRODUCT
        elif metric_type == "L2":
            faiss_metric = faiss.METRIC_L2
        else:
            raise ValueError(f"不支持的度量类型: {metric_type}")

        print(f"\n正在构建 {index_type} 索引（度量类型: {metric_type}）...")

        # 索引构造逻辑
        if index_type == 'FLAT':
            if faiss_metric == faiss.METRIC_INNER_PRODUCT:
                self.index = faiss.IndexFlatIP(self.dimension)
            else:
                self.index = faiss.IndexFlatL2(self.dimension)

        elif index_type == 'IVF_FLAT':
            nlist = config.get('nlist', 100)
            if faiss_metric == faiss.METRIC_INNER_PRODUCT:
                quantizer = faiss.IndexFlatIP(self.dimension)
            else:
                quantizer = faiss.IndexFlatL2(self.dimension)

            self.index = faiss.IndexIVFFlat(
                quantizer,
                self.dimension,
                nlist,
                faiss_metric
            )
            if not self.index.is_trained:
                print("正在训练IVF索引...")
                self.index.train(features)

        elif index_type == 'HNSW':
            hnsw_m = config.get('hnsw_m', 32)
            self.index = faiss.IndexHNSWFlat(
                self.dimension,
                hnsw_m,
                faiss_metric
            )
            # 设置HNSW参数
            self.index.hnsw.efConstruction = config.get('efConstruction', 40)
        else:
            raise ValueError(f"不支持的索引类型：{index_type}")

        # 添加数据到索引
        if isinstance(self.index, faiss.IndexIVF):
            self.index.nprobe = config.get('nprobe', 10)  # 设置搜索空间
        self.index.add(features)
        print(f"索引构建完成，包含 {self.index.ntotal} 个向量")

    def save_index(self, file_path):
        # 保存索引到文件
        if self.index is None:
            raise ValueError("索引尚未构建，无法保存")

        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        faiss.write_index(self.index, file_path)
        print(f"索引已保存至：{file_path}")

    def load_index(self, file_path):
        # 从文件加载索引
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"索引文件不存在：{file_path}")

        self.index = faiss.read_index(file_path)
        print(f"已从 {file_path} 加载索引，包含 {self.index.ntotal} 个向量")

    def search(self, query_vector, top_k=5):
        if self.index is None:
            raise RuntimeError("索引尚未初始化")

        # 输入标准化
        if query_vector.dtype != np.float32:
            query_vector = query_vector.astype('float32')
        if query_vector.ndim == 1:
            query_vector = np.expand_dims(query_vector, axis=0)

        # 特殊处理IVF索引
        if isinstance(self.index, faiss.IndexIVF):
            self.index.nprobe = min(self.index.nprobe, self.index.nlist)

        # 执行搜索
        distances, indices = self.index.search(query_vector, top_k)
        return distances, indices

    def check_write_permission(self, directory_path):
        # 检查是否具有写入索引文件的权限
        try:
            # 创建临时文件
            with tempfile.NamedTemporaryFile(dir=directory_path) as temp_file:
                temp_file.write(b"test")
                temp_file.flush()
                os.remove(temp_file.name)
            print(f"具有对目录 '{directory_path}' 的写入权限")
        except Exception as e:
            print(f"没有对目录 '{directory_path}' 的写入权限: {e}")
            try:
                # 添加写入权限
                os.chmod(directory_path, stat.S_IWRITE)
                print(f"已为目录 '{directory_path}' 添加写入权限")
            except Exception as e:
                print(f"无法为目录 '{directory_path}' 添加写入权限: {e}")

# 往后为单模块测试代码
if __name__ == "__main__":
    # 生成测试数据
    np.random.seed(42)
    d = 64      # 维度
    nb = 1000   # 数据库大小
    nq = 5      # 查询数量

    # 随机生成特征向量
    db_vectors = np.random.random((nb, d)).astype('float32')
    query_vectors = np.random.random((nq, d)).astype('float32')

    # 测试不同索引类型
    for index_type in ['FLAT', 'IVF_FLAT', 'HNSW']:
        print(f"\n===== 测试 {index_type} 索引 =====")

        # 构建配置参数
        config = {
            'index_type': index_type,
            'nlist': 50,
            'hnsw_m': 32
        }

        # 初始化索引器
        indexer = FaissIndexer(d)
        indexer.build_index(db_vectors, config)

        # 测试搜索
        distances, indices = indexer.search(query_vectors[0], top_k=3)
        print("搜索结果示例：")
        print("距离:", distances)
        print("索引:", indices)

        # 检查写入权限
        directory_path = os.path.dirname(os.path.abspath(__file__))
        indexer.check_write_permission(directory_path)

        # 测试保存/加载
        test_name = f"test_{index_type}.index"
        test_path = os.path.join(directory_path, test_name)
        indexer.save_index(test_path)

        # 重新加载索引
        new_indexer = FaissIndexer(d)
        new_indexer.load_index(test_path)
        new_distances, new_indices = new_indexer.search(query_vectors[0])
        new_distances_resized = new_distances[:, :3]

        # 验证一致性
        if np.allclose(distances, new_distances_resized):
            print("搜索结果一致")
        else:
            print("搜索结果不一致")
        if np.array_equal(indices, new_indices):
            print("搜索索引一致")
        else:
            print("搜索索引不一致")

        # 清理测试文件
        os.remove(test_path)
        print(f"测试文件 {test_path} 已清理, 模块测试完成")