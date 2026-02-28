import argparse
import hashlib
import os
import sys
import numpy as np
from PIL import Image, ImageTk
from tqdm import tqdm
from sklearn.preprocessing import normalize
from typing import Optional
import tkinter as tk
from tkinter import ttk, messagebox, filedialog, scrolledtext
import threading
import json
import requests
from datetime import datetime
from pathlib import Path

# 导入自定义模块
from src.utils import (
    load_config,
    init_logging,
    create_dir,
    handle_image_exception
)
from src.data_loader import load_images, preprocess_image
from src.feature_extractor import FeatureExtractor
from src.faiss_indexer import FaissIndexer

# 初始化日志系统
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
logger_path = os.path.join(parent_dir, 'logs')
logger = init_logging(logger_path)

def validate_config(config: dict) -> bool:
    # 验证配置有效性
    required_keys = {
        'model/weights_path',
        'model/input_size',
        'data/raw_image_dir',
        'data/feature_dir',
        'index/save_dir',
        'faiss/index_type'
    }

    missing = []
    for key in required_keys:
        section, item = key.split('/')
        if section not in config or item not in config[section]:
            missing.append(key)

    if missing:
        logger.error(f"配置文件缺少必需参数: {', '.join(missing)}")
        return False
    return True

def setup_directories_build(config: dict):
    # 创建必要目录结构
    dirs_to_create = [
        config['data']['raw_image_dir'],
        config['data']['feature_dir'],
        config['index']['save_dir']
    ]

    for directory in dirs_to_create:
        create_path = os.path.join(parent_dir, directory)
        abs_path = create_dir(create_path)
        logger.debug(f"已验证目录存在: {abs_path}")

def setup_directories_query(config: dict):
    # 创建必要目录结构
    dirs_to_create = [
        config['data']['feature_dir'],
        config['index']['save_dir']
    ]

    for directory in dirs_to_create:
        create_path = os.path.join(parent_dir, directory)
        abs_path = create_dir(create_path)
        logger.debug(f"已验证目录存在: {abs_path}")

def build_index(config: dict):
    # 构建模式：生成特征向量并创建FAISS索引
    logger.info("===== 进入构建索引模式 =====")
    if config['training']['incremental_mode'] and _can_incremental(config):
        _incremental_build(config)
    else:
        _full_build(config)

def _can_incremental(config) -> bool:
    # 判断是否可以进行增量训练
    required_files = [
        Path(config['data']['feature_dir']) / 'features.npy',
        Path(config['data']['feature_dir']) / 'valid_image_filenames.npy',
        Path(config['index']['save_dir']) / 'faiss_index.index'
    ]
    return all(f.exists() for f in required_files)

def _full_build(config):
    try:
        # 初始化特征提取器
        extractor = FeatureExtractor(config['model']['weights_path'])
        logger.info(f"特征提取器初始化完成，设备: {extractor.device}")

        # 加载图片路径
        image_paths = load_images(config['data']['raw_image_dir'])
        if not image_paths:
            logger.error("未找到任何有效图片文件，请检查目录")
            raise FileNotFoundError(config['data']['raw_image_dir'])

        logger.info(f"共发现 {len(image_paths)} 张待处理图片")

        # 特征提取流程
        features = []
        valid_image_paths = []
        seen_hashes = set()
        file_hashes = []
        failed_count = 0

        progress_bar = tqdm(image_paths, desc="Processing Images")
        for img_path in progress_bar:
            try:
                # 路径去重
                if img_path in valid_image_paths:
                    logger.warning(f"重复路径已跳过: {img_path}")
                    continue

                # 计算文件内容哈希
                with open(img_path, 'rb') as f:
                    file_hash = hashlib.sha256(f.read()).hexdigest()
                if file_hash in seen_hashes:
                    logger.warning(f"重复内容图片已跳过并删除: {img_path}")
                    try:
                        os.remove(img_path)
                        logger.info(f"已删除重复文件: {img_path}")
                    except Exception as e:
                        logger.error(f"删除文件失败: {img_path}, 错误: {e}")
                    continue
                seen_hashes.add(file_hash)
                file_hashes.append(file_hash)  # 保存哈希


                # 增强型图像加载
                img = handle_image_exception(img_path)
                if img is None:
                    failed_count += 1
                    logger.warning(f"删除加载失败的图像: {img_path}")
                    try:
                        os.remove(img_path)
                        logger.info(f"已成功删除图像: {img_path}")
                    except Exception as e:
                        logger.error(f"删除失败: {img_path}, 错误: {str(e)}")
                    continue

                # 图片哈希去重
                img_hash = hash(img.tobytes())
                if img_hash in seen_hashes:
                    logger.warning(f"重复内容图片已跳过并删除: {img_path}")
                    try:
                        os.remove(img_path)
                        logger.info(f"已删除重复图像文件: {img_path}")
                    except Exception as e:
                        logger.error(f"删除文件失败: {img_path}, 错误: {e}")
                    continue
                seen_hashes.add(img_hash)

                # 预处理和特征提取
                processed_img = preprocess_image(img, config['model']['input_size'])
                feature = extractor.extract(processed_img)

                # 防御全零特征
                if np.all(feature == 0):
                    logger.error(f"无效全零特征: {img_path}")
                    continue

                features.append(feature)
                valid_image_paths.append(img_path)

            except Exception as e:
                logger.error(f"处理失败 {img_path}: {str(e)}")
                failed_count += 1
                continue

        # 后处理
        features = np.array(features).astype('float32')
        logger.info(f"特征提取完成 | 成功: {len(features)} | 失败: {failed_count}")

        # 保存特征向量
        features = normalize(features, norm='l2')  # L2归一化
        feature_path = os.path.join(config['data']['feature_dir'], 'features.npy')
        np.save(feature_path, features)
        logger.info(f"特征向量已保存至: {feature_path}")

        # 验证归一化结果
        sample_norm = np.linalg.norm(features[0])
        logger.info(f"归一化验证 | 示例特征范数: {sample_norm:.4f} (应为1.0)")

        # 构建FAISS索引
        indexer = FaissIndexer(features.shape[1])
        indexer.build_index(features, config['faiss'])

        index_path = os.path.join(config['index']['save_dir'], 'faiss_index.index')
        indexer.save_index(index_path)
        logger.info(f"FAISS索引构建完成: {index_path}")

        valid_filenames = [os.path.basename(p) for p in valid_image_paths]
        valid_paths_file = os.path.join(config['data']['feature_dir'], 'valid_image_filenames.npy')
        np.save(valid_paths_file, np.array(valid_filenames))  # 保存为NumPy数组
        logger.info(f"有效图片路径已保存至: {valid_paths_file}")

        hashes_path = os.path.join(config['data']['feature_dir'], 'file_hashes.npy')
        np.save(hashes_path, np.array(file_hashes))
        logger.info(f"文件哈希已保存至: {hashes_path}")

    except Exception as e:
        logger.error(f"构建过程发生严重错误: {str(e)}")
        sys.exit(1)


def _incremental_build(config):
    # 增量构建入口
    from src.incremental_trainer import IncrementalTrainer

    try:
        trainer = IncrementalTrainer(config)
        trainer.process_incremental()
    except Exception as e:
        logger.error(f"增量训练失败: {str(e)}")
        sys.exit(1)

def query_image_interactive(config: dict):
    # 启动图形化查询界面
    logger.info("进入图形化查询模式")
    app = QueryApp(config)
    app.mainloop()

class QueryApp(tk.Tk):
    # 图形化查询界面

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.title("相似图片检索系统")
        self.geometry("800x600")
        self.metadata = {}
        self._load_metadata()
        self.query_history = []
        self.protocol("WM_DELETE_WINDOW", self.on_close)

        # 初始化核心组件
        self.extractor = None
        self.indexer = None
        self.all_image_paths = []

        # 初始化界面
        self._init_components()
        self._load_resources()

    def _load_metadata(self):
        # 加载图片元数据
        json_path = os.path.join(parent_dir, self.config['data']['metadata_dir'])
        cache_dir = os.path.join(parent_dir, self.config['data']['cache_dir'])

        try:
            # 创建缓存目录
            os.makedirs(cache_dir, exist_ok=True)

            # 加载JSON数据
            with open(json_path, 'r', encoding='utf-8') as f:
                raw_data = json.load(f)
                self.metadata = {item['file_name']: item for item in raw_data}

            logger.info(f"已加载 {len(self.metadata)} 条元数据")
        except Exception as e:
            logger.error(f"元数据加载失败: {str(e)}")
            self.metadata = {}

    def _init_components(self):
        # 初始化界面组件
        # 控制面板
        control_frame = ttk.Frame(self, padding=10)
        control_frame.pack(fill=tk.X)

        # 图片选择部分
        self.btn_select = ttk.Button(control_frame, text="选择图片", command=self._select_image)
        self.btn_select.pack(side=tk.LEFT, padx=5)

        self.lbl_path = ttk.Label(control_frame, text="未选择图片")
        self.lbl_path.pack(side=tk.LEFT, padx=10)

        self.btn_history = ttk.Button(control_frame, text="查询历史", command=self._show_history)
        self.btn_history.pack(side=tk.RIGHT, padx=5)

        # 参数输入部分
        param_frame = ttk.Frame(control_frame)
        param_frame.pack(side=tk.RIGHT)

        ttk.Label(param_frame, text="返回数量:").pack(side=tk.LEFT)
        self.ent_topk = ttk.Entry(param_frame, width=5)
        self.ent_topk.insert(0, "5")
        self.ent_topk.pack(side=tk.LEFT, padx=5)

        self.btn_query = ttk.Button(param_frame, text="执行查询", command=self._start_query)
        self.btn_query.pack(side=tk.LEFT)

        # 结果显示区域
        result_frame = ttk.Frame(self)
        result_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        self.result_tree = ttk.Treeview(result_frame, columns=('rank', 'similarity', 'path'), show='headings')
        self.result_tree.heading('rank', text='排名')
        self.result_tree.heading('similarity', text='相似度')
        self.result_tree.heading('path', text='图片路径')
        self.result_tree.column('rank', width=60, anchor='center')
        self.result_tree.column('similarity', width=100, anchor='center')
        self.result_tree.column('path', width=500, anchor='w')

        vsb = ttk.Scrollbar(result_frame, orient="vertical", command=self.result_tree.yview)
        hsb = ttk.Scrollbar(result_frame, orient="horizontal", command=self.result_tree.xview)
        self.result_tree.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)

        self.result_tree.grid(row=0, column=0, sticky='nsew')
        vsb.grid(row=0, column=1, sticky='ns')
        hsb.grid(row=1, column=0, sticky='ew')
        result_frame.grid_rowconfigure(0, weight=1)
        result_frame.grid_columnconfigure(0, weight=1)

        # 状态栏
        self.status_var = tk.StringVar()
        self.status_bar = ttk.Label(self, textvariable=self.status_var, relief=tk.SUNKEN)
        self.status_bar.pack(side=tk.BOTTOM, fill=tk.X)

    def _load_resources(self):
        # 加载所需资源
        self.status_var.set("正在初始化模型...")
        self.update_idletasks()

        try:
            # 初始化特征提取器
            self.extractor = FeatureExtractor(self.config['model']['weights_path'])

            # 加载索引
            self.indexer = FaissIndexer(self.config['faiss']['dimension'])
            index_path = os.path.join(self.config['index']['save_dir'], 'faiss_index.index')
            if not os.path.exists(index_path):
                raise FileNotFoundError(f"索引文件不存在: {index_path}")
            self.indexer.load_index(index_path)

            # 加载文件名列表
            filename_path = os.path.join(self.config['data']['feature_dir'], 'valid_image_filenames.npy')
            self.filenames = np.load(filename_path)

            # 新增一致性检查
            if self.indexer.index.ntotal != len(self.filenames):
                error_msg = f"索引不一致: 索引条目数({self.indexer.index.ntotal}) ≠ 文件名数量({len(self.filenames)})"
                logger.error(error_msg)
                raise ValueError(error_msg)

            self.status_var.set("就绪 | 总索引数: {}".format(self.indexer.index.ntotal))
        except Exception as e:
            messagebox.showerror("初始化错误", f"资源加载失败: {str(e)}")
            self.destroy()

    def _select_image(self):
        # 选择输入图片
        path = filedialog.askopenfilename(
            title="选择查询图片",
            filetypes=[("Image Files", "*.jpg *.jpeg *.png *.bmp")]
        )
        if path:
            self.lbl_path.config(text=path)

    def _start_query(self):
        # 启动查询线程
        img_path = self.lbl_path.cget("text")
        if img_path == "未选择图片":
            messagebox.showwarning("输入错误", "请先选择查询图片")
            return

        try:
            top_k = int(self.ent_topk.get())
            if not (1 <= top_k <= 100):
                raise ValueError
        except ValueError:
            messagebox.showwarning("输入错误", "请输入1-100之间的整数")
            return

        # 禁用按钮防止重复点击
        self.btn_query.config(state=tk.DISABLED)
        self.status_var.set("正在执行查询...")

        # 启动后台线程执行查询
        threading.Thread(
            target=self._perform_query,
            args=(img_path, top_k),
            daemon=True
        ).start()

    def _perform_query(self, img_path, top_k):
        # 执行查询操作
        try:
            # 处理查询图片
            query_img = handle_image_exception(img_path)
            if query_img is None:
                raise ValueError("无法加载查询图片")

            processed_img = preprocess_image(query_img, self.config['model']['input_size'])
            query_feature = self.extractor.extract(processed_img)
            query_feature = query_feature.reshape(1, -1)
            query_feature = normalize(query_feature, norm='l2')

            # 执行查询
            distances, indices = self.indexer.search(query_feature.astype('float32'), top_k)
            max_similarity = distances[0][0] if self.config['faiss'].get('metric_type') == 'INNER_PRODUCT' else 1 - distances[0][0] / 2

            # 检查是否需要增强查询
            threshold = self.config['query'].get('similarity_threshold', 0.6)
            if max_similarity >= threshold:
                logger.info(f"普通查询满足阈值 ({max_similarity:.2f} >= {threshold})")
                final_dist = distances
                final_idx = indices
            else:
                # 旋转增强查询
                self.status_var.set(f"相似度{max_similarity:.2f}低于阈值，启动增强查询...")
                self.update_idletasks()

                # 旋转增强特征提取
                angles = self.config['query'].get('rotation_angles', [90, 180, 270])
                features = []
                query_img = handle_image_exception(img_path)

                for angle in angles:
                    rotated_img = query_img.rotate(angle, expand=True)
                    processed_img = preprocess_image(rotated_img, self.config['model']['input_size'])
                    feature = self.extractor.extract(processed_img)
                    features.append(feature)

                # 特征融合（最大值池化）
                enhanced_feature = np.max(features, axis=0)
                enhanced_feature = normalize(enhanced_feature.reshape(1, -1), norm='l2')

                # 执行增强查询
                enhanced_dist, enhanced_idx = self.indexer.search(enhanced_feature.astype('float32'), top_k)

                # 合并结果
                distances_flat = distances.flatten()
                enhanced_dist_flat = enhanced_dist.flatten()
                combined_dist = np.concatenate([distances_flat, enhanced_dist_flat])

                indices_flat = indices.flatten()
                enhanced_idx_flat = enhanced_idx.flatten()
                combined_idx = np.concatenate([indices_flat, enhanced_idx_flat])

                # 去重排序
                unique_indices, unique_pos = np.unique(combined_idx, return_index=True)

                valid_mask = (unique_indices < len(self.filenames)) & (unique_pos < len(combined_dist))
                unique_indices = unique_indices[valid_mask]
                unique_pos = unique_pos[valid_mask]

                if len(unique_indices) == 0:
                    raise ValueError("No valid indices found after filtering")

                # 按距离排序（降序）
                sorted_pairs = sorted(
                    zip(combined_dist[unique_pos], unique_indices),
                    key=lambda x: x[0],
                    reverse=True
                )

                # 提取前top_k个有效结果
                final_dist = []
                final_idx = []
                for dist, idx in sorted_pairs[:top_k]:
                    if 0 <= idx < len(self.filenames):
                        final_dist.append(dist)
                        final_idx.append(idx)
                    else:
                        logger.warning(f"过滤无效索引: {idx}")

                # 转换为NumPy数组并保持二维结构以兼容后续处理
                final_dist = np.array([final_dist], dtype='float32')
                final_idx = np.array([final_idx], dtype='int64')

                # 验证索引范围
                if final_idx.size > 0 and final_idx.max() >= len(self.filenames):
                    invalid_idx = final_idx.max()
                    logger.error(f"索引越界: {invalid_idx} >= {len(self.filenames)}")
                    raise IndexError(f"Invalid index {invalid_idx}")

                if final_idx.size > 0 and final_idx.max() >= len(self.filenames):
                    invalid_idx = final_idx.max()
                    logger.error(f"索引越界: {invalid_idx} >= {len(self.filenames)}")
                    raise IndexError(f"Invalid index {invalid_idx}")

            # 记录查询历史
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            results = []
            for dist, idx in zip(final_dist[0], final_idx[0]):
                filename = self.filenames[idx]
                similarity = dist if self.config['faiss'].get('metric_type') == 'INNER_PRODUCT' else 1 - dist / 2
                results.append({
                    'similarity': f"{similarity:.4f}",
                    'path': filename
                })

            self.query_history.append({
                'timestamp': timestamp,
                'query_image': img_path,
                'top_k': top_k,
                'results': results
            })

            # 更新结果到界面
            self.after(0, self._update_results, final_dist[0], final_idx[0])

        except Exception as e:
            self.after(0, messagebox.showerror, "查询错误", f"查询失败: {str(e)}")
        finally:
            self.after(0, self._reset_ui)

    def _update_results(self, distances, indices):
        # 更新结果到Treeview
        # 清空现有结果
        for item in self.result_tree.get_children():
            self.result_tree.delete(item)

        # 填充新结果
        metric_type = self.config['faiss'].get('metric_type', 'INNER_PRODUCT')
        for i, (dist, idx) in enumerate(zip(distances, indices)):
            if metric_type == 'INNER_PRODUCT':
                similarity = dist
            elif metric_type == 'L2':
                similarity = 1 - dist / 2
            else:
                similarity = dist

            filename = self.filenames[idx]  # 直接读取预存文件名
            self.result_tree.insert('', 'end', values=(
                i + 1,
                f"{similarity:.4f}",
                filename  # 显示文件名而非完整路径
            ))

        # 询问是否显示预览
        if messagebox.askyesno("预览", "是否显示相似图片预览？"):
            self._show_preview([self.filenames[idx] for idx in indices[:3]])

    def _reset_ui(self):
        # 重置界面状态
        self.btn_query.config(state=tk.NORMAL)
        self.status_var.set("就绪 | 总索引数: {}".format(self.indexer.index.ntotal))

    def _show_preview(self, image_paths):
        # 显示预览窗口
        preview_win = tk.Toplevel(self)
        preview_win.title("相似图片预览")

        # 初始化预览图下载器
        downloader = ThumbnailDownloader(
            cache_dir=os.path.join(parent_dir, self.config['data']['cache_dir'])
        )

        # 为每个图片路径创建预览项
        for idx, path in enumerate(image_paths[:3]):
            self._create_preview_item(preview_win, downloader, path, idx)

        preview_win.columnconfigure((0, 1, 2), weight=1)
        preview_win.geometry(f"{220 * len(image_paths)}x300")

    def _create_preview_item(self, parent_window, downloader, image_path, index, thumbnail_size=(200,200)):
        # 为单张图片创建预览组件
        try:
            file_name = os.path.basename(image_path)
            meta = self.metadata.get(file_name, {})
            source_url = meta.get('source_url', '')
            image_id = meta.get('id', '')

            # 创建容器框架
            frame = ttk.Frame(parent_window)
            frame.grid(row=0, column=index, padx=5, pady=5)

            # 显示加载状态
            lbl_loading = ttk.Label(frame, text="加载中...")
            lbl_loading.pack()

            # 启动异步加载线程
            threading.Thread(
                target=self._load_and_display_thumbnail,
                args=(frame, lbl_loading, downloader, source_url, image_id, file_name, index, thumbnail_size),
                daemon=True
            ).start()

        except Exception as e:
            logger.warning(f"预览组件创建失败 {image_path}: {str(e)}")

    def _load_and_display_thumbnail(self, frame, status_label, downloader, url, image_id, filename, index, thumbnail_size):
        # 异步加载并显示缩略图
        try:
            # 下载或获取缓存图片
            img = downloader.get_thumbnail(filename, url)
            if not img:
                raise ValueError("获取缩略图失败")

            # 调整尺寸并转换格式
            img.thumbnail(thumbnail_size)
            photo = ImageTk.PhotoImage(img)

            # 在主线程更新UI
            self.after(0, self._update_thumbnail_display,
                       frame, status_label, photo, image_id, index)
        except Exception as e:
            self.after(0, status_label.config, {"text": "加载失败"})
            logger.error(f"缩略图加载异常: {str(e)}")

    def _update_thumbnail_display(self, frame, status_label, photo, image_id, index):
        # 更新缩略图显示组件
        try:
            base_url = self.config["query"]["source_url"]
            if base_url:
                source_url = f"{base_url}/{image_id}"
            else:
                source_url = "about:blank"
                logger.error(f"无法获取源链接，请检查设置")
            # 更新图片显示
            status_label.config(image=photo)
            status_label.image = photo  # 保持图片引用
            status_label.pack(side='top', expand=True, fill='both')

            # 添加原图浏览按钮
            ttk.Label(frame, text=f"Top {index + 1}").pack()
            if source_url:
                btn = ttk.Button(
                    frame,
                    text="浏览原图信息",
                    command=lambda url=source_url: self.open_browser(url)
                )
                btn.pack(pady=2)
            else:
                ttk.Label(frame, text="无源链接信息").pack()
        except Exception as e:
            logger.error(f"界面更新失败: {str(e)}")

    def _show_history(self):
        # 显示本次运行期间的查询历史
        history_win = tk.Toplevel(self)
        history_win.title("查询历史记录")
        history_win.geometry("1000x600")

        # 创建带滚动条的Treeview
        tree_frame = ttk.Frame(history_win)
        tree_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        columns = ('time', 'query_image', 'top_k', 'results_count', 'action')
        tree = ttk.Treeview(
            tree_frame,
            columns=columns,
            show='headings',
            selectmode='browse'
        )

        # 定义列
        tree.heading('time', text='查询时间', anchor='w')
        tree.heading('query_image', text='查询图片', anchor='w')
        tree.heading('top_k', text='返回数量', anchor='center')
        tree.heading('results_count', text='结果数', anchor='center')
        tree.heading('action', text='操作', anchor='center')

        tree.column('time', width=160)
        tree.column('query_image', width=400)
        tree.column('top_k', width=80, anchor='center')
        tree.column('results_count', width=80, anchor='center')
        tree.column('action', width=100, anchor='center')

        # 添加滚动条
        vsb = ttk.Scrollbar(tree_frame, orient="vertical", command=tree.yview)
        hsb = ttk.Scrollbar(tree_frame, orient="horizontal", command=tree.xview)
        tree.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)

        tree.grid(row=0, column=0, sticky='nsew')
        vsb.grid(row=0, column=1, sticky='ns')
        hsb.grid(row=1, column=0, sticky='ew')
        tree_frame.grid_rowconfigure(0, weight=1)
        tree_frame.grid_columnconfigure(0, weight=1)

        # 填充数据
        for idx, record in enumerate(reversed(self.query_history)):# 最新记录显示在最上面
            original_index = len(self.query_history) - 1 - idx  # 计算原始索引
            parent = tree.insert('', 'end',
                values=(
                record['timestamp'],
                record['query_image'],
                record['top_k'],
                len(record['results']),
                '查看详情'
            ),
            tags=(str(original_index),))  # 添加tag存储原始索引

            # 添加子项显示详细结果
            for i, result in enumerate(record['results']):
                tree.insert(parent, 'end', values=(
                    f"结果 {i + 1}",
                    result['similarity'],
                    result['path'],
                    ""
                ))

        # 双击展开/折叠
        def _on_double_click(event):
            item = tree.identify('item', event.x, event.y)
            parent_item = tree.parent(item)
            if parent_item != '':
                tree.item(item, open=not tree.item(item, 'open'))

        tree.bind("<Double-1>", _on_double_click)

        # 打开详情窗口
        def _on_click(event):
            region = tree.identify("region", event.x, event.y)
            if region == "cell":
                column = tree.identify_column(event.x)
                item = tree.identify('item', event.x, event.y)

                # 判断点击的是操作列且为顶层条目
                if column == '#5' and tree.parent(item) == '':
                    original_index = int(tree.item(item, "tags")[0])
                    record = self.query_history[original_index]
                    self._show_record_details(record)

        tree.bind('<ButtonRelease-1>', _on_click)

        # 添加清除按钮
        btn_frame = ttk.Frame(history_win)
        btn_frame.pack(pady=5)

        ttk.Button(
            btn_frame,
            text="清除历史",
            command=lambda: self._clear_history(tree)
        ).pack(side=tk.LEFT, padx=5)

        ttk.Button(
            btn_frame,
            text="导出为JSON",
            command=self._export_history
        ).pack(side=tk.LEFT)

    def _show_record_details(self, record):
        # 显示单条记录的详细信息
        detail_win = tk.Toplevel(self)
        detail_win.title(f"查询详情 - {record['timestamp']}")
        detail_win.geometry("1000x600")

        # 创建主容器
        container = ttk.Frame(detail_win)
        container.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # 文本信息区域
        text_frame = ttk.Frame(container)
        text_frame.pack(fill=tk.X, pady=5)

        text_area = scrolledtext.ScrolledText(text_frame, wrap=tk.WORD, height=15)
        text_area.pack(fill=tk.X)

        # 构建文本内容
        content = [
            f"查询时间: {record['timestamp']}",
            f"查询图片: {record['query_image']}",
            f"返回数量: {record['top_k']}",
            "\n相似结果："
        ]
        for i, result in enumerate(record['results'], 1):
            content.append(f"{i}. [相似度 {result['similarity']}] {result['path']}")

        text_area.insert(tk.END, "\n".join(content))
        text_area.configure(state=tk.DISABLED)

        # 预览图区域
        preview_frame = ttk.LabelFrame(container, text="相似图片预览")
        preview_frame.pack(fill=tk.BOTH, expand=True, pady=10)

        # 初始化下载器
        downloader = ThumbnailDownloader(
            cache_dir=os.path.join(parent_dir, self.config['data']['cache_dir'])
        )

        # 显示前三结果的预览
        for idx, result in enumerate(record['results'][:3]):
            filename = result['path']
            meta = self.metadata.get(filename, {})
            source_url = meta.get('source_url', '')
            image_id = meta.get('id', '')

            # 创建容器框架
            frame = ttk.Frame(preview_frame)
            frame.grid(row=0, column=idx, padx=5, pady=5)

            # 显示加载状态
            lbl_loading = ttk.Label(frame, text="加载中...")
            lbl_loading.pack()

            # 启动异步加载线程
            threading.Thread(
                target=self._load_and_display_thumbnail,
                args=(frame, lbl_loading, downloader, source_url, image_id, filename, idx, (300, 300)),
                daemon=True
            ).start()

    def _clear_history(self, tree):
        # 清空查询历史
        self.query_history.clear()
        for item in tree.get_children():
            tree.delete(item)

    def _export_history(self):
        # 导出查询历史
        file_path = filedialog.asksaveasfilename(
            defaultextension=".json",
            filetypes=[("JSON files", "*.json")]
        )
        if file_path:
            try:
                with open(file_path, 'w', encoding='utf-8') as f:
                    json.dump(self.query_history, f, indent=2)
                messagebox.showinfo("导出成功", "历史记录已成功导出")
            except Exception as e:
                messagebox.showerror("导出失败", str(e))

    def _export_text(self, content):
        file_path = filedialog.asksaveasfilename(
            defaultextension=".txt",
            filetypes=[("Text files", "*.txt")]
        )
        if file_path:
            try:
                with open(file_path, 'w', encoding='utf-8') as f:
                    f.write(content)
                messagebox.showinfo("导出成功", "详情已保存为文本文件")
            except Exception as e:
                messagebox.showerror("导出失败", str(e))

    def on_close(self):
        # 窗口关闭时的清理操作
        self._clear_preview_cache()
        self.destroy()

    def open_browser(self, url):
        import webbrowser
        try:
            webbrowser.open(url)
        except Exception as e:
            logger.error(f"打开链接失败: {url}, 错误: {str(e)}")
            messagebox.showerror("错误", f"无法打开链接: {url}")

    def _clear_preview_cache(self):
        """清理预览图缓存"""
        cache_dir = os.path.join(parent_dir, self.config['data']['cache_dir'])

        if not os.path.exists(cache_dir):
            return

        deleted_count = 0
        try:
            for filename in os.listdir(cache_dir):
                file_path = os.path.join(cache_dir, filename)
                try:
                    os.remove(file_path)
                    deleted_count += 1
                except Exception as e:
                    logger.error(f"删除缓存文件失败 {file_path}: {str(e)}")

            logger.info(f"已清理预览缓存，删除 {deleted_count} 个文件")
        except Exception as e:
            logger.error(f"清理缓存目录失败: {str(e)}")

        # 可选：重新创建目录以保证后续使用
        os.makedirs(cache_dir, exist_ok=True)

class ThumbnailDownloader:
    def __init__(self, cache_dir, timeout=10):
        self.cache_dir = cache_dir
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update({'User-Agent': 'Mozilla/5.0'})

    def get_thumbnail(self, file_name, source_url) -> Optional[Image.Image]:
        # 获取缩略图（带缓存）
        # 生成缓存文件名
        cache_path = os.path.join(self.cache_dir, f"{hashlib.md5(file_name.encode()).hexdigest()}.jpg")

        # 检查缓存
        if os.path.exists(cache_path):
            try:
                return Image.open(cache_path)
            except Exception as e:
                logger.warning(f"缓存损坏 {file_name}: {str(e)}")
                os.remove(cache_path)

        # 下载图片
        try:
            response = self.session.get(source_url, timeout=self.timeout, stream=True)
            response.raise_for_status()

            # 下载并保存
            with open(cache_path, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)

            return Image.open(cache_path)
        except Exception as e:
            logger.error(f"下载失败 {source_url}: {str(e)}")
            return None

if __name__ == "__main__":
    try:

        # 配置解析
        parser = argparse.ArgumentParser(description="基于ResNet和FAISS的相似图片检索系统")
        subparsers = parser.add_subparsers(dest='mode', help="运行模式", required=True)

        # 构建模式
        build_parser = subparsers.add_parser('build', help="构建特征索引")

        # 查询模式
        query_parser = subparsers.add_parser('query', help="查询相似图片")

        # 加载并验证配置
        config_path = os.path.join(parent_dir, 'config.yaml')
        config = load_config(config_path)
        if not validate_config(config):
            sys.exit(1)

        args = parser.parse_args()

        if args.mode == 'build':
            setup_directories_build(config)
            build_index(config)
        elif args.mode == 'query':
            setup_directories_query(config)
            query_image_interactive(config)

        logger.info("===== 操作成功完成 =====")

    except Exception as e:
        logger.error(f"主程序异常: {str(e)}")
        sys.exit(1)