import torch
import torch.nn as nn
from torchvision.models import resnet50
import os

class FeatureExtractor:
    def __init__(self, weights_path=None):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = self._init_model(weights_path)
        self.model.eval()
        self.model.to(self.device)

    def _init_model(self, weights_path):
        # 创建基础模型
        model = resnet50(weights=None)  # 先创建空模型

        # 修改网络结构：移除最后一层全连接层
        model.fc = nn.Identity()

        # 加载权重
        if weights_path:
            if not os.path.exists(weights_path):
                raise FileNotFoundError(f"ResNet权重文件未找到：{weights_path}")
            state_dict = torch.load(weights_path, map_location='cpu', weights_only=True)
            model.load_state_dict(state_dict, strict=False)
        else:
            model_path = 'models/resnet50-weights/resnet50-11ad3fa6.pth'  # 指定位置的模型文件路径
            if not os.path.exists(model_path):
                raise FileNotFoundError(f"ResNet权重文件未找到：{model_path}")
            state_dict = torch.load(model_path, map_location='cpu', weights_only=True)
            model.load_state_dict(state_dict, strict=False)

        return model

    def extract(self, image_tensor):
        # 添加批次维度（如果是单张图片）
        if image_tensor.dim() == 3:
            image_tensor = image_tensor.unsqueeze(0)
        # 迁移数据到设备
        image_tensor = image_tensor.to(self.device)
        # 前向传播
        with torch.no_grad():
            features = self.model(image_tensor)
        # 转换为numpy数组
        return features.cpu().numpy().squeeze()

# 往后为单模块测试代码
if __name__ == "__main__":
    import numpy as np
    from torchvision import transforms

    # 测试初始化
    print("测试默认权重初始化...")
    extractor = FeatureExtractor()

    # 测试自定义权重路径（模拟测试）
    try:
        print("\n测试无效权重路径...")
        FeatureExtractor(weights_path="invalid_path.pth")
    except FileNotFoundError as e:
        print(f"正确捕获异常：{e}")

    # 测试特征提取
    print("\n测试特征提取...")
    dummy_input = torch.rand(1, 3, 224, 224)  # 模拟预处理后的输入
    features = extractor.extract(dummy_input)
    print(f"特征向量形状：{features.shape}")
    print(f"特征值范围：({np.min(features):.4f}, {np.max(features):.4f})")

    # 测试真实图片处理
    print("\n测试真实图片处理...")
    from PIL import Image

    img = Image.new('RGB', (256, 256), color='red')  # 创建红色测试图片
    preprocess = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])
    processed_img = preprocess(img).unsqueeze(0)
    features = extractor.extract(processed_img)
    print(f"红色图片特征向量范数：{np.linalg.norm(features):.4f}")