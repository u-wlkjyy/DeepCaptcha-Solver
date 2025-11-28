
# DeepCaptcha-Solver: 轻量级端到端不定长序列识别网络

[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Framework](https://img.shields.io/badge/PyTorch-2.0-ee4c2c.svg)](https://pytorch.org/)
[![Inference](https://img.shields.io/badge/ONNX-Runtime-blue)](https://onnxruntime.ai/)
[![Deployment](https://img.shields.io/badge/FastAPI-Ready-009688.svg)](https://fastapi.tiangolo.com/)

## 📖 项目摘要 (Abstract)

**DeepCaptcha-Solver** 是一个高性能、生产就绪的深度学习解决方案，专为不定长序列识别任务（如验证码识别）设计。该架构采用了截断的 **ResNet-50** 作为特征提取器，结合 **BiLSTM** 进行上下文序列建模，并使用 **CTC (Connectionist Temporal Classification)** 损失函数实现端到端的无分割训练。

本项目引入了多项工程优化——包括**内存数据缓存 (In-Memory Caching)**、**自动混合精度训练 (AMP)** 以及 **ONNX 量化推理**，从而在标准 CPU 硬件上实现了 **<5ms** 的推理延迟和 **99.8%** 的识别准确率。

## 🏗 方法论与架构 (Methodology)

系统架构遵循经典的 CRNN 范式，但针对小尺寸图像（$50 \times 150$）进行了特定的轻量化改进：

1.  **特征提取 (Feature Extraction)**: 
    *   采用定制化的 ResNet-50 变体，仅保留前两个 Stage (Stem + Layer1 + Layer2)。
    *   该设计在显著降低计算复杂度的同时，保留了足够的感受野以区分形似字符。
    *   特征图变换逻辑：$(B, C, H, W) \rightarrow (W, B, C \times H)$。
2.  **序列建模 (Sequence Modeling)**:
    *   利用双向 LSTM (BiLSTM) 同时捕捉序列的前向和后向语义依赖。
3.  **转录解码 (Transcription)**:
    *   通过线性投影层和 CTC Loss，解决了输入图像宽度与输出字符长度不对应的对齐问题。

## 📊 性能基准 (Benchmarks)

在包含 50,000 个样本（数字 + 小写字母）的合成数据集上进行的测试结果：

| 硬件平台 | 推理引擎 | 精度模式 | Batch Size | 单次延迟 (ms/img) | 准确率 (Accuracy) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| NVIDIA RTX 3090 | PyTorch (CUDA) | Mixed | 1 | ~3.1 ms | 99.82% |
| Apple M2 Pro | PyTorch (MPS) | FP32 | 1 | ~8.0 ms | 99.80% |
| **Intel Xeon / M2** | **ONNX Runtime (CPU)** | **FP32** | **1** | **~4.5 ms** | **99.80%** |

## 🛠️ 安装说明 (Installation)

### 环境要求
*   Python 3.8+
*   CUDA 11.x (可选，用于 GPU 训练加速)

### 部署步骤
```bash
git clone https://github.com/u-wlkjyy/DeepCaptcha-Solver.git
cd DeepCaptcha-Solver
pip install -r requirements.txt
```

## 📖 使用指南 (Usage Guide)

### 1. 数据生成 (Data Generation)
利用多进程生成器构建带有多种增强风格（噪点、干扰线、扭曲、模糊）的合成数据集，以提升模型鲁棒性。

```bash
# 使用 8 个 CPU 核心生成 5 万条数据
python captcha_generate.py --count 50000 --output ./sample --workers 8
```
> **提示**: 建议在 `fonts/` 目录下放入多种 `.ttf` 字体文件以增加样本多样性。

### 2. 模型训练 (Model Training)
运行优化后的训练脚本。支持 AMP 混合精度、早停机制 (Early Stopping) 和内存缓存。

```bash
python train.py
```
*   **模型保存**: 验证集 Loss 最低的模型将自动保存至 `checkpoints/best_model.pth`。
*   **可视化**: 通过 `tqdm` 实时展示训练进度与指标。

### 3. 评估与测试 (Evaluation)
对验证集或测试集进行批量评估，并导出错误案例以便分析。

```bash
python test_batch.py
```

### 4. ONNX 导出 (Model Export)
将 PyTorch 模型导出为 ONNX 格式，以便在 CPU/边缘设备上进行加速推理。

```bash
python export_onnx.py
```
*输出文件: `captcha_crnn.onnx`*

### 5. 服务部署 (Deployment)
启动基于 FastAPI 和 ONNX Runtime 的高性能微服务。

```bash
python server.py
```
*   **API 文档**: 访问 `http://127.0.0.1:8000/docs` 进行在线调试。
*   **调用示例**:
    ```bash
    curl -X POST -F "file=@sample/test.png" http://127.0.0.1:8000/predict
    ```

## 📂 项目结构

*   `train.py`: 核心训练脚本（包含性能优化策略）。
*   `inference.py`: 轻量级 PyTorch 推理接口。
*   `export_onnx.py`: 模型格式转换工具。
*   `server.py`: FastAPI 后端服务代码。
*   `captcha_generate.py`: 多进程数据生成工具。
*   `sample/`: 数据集存储目录。

## 🤝 致谢 (Acknowledgments)

我们向以下基础架构的作者及开源社区致以诚挚的谢意：
*   **CRNN**: Shi, B., Bai, X., & Yao, C.
*   **ResNet**: He, K., Zhang, X., Ren, S., & Sun, J.
*   **PyTorch** & **ONNX Runtime** 开发团队
*   **Gemini**: Google Gemini

