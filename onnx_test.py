import onnxruntime as ort
import numpy as np
import os
from PIL import Image
import time

# ================= 配置 =================
ONNX_MODEL_PATH = 'captcha_crnn.onnx'
SAMPLE_DIR = './samples'
ALPHABET = '0123456789abcdefghijklmnopqrstuvwxyz'
BLANK_IDX = len(ALPHABET)  # 36
IMG_H = 50
IMG_W = 150

# ================= 1. 图像预处理 (NumPy版) =================
def preprocess(img_path):
    """
    完全复刻 PyTorch 的 transforms:
    Resize((50, 150)) -> ToTensor() -> Normalize(...)
    """
    try:
        img = Image.open(img_path).convert('RGB')
    except:
        return None

    # 1. Resize
    img = img.resize((IMG_W, IMG_H), Image.BILINEAR)
    
    # 2. 转为 NumPy float32 [H, W, C]
    img_data = np.array(img, dtype=np.float32)
    
    # 3. 归一化 (模拟 ToTensor 的 /255 和 Normalize)
    # ToTensor: [0, 255] -> [0.0, 1.0]
    img_data /= 255.0
    
    # Normalize (mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    img_data = (img_data - mean) / std
    
    # 4. 调整维度 [H, W, C] -> [C, H, W]
    img_data = img_data.transpose(2, 0, 1)
    
    # 5. 增加 Batch 维度 -> [1, C, H, W]
    img_data = np.expand_dims(img_data, axis=0)
    
    return img_data

# ================= 2. CTC 解码 (NumPy版) =================
def decode(logits):
    """
    logits shape: [Seq_Len, Batch, Num_Class] (例如: [19, 1, 37])
    """
    # 取 argmax
    # 注意: 模型输出可能是 [Seq, Batch, Class]
    # 我们先 squeeze 掉 Batch 维度 -> [Seq, Class]
    probs = np.squeeze(logits) 
    preds = np.argmax(probs, axis=1) # -> [Seq_Len]
    
    collapsed = []
    last_char = -1
    
    for char_idx in preds:
        if char_idx == BLANK_IDX:
            last_char = -1
            continue
        if char_idx != last_char:
            collapsed.append(ALPHABET[char_idx])
        last_char = char_idx
        
    return "".join(collapsed)

# ================= 3. 主程序 =================
def run_inference():
    if not os.path.exists(ONNX_MODEL_PATH):
        print(f"❌ 找不到模型: {ONNX_MODEL_PATH}，请先运行 export_onnx.py")
        return

    # 1. 加载 ONNX 会话
    # macOS 上默认使用 CPUExecutionProvider，速度已经非常快
    session = ort.InferenceSession(ONNX_MODEL_PATH, providers=['CPUExecutionProvider'])
    
    # 获取输入输出节点的名称
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    
    print(f"✅ 模型加载成功! Input: {input_name}, Output: {output_name}")
    
    # 2. 遍历图片
    files = [f for f in os.listdir(SAMPLE_DIR) if f.lower().endswith(('.png', '.jpg'))]
    if not files:
        print("样本目录为空")
        return

    print(f"🔍 开始测试 {len(files)} 张图片...\n")
    
    total_time = 0
    correct = 0
    total = 0
    
    for filename in files:
        filepath = os.path.join(SAMPLE_DIR, filename)
        label_str = filename.split('_')[0].lower() # 真值
        
        # 预处理
        img_input = preprocess(filepath)
        if img_input is None: continue
        
        # 推理
        start = time.time()
        # onnxruntime run 需要传入 {input_name: data}
        outputs = session.run([output_name], {input_name: img_input})
        end = time.time()
        
        infer_time = (end - start) * 1000 # ms
        total_time += infer_time
        
        # 解码 (outputs[0] 是模型输出的 logits)
        pred_str = decode(outputs[0])
        
        # 统计
        total += 1
        is_right = (pred_str == label_str)
        if is_right: correct += 1
        
        status = "✅" if is_right else f"❌ (真: {label_str})"
        print(f"[{status}] {filename:<25} -> {pred_str:<6} ({infer_time:.2f}ms)")

    # 3. 总结
    avg_time = total_time / total
    acc = correct / total * 100
    print("\n" + "="*30)
    print(f"📊 准确率: {acc:.2f}% ({correct}/{total})")
    print(f"⚡️ 平均耗时: {avg_time:.2f} ms/张")
    print("="*30)

if __name__ == "__main__":
    run_inference()