from fastapi import FastAPI, File, UploadFile
import uvicorn
import onnxruntime as ort
import numpy as np
from PIL import Image
import io

# ================= 配置 =================
ONNX_MODEL_PATH = 'captcha_crnn.onnx'
ALPHABET = '0123456789abcdefghijklmnopqrstuvwxyz'
BLANK_IDX = len(ALPHABET)
IMG_H = 50
IMG_W = 150

app = FastAPI(title="验证码识别服务")

# 全局加载模型（只加载一次，预热）
print("正在加载 ONNX 模型...")
session = ort.InferenceSession(ONNX_MODEL_PATH, providers=['CPUExecutionProvider'])
input_name = session.get_inputs()[0].name
output_name = session.get_outputs()[0].name
print("✅ 模型加载完成")

# ================= 辅助函数 =================
def preprocess(image_bytes):
    """ 将二进制流转换为模型输入的 Numpy 数组 """
    try:
        img = Image.open(io.BytesIO(image_bytes)).convert('RGB')
        img = img.resize((IMG_W, IMG_H), Image.BILINEAR)
        
        img_data = np.array(img, dtype=np.float32)
        img_data /= 255.0
        
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        img_data = (img_data - mean) / std
        
        img_data = img_data.transpose(2, 0, 1)
        img_data = np.expand_dims(img_data, axis=0) # [1, C, H, W]
        return img_data
    except Exception as e:
        print(f"预处理错误: {e}")
        return None

def decode(logits):
    """ CTC 解码 """
    probs = np.squeeze(logits)
    preds = np.argmax(probs, axis=1)
    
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

# ================= 接口定义 =================

@app.get("/")
def home():
    return {"status": "running", "model": "ResNet-CRNN-ONNX"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    # 1. 读取文件流
    image_bytes = await file.read()
    
    # 2. 预处理
    input_tensor = preprocess(image_bytes)
    if input_tensor is None:
        return {"error": "Invalid image format"}
    
    # 3. 推理 (ONNX)
    # 这里的 run 是 CPU 计算，耗时约 4-5ms
    outputs = session.run([output_name], {input_name: input_tensor})
    
    # 4. 解码
    result_text = decode(outputs[0])
    
    return {
        "filename": file.filename,
        "result": result_text,
        "success": True
    }

if __name__ == "__main__":
    # 启动服务，监听 8000 端口
    uvicorn.run(app, host="0.0.0.0", port=8000)