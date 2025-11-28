import torch
from inference import ResNetCRNN, NUM_CLASS, IMG_H, IMG_W

def export_to_onnx():
    model_path = 'best_model.pth'
    output_onnx = 'captcha_crnn.onnx'
    device = torch.device('cpu') # 导出时通常用CPU即可

    # 1. 加载模型
    model = ResNetCRNN(num_classes=NUM_CLASS).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # 2. 创建一个虚拟输入 (Batch Size, Channel, Height, Width)
    dummy_input = torch.randn(1, 3, IMG_H, IMG_W).to(device)

    # 3. 导出
    print(f"正在导出模型到 {output_onnx} ...")
    torch.onnx.export(
        model,
        dummy_input,
        output_onnx,
        export_params=True,
        opset_version=12,  # 推荐 11 或 12
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
        # 如果你想支持动态 Batch Size (一次传多张)，解开下面这行
        dynamic_axes={'input': {0: 'batch_size'}, 'output': {1: 'batch_size'}}
    )
    print("✅ 导出成功！")

if __name__ == "__main__":
    export_to_onnx()