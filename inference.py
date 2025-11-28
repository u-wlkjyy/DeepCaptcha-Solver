import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import os

# ================= 配置 =================
# 必须与训练时完全一致
ALPHABET = '0123456789abcdefghijklmnopqrstuvwxyz'
IMG_H = 50
IMG_W = 150
NUM_CLASS = len(ALPHABET) + 1
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ================= 模型结构 (必须保留) =================
class Bottleneck(nn.Module):
    expansion = 4
    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super(Bottleneck, self).__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, planes * self.expansion, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)
        out = self.conv3(out)
        out = self.bn3(out)
        if self.downsample is not None:
            residual = self.downsample(x)
        out += residual
        out = self.relu(out)
        return out

class ResNetCRNN(nn.Module):
    def __init__(self, num_classes):
        super(ResNetCRNN, self).__init__()
        self.inplanes = 64
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(Bottleneck, 64, 3, stride=1)
        self.layer2 = self._make_layer(Bottleneck, 128, 4, stride=2)
        self.bn_last = nn.BatchNorm2d(512)
        self.relu_last = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(0.7)
        self.rnn_input_size = 512 * 7 
        self.lstm = nn.LSTM(self.rnn_input_size, 100, bidirectional=True, batch_first=False)
        self.fc = nn.Linear(200, num_classes)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    def _make_layer(self, block, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes * block.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * block.expansion),
            )
        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample))
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes))
        return nn.Sequential(*layers)
    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.bn_last(x)
        x = self.relu_last(x)
        x = self.dropout(x)
        b, c, h, w = x.size()
        x = x.permute(3, 0, 1, 2)
        x = x.reshape(w, b, c * h)
        self.lstm.flatten_parameters()
        x, _ = self.lstm(x)
        x = self.fc(x)
        return x.log_softmax(2)

# ================= 封装好的识别类 =================
class CaptchaRecognizer:
    def __init__(self, model_path):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = ResNetCRNN(num_classes=NUM_CLASS).to(self.device)
        
        # 加载权重
        if os.path.exists(model_path):
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
            print(f"✅ 模型加载成功: {model_path}")
        else:
            raise FileNotFoundError(f"找不到模型文件: {model_path}")
            
        self.model.eval()
        
        # 预处理
        self.transform = transforms.Compose([
            transforms.Resize((IMG_H, IMG_W)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def predict(self, image_source):
        """
        image_source: 可以是图片路径(str)，也可以是 PIL Image 对象
        """
        if isinstance(image_source, str):
            img = Image.open(image_source).convert('RGB')
        else:
            img = image_source.convert('RGB')
            
        img_tensor = self.transform(img).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            preds = self.model(img_tensor)
            result = self._decode(preds)
        return result

    def _decode(self, logits):
        preds = logits.argmax(2).detach().cpu().numpy()
        seq = preds[:, 0] # 取第一个batch
        collapsed = []
        last_char = -1
        for char_idx in seq:
            if char_idx == len(ALPHABET): # Blank
                last_char = -1
                continue
            if char_idx != last_char:
                collapsed.append(ALPHABET[char_idx])
            last_char = char_idx
        return "".join(collapsed)

# ================= 调用示例 =================
if __name__ == "__main__":
    # 初始化 (只做一次)
    recognizer = CaptchaRecognizer('./checkpoints/best_model.pth')
    
    # 预测
    test_img = './sample/2b7p_sample.png'  # 换成你的图片路径
    if os.path.exists(test_img):
        text = recognizer.predict(test_img)
        print(f"识别结果: {text}")