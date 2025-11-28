import os
import random
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from PIL import Image
from tqdm import tqdm
import torch.backends.cudnn as cudnn

# ================= 1. 全局极致性能配置 =================

# 字符集: 0-9 + a-z (共36个)
ALPHABET = '0123456789abcdefghijklmnopqrstuvwxyz'

CONFIG = {
    # --- 硬件与加速 ---
    'device': torch.device('cuda' if torch.cuda.is_available() else 'cpu'),
    'use_amp': True,          # 是否开启混合精度训练 (NVIDIA显卡推荐开启)
    'num_workers': 4,         # CPU 数据加载线程数
    
    # --- 图片参数 ---
    'img_h': 50,
    'img_w': 150,
    
    # --- 训练参数 (已调优) ---
    'batch_size': 128,        # 增大 Batch Size 以占满显卡 (原32 -> 128)
    'lr': 0.001,
    'epochs': 100,
    'patience': 20,           # 早停耐心值
    'val_split': 0.1,         # 10% 验证集
    
    # --- 类别参数 ---
    'num_class': len(ALPHABET) + 1, 
    'blank_label': len(ALPHABET),
    
    # --- 路径 ---
    'sample_dir': './sample',
    'checkpoint_dir': './checkpoints',
    'best_model_path': './checkpoints/best_model.pth',
}

# 开启 cuDNN 自动寻优 (针对固定输入大小加速)
if CONFIG['device'].type == 'cuda':
    cudnn.benchmark = True
    print(f"🚀 CUDA 加速已开启 (AMP: {CONFIG['use_amp']}, Benchmark: True)")
else:
    print("⚠️ 正在使用 CPU 训练，速度可能较慢。")

# ================= 2. 极速数据集 (内存缓存版) =================

class InMemoryDataset(Dataset):
    def __init__(self, root_dir, alphabet, transform=None):
        self.root_dir = root_dir
        self.alphabet = alphabet
        self.transform = transform
        self.char2idx = {char: i for i, char in enumerate(alphabet)}
        
        # 1. 扫描文件
        raw_files = [f for f in os.listdir(root_dir) if f.lower().endswith(('.png', '.jpg'))]
        self.data_cache = []
        
        # 2. 预加载到内存 (IO 瓶颈消除术)
        print(f"📥 正在预加载 {len(raw_files)} 张图片到内存 (请稍候)...")
        for filename in tqdm(raw_files, desc="Caching"):
            file_path = os.path.join(root_dir, filename)
            try:
                # 读取并转 RGB
                with Image.open(file_path) as img:
                    img = img.convert('RGB')
                    # 关键：在这里 copy 一份，断开文件句柄，防止 "Too many open files"
                    img_copy = img.copy() 
                
                # 解析标签
                label_str = filename.split('_')[0].lower()
                label = [self.char2idx.get(c, 0) for c in label_str]
                
                # 存入列表
                self.data_cache.append((img_copy, torch.tensor(label, dtype=torch.long), label_str))
            except Exception:
                continue
        print(f"✅ 预加载完成，有效样本: {len(self.data_cache)}")

    def __len__(self):
        return len(self.data_cache)

    def __getitem__(self, idx):
        # 直接从 RAM 读取，极快
        img, label, label_str = self.data_cache[idx]
        
        if self.transform:
            img = self.transform(img)
            
        return img, label, label_str

# ================= 3. 模型定义 =================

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

# ================= 4. 工具函数 =================

def decode_prediction(logits, alphabet):
    preds = logits.argmax(2).detach().cpu().numpy()
    batch_size = preds.shape[1]
    decoded_strings = []
    for b in range(batch_size):
        seq = preds[:, b]
        collapsed = []
        last_char = -1
        for char_idx in seq:
            if char_idx == CONFIG['blank_label']:
                last_char = -1
                continue
            if char_idx != last_char:
                if char_idx < len(alphabet):
                    collapsed.append(alphabet[char_idx])
            last_char = char_idx
        decoded_strings.append("".join(collapsed))
    return decoded_strings

def calculate_accuracy(predictions, targets):
    correct = sum([1 for p, t in zip(predictions, targets) if p == t])
    return correct / len(targets) if len(targets) > 0 else 0

# ================= 5. 核心逻辑 =================

def train_main():
    if not os.path.exists(CONFIG['sample_dir']):
        print(f"❌ 目录不存在: {CONFIG['sample_dir']}")
        return
    if not os.path.exists(CONFIG['checkpoint_dir']):
        os.makedirs(CONFIG['checkpoint_dir'])

    # --- 数据准备 ---
    transform = transforms.Compose([
        transforms.Resize((CONFIG['img_h'], CONFIG['img_w'])),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # 使用内存缓存 Dataset
    full_dataset = InMemoryDataset(CONFIG['sample_dir'], ALPHABET, transform=transform)
    if len(full_dataset) == 0: return

    val_size = int(len(full_dataset) * CONFIG['val_split'])
    train_size = len(full_dataset) - val_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])
    
    # persistent_workers=True 防止每轮重建进程
    train_loader = DataLoader(train_dataset, batch_size=CONFIG['batch_size'], shuffle=True, 
                              num_workers=CONFIG['num_workers'], persistent_workers=True)
    val_loader = DataLoader(val_dataset, batch_size=CONFIG['batch_size'], shuffle=False, 
                            num_workers=CONFIG['num_workers'], persistent_workers=True)

    # --- 模型与优化器 ---
    model = ResNetCRNN(num_classes=CONFIG['num_class']).to(CONFIG['device'])
    criterion = nn.CTCLoss(blank=CONFIG['blank_label'], zero_infinity=True)
    optimizer = optim.Adam(model.parameters(), lr=CONFIG['lr'])
    
    # 混合精度 Scaler
    scaler = torch.cuda.amp.GradScaler(enabled=CONFIG['use_amp'])

    best_val_loss = float('inf')
    patience_counter = 0

    print(f"🔥 开始训练 | 样本: {len(full_dataset)} | 批次: {CONFIG['batch_size']}")

    for epoch in range(CONFIG['epochs']):
        # --- 训练 ---
        model.train()
        train_loss = 0
        train_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{CONFIG['epochs']}", leave=False)
        
        for images, targets, _ in train_bar:
            images = images.to(CONFIG['device'])
            targets_flat = torch.cat([t for t in targets]).to(CONFIG['device'])
            target_lengths = torch.tensor([len(t) for t in targets], dtype=torch.long)
            input_lengths = torch.full(size=(images.size(0),), fill_value=19, dtype=torch.long)
            
            optimizer.zero_grad()
            
            # 开启混合精度上下文
            with torch.cuda.amp.autocast(enabled=CONFIG['use_amp']):
                log_probs = model(images)
                loss = criterion(log_probs, targets_flat, input_lengths, target_lengths)
            
            # Scaler 反向传播
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            train_loss += loss.item()
            train_bar.set_postfix(loss=loss.item())
        
        avg_train_loss = train_loss / len(train_loader)

        # --- 验证 ---
        model.eval()
        val_loss = 0
        val_acc_list = []
        with torch.no_grad():
            for images, targets, target_strs in val_loader:
                images = images.to(CONFIG['device'])
                targets_flat = torch.cat([t for t in targets]).to(CONFIG['device'])
                target_lengths = torch.tensor([len(t) for t in targets], dtype=torch.long)
                input_lengths = torch.full(size=(images.size(0),), fill_value=19, dtype=torch.long)
                
                # 验证也建议开 autocast 节省显存
                with torch.cuda.amp.autocast(enabled=CONFIG['use_amp']):
                    log_probs = model(images)
                    loss = criterion(log_probs, targets_flat, input_lengths, target_lengths)
                
                val_loss += loss.item()
                preds = decode_prediction(log_probs, ALPHABET)
                val_acc_list.append(calculate_accuracy(preds, target_strs))

        avg_val_loss = val_loss / len(val_loader) if len(val_loader) > 0 else 0
        avg_val_acc = sum(val_acc_list) / len(val_acc_list) if len(val_acc_list) > 0 else 0

        # --- 记录与保存 ---
        tqdm.write(f"Epoch {epoch+1}: Train Loss={avg_train_loss:.4f} | Val Loss={avg_val_loss:.4f} | Val Acc={avg_val_acc*100:.2f}%")
        
        torch.save(model.state_dict(), os.path.join(CONFIG['checkpoint_dir'], 'last_model.pth'))
        
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0
            torch.save(model.state_dict(), CONFIG['best_model_path'])
            tqdm.write(" -> ⭐️ 最佳模型已更新")
        else:
            patience_counter += 1

        # 随机抽查一张
        if (epoch + 1) % 5 == 0 and len(val_dataset) > 0:
            idx = random.randint(0, len(val_dataset) - 1)
            img, _, true_label = val_dataset[idx]
            with torch.no_grad():
                pred = model(img.unsqueeze(0).to(CONFIG['device']))
                pred_label = decode_prediction(pred, ALPHABET)[0]
            tqdm.write(f"   [随机抽查] 真值: {true_label}  ->  预测: {pred_label}")

        if patience_counter >= CONFIG['patience']:
            print(f"\n✋ 触发早停，训练结束。")
            break

    print(f"\n✅ 训练完成。最佳 Loss: {best_val_loss:.4f}")

def test_full_dataset():
    """ 批量测试功能 """
    if not os.path.exists(CONFIG['best_model_path']):
        print("未找到最佳模型文件。")
        return
    print("\n🔎 正在进行全量测试...")
    
    transform = transforms.Compose([
        transforms.Resize((CONFIG['img_h'], CONFIG['img_w'])),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    # 测试时也用内存缓存版
    dataset = InMemoryDataset(CONFIG['sample_dir'], ALPHABET, transform=transform)
    loader = DataLoader(dataset, batch_size=128, shuffle=False, num_workers=4)

    model = ResNetCRNN(num_classes=CONFIG['num_class']).to(CONFIG['device'])
    model.load_state_dict(torch.load(CONFIG['best_model_path'], map_location=CONFIG['device']))
    model.eval()

    total, correct = 0, 0
    errors = []
    
    with torch.no_grad():
        for images, _, target_strs in tqdm(loader, desc="Testing"):
            images = images.to(CONFIG['device'])
            log_probs = model(images)
            preds = decode_prediction(log_probs, ALPHABET)
            
            for p, t in zip(preds, target_strs):
                total += 1
                if p == t: correct += 1
                else: errors.append((t, p))

    print(f"\n🏆 最终准确率: {correct/total*100:.2f}% ({correct}/{total})")
    if errors:
        print("❌ 错误样本 Top 5:")
        for t, p in errors[:5]:
            print(f"   真: {t} | 预测: {p}")

def predict_one(path):
    """ 单张预测 """
    if not os.path.exists(path): return
    model = ResNetCRNN(num_classes=CONFIG['num_class']).to(CONFIG['device'])
    if os.path.exists(CONFIG['best_model_path']):
        model.load_state_dict(torch.load(CONFIG['best_model_path'], map_location=CONFIG['device']))
    else:
        print("请先训练模型！")
        return
    model.eval()
    
    transform = transforms.Compose([
        transforms.Resize((CONFIG['img_h'], CONFIG['img_w'])),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    img = Image.open(path).convert('RGB')
    img_t = transform(img).unsqueeze(0).to(CONFIG['device'])
    with torch.no_grad():
        pred = model(img_t)
        res = decode_prediction(pred, ALPHABET)[0]
    print(f"文件: {os.path.basename(path)} -> 结果: {res}")

if __name__ == "__main__":
    # 1. 训练
    train_main()
    
    # 2. 训练完后想测试，解开下面这行
    # test_full_dataset()
    
    # 3. 预测单张
    # predict_one('./sample/2b7p_xxxxx.png')