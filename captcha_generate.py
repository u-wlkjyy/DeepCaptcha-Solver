import os
import random
import string
import argparse
import hashlib
import time
from multiprocessing import Pool, cpu_count
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from captcha.image import ImageCaptcha
from tqdm import tqdm

# ================= 配置 =================
CONFIG = {
    'width': 150,
    'height': 50,
    'char_set': '0123456789abcdefghijklmnopqrstuvwxyz',
    'length': 4,              # 验证码长度
    'font_dir': './fonts',    # 字体文件夹 (如果没有会自动使用默认)
}

# ================= 辅助函数 =================

def get_fonts(font_dir):
    """ 获取字体路径列表 """
    if not os.path.exists(font_dir):
        return None
    fonts = [os.path.join(font_dir, f) for f in os.listdir(font_dir) if f.lower().endswith(('.ttf', '.otf'))]
    return fonts if len(fonts) > 0 else None

def random_text(length=4):
    return ''.join(random.choices(CONFIG['char_set'], k=length))

def get_filename(text):
    """ 生成格式: label_hash.png """
    md5_hash = hashlib.md5(f"{text}_{time.time()}_{random.random()}".encode()).hexdigest()
    return f"{text}_{md5_hash}.png"

# ================= 风格生成器 =================

class StyleGenerator:
    def __init__(self, fonts=None):
        self.width = CONFIG['width']
        self.height = CONFIG['height']
        # 使用 captcha 库作为基础生成器
        self.generator = ImageCaptcha(width=self.width, height=self.height, fonts=fonts)
        
    def _base_image(self, text):
        """ 生成基础扭曲文字图片 """
        return self.generator.generate_image(text)

    def style_standard(self, text):
        """ 风格1: 标准 (captcha库默认风格，带网格和线条) """
        return self._base_image(text)

    def style_heavy_noise(self, text):
        """ 风格2: 椒盐噪点 (模拟低质量图片) """
        img = self._base_image(text)
        draw = ImageDraw.Draw(img)
        # 添加大量噪点
        for _ in range(int(self.width * self.height * 0.05)): # 5% 噪点
            x = random.randint(0, self.width - 1)
            y = random.randint(0, self.height - 1)
            draw.point((x, y), fill=(random.randint(0, 100), random.randint(0, 100), random.randint(0, 100)))
        return img

    def style_interference_line(self, text):
        """ 风格3: 强干扰线 (模拟划线验证码) """
        img = self._base_image(text)
        draw = ImageDraw.Draw(img)
        
        # 画 3-5 条随机干扰线
        for _ in range(random.randint(3, 5)):
            start = (random.randint(0, self.width), random.randint(0, self.height))
            end = (random.randint(0, self.width), random.randint(0, self.height))
            draw.line([start, end], fill='black', width=2)
        
        return img

    def style_blur(self, text):
        """ 风格4: 模糊/平滑 (模拟失焦) """
        img = self._base_image(text)
        # 随机选择模糊滤镜
        return img.filter(ImageFilter.SMOOTH)

    def generate_random(self):
        """ 随机选择一种风格生成 """
        text = random_text(CONFIG['length'])
        
        # 随机选择风格算法
        styles = [
            self.style_standard, 
            self.style_heavy_noise, 
            self.style_interference_line,
            self.style_blur
        ]
        chosen_style = random.choice(styles)
        
        image = chosen_style(text)
        
        # 确保图片尺寸严格匹配 (防止 captcha 库可能的偏差)
        if image.size != (self.width, self.height):
            image = image.resize((self.width, self.height), Image.ANTIALIAS)
            
        return text, image

# ================= 多线程执行逻辑 =================

def worker(args):
    """ 单个工作线程 """
    output_dir, count, fonts = args
    gen = StyleGenerator(fonts)
    
    local_count = 0
    while local_count < count:
        text, img = gen.generate_random()
        filename = get_filename(text)
        save_path = os.path.join(output_dir, filename)
        img.save(save_path)
        local_count += 1
    return local_count

def main():
    parser = argparse.ArgumentParser(description="验证码数据集生成器")
    parser.add_argument('--count', type=int, default=10000, help='生成总数量')
    parser.add_argument('--output', type=str, default='./sample_generated', help='输出目录')
    parser.add_argument('--workers', type=int, default=cpu_count(), help='使用的CPU线程数')
    args = parser.parse_args()

    # 1. 创建目录
    if not os.path.exists(args.output):
        os.makedirs(args.output)
        print(f"创建目录: {args.output}")

    # 2. 加载字体
    # 建议在当前目录下建一个 fonts 文件夹，放入 .ttf 文件
    fonts = get_fonts(CONFIG['font_dir'])
    if fonts:
        print(f"已加载 {len(fonts)} 个外部字体: {[os.path.basename(f) for f in fonts]}")
    else:
        print("⚠️ 未找到外部字体，使用默认字体 (建议在 ./fonts 下放入 ttf 文件以增加多样性)")

    # 3. 分配任务
    print(f"开始生成 {args.count} 张验证码 (使用 {args.workers} 线程)...")
    
    pool = Pool(args.workers)
    images_per_worker = args.count // args.workers
    remainder = args.count % args.workers
    
    tasks = []
    for i in range(args.workers):
        # 最后一个线程处理剩余的零头
        num = images_per_worker + (remainder if i == args.workers - 1 else 0)
        tasks.append((args.output, num, fonts))

    # 4. 执行并显示进度
    start_time = time.time()
    results = []
    
    # 使用 tqdm 监控多进程比较麻烦，这里简单处理：等所有进程结束
    # 如果想看实时进度，可以用 pool.imap_unordered
    
    pbar = tqdm(total=args.count, unit="img")
    
    for _ in pool.imap_unordered(worker, tasks):
        pass
        
    pbar.update(args.count)
    pbar.close()
    
    pool.close()
    pool.join()

    end_time = time.time()
    print(f"\n✅ 生成完成！")
    print(f"耗时: {end_time - start_time:.2f}s")
    print(f"输出目录: {args.output}")
    print(f"生成速度: {args.count / (end_time - start_time):.0f} img/s")

if __name__ == "__main__":
    main()