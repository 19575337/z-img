import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import gc
import torch
from diffusers import ZImagePipeline

MODEL_PATH = r"C:/models"

print("Clearing CUDA cache...")
torch.cuda.empty_cache()
gc.collect()

print("Loading pipeline with bfloat16...")
pipe = ZImagePipeline.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.bfloat16,
)

print("Enabling sequential CPU offload...")
pipe.enable_sequential_cpu_offload()

prompt = """极度详细、复杂的心理知识科普海报插画，主题"大脑气象站"。一个超现实的巨大人头侧面剖面图，内部变成了一个繁忙的、魔法般的气象观测站。头部内部动态存在多个不同的天气区域：明亮晴朗的区域有灯塔和金色光芒（快乐），下雨的区域有蓝色泪滴云朵和打伞的小人（悲伤），风暴区域有红色闪电和旋转的风力发电机（愤怒），宁静的星空区域有发光的月亮和平静的水面（平静）。

画中有4个中学生气象观测员，每个人外貌、发型、服装完全不同：
第一个：短发女生，红色外套，站在梯子上手握方向盘形状的控制杆；
第二个：戴帽子的男生，蓝色背心，弯腰在笔记本上认真写字记录；
第三个：长发女生，黄色裙子，背着喷气背包在空中飞翔挥手；
第四个：黑色卷发男生，绿色外套，双手举着放大镜仔细观察。

发光的中文文字标签清晰锐利。大字号的漂浮发光中文标语醒目地位于画面顶部中央："允许天气发生，接受内心阴晴"。左侧标注"快乐是万里晴空"，右下方标注"愤怒是释放能量的雷电"，底部标注"气象小贴士: 别怕风浪，做自己心情的观测员"。皮克斯3D动画风格与复杂的超现实主义结合，体积光，丰富鲜艳与柔和交织的色彩，心理治愈氛围，A3海报竖版排版，顶部大面积留白用于主标题，杰作，极其丰富的细节"""

print("\nGenerating 1152x1152 with 16 steps...")
result = pipe(
    prompt=prompt,
    height=1152,
    width=1152,
    num_inference_steps=16,
    guidance_scale=0.0,
)

print("\n--- Result ---")
import numpy as np
image = result.images[0]
arr = np.array(image)
print(f"Image - Shape: {arr.shape}, Min: {arr.min()}, Max: {arr.max()}, Mean: {arr.mean()}")

image.save("C:/brain_weather_station.png")
print("Saved C:/brain_weather_station.png")