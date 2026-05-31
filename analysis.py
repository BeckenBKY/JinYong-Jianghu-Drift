# -*- coding: utf-8 -*-
import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'WenQuanYi Micro Hei']  # 用于显示中文
matplotlib.rcParams['axes.unicode_minus'] = False

import jieba
from gensim.models import Word2Vec

# ==================== 配置区 ====================
NOVEL_DIR = "." 
OUTPUT_MODEL_DIR = "word2vec_models"
RESULT_CSV = "jianghu_drift.csv"
RESULT_PNG = "chushi_index.png"
# =================================================

# 11部小说信息
NOVELS_INFO = {
    "书剑恩仇录.txt": ("书剑恩仇录", 1955),
    "碧血剑.txt": ("碧血剑", 1956),
    "射雕英雄传.txt": ("射雕英雄传", 1957),
    "雪山飞狐.txt": ("雪山飞狐", 1959),
    "神雕侠侣.txt": ("神雕侠侣", 1959),
    "飞狐外传.txt": ("飞狐外传", 1960),
    "倚天屠龙记.txt": ("倚天屠龙记", 1961),
    "连城诀.txt": ("连城诀", 1963),
    "天龙八部.txt": ("天龙八部", 1963),
    "侠客行.txt": ("侠客行", 1965),
    "笑傲江湖.txt": ("笑傲江湖", 1967),
}

# 入世/出世种子词集
WORLDLY_WORDS = [
    "天下", "江湖", "大业", "朝廷", "市井", "尘世", "人间",  
    "统领", "英雄", "豪杰", "名声", "地位", "帮派", "门派",  
    "侠", "武", "盗", "贼", "正", "邪", "道",  
    "恩", "怨", "爱", "恨", "情", "仇", "报", 
    "血", "死", "活", "兵", "争", "斗", "义", 
    "钱", "权", "利", "荣", "华", "富", "贵",   
]

RECLUSIVE_WORDS = [
    "天涯", "江海", "小我", "山林", "草野", "古墓", "空门",  
    "放下", "归隐", "出家", "远走", "淡泊", "清净", "逍遥",  
    "孤", "独", "寂", "忘", "荒", "退", "避",  
    "舍", "消", "逝", "解", "散", "冷", "终", 
]

def clean_and_tokenize(filepath):
    """读取一部小说，分词后返回词列表"""
    with open(filepath, 'r', encoding='utf-8') as f:
        text = f.read()
    
    # 去除回目编号保留文字本身
    text = re.sub(r'第[一二三四五六七八九十百千]+回[　\s]*', '', text)
    
    # 添加金庸专有词汇防止切碎
    for w in ["九阴真经", "降龙十八掌", "打狗棒法", "独孤九剑",
              "葵花宝典", "明教", "桃花岛", "光明顶", "黑木崖"]:
        jieba.add_word(w)
    
    words = list(jieba.cut(text))
    # 去除空白字符
    words = [w.strip() for w in words if w.strip() != '']
    return words

def train_models():
    """为每部小说训练Word2Vec模型并保存"""
    os.makedirs(OUTPUT_MODEL_DIR, exist_ok=True)
    for filename, (name, year) in NOVELS_INFO.items():
        filepath = os.path.join(NOVEL_DIR, filename)
        if not os.path.exists(filepath):
            print(f"⚠ 文件不存在：{filepath}，跳过")
            continue
        
        print(f"→ 处理《{name}》（{year}）...")
        words = clean_and_tokenize(filepath)
        # 训练模型：窗口5，向量维度100，最低词频5
        model = Word2Vec(sentences=[words], vector_size=100, window=5,
                         min_count=5, workers=4, epochs=20)
        model_path = os.path.join(OUTPUT_MODEL_DIR, f"{name}.model")
        model.save(model_path)
        print(f"  ✓ 模型已保存：{model_path}，词数：{len(model.wv)}")

def compute_drift():
    """加载模型，计算每部小说的入世/出世强度和出世指数"""
    results = []
    for filename, (name, year) in NOVELS_INFO.items():
        model_path = os.path.join(OUTPUT_MODEL_DIR, f"{name}.model")
        if not os.path.exists(model_path):
            print(f"⚠ 模型不存在：{model_path}，跳过")
            continue
        
        model = Word2Vec.load(model_path)
        
        # 获取江湖向量
        if "江湖" not in model.wv:
            print(f"⚠ 《{name}》中未找到“江湖”，跳过")
            continue
        vec_jianghu = model.wv["江湖"]
        
        # 入世相似度
        sim_worldly = []
        for w in WORLDLY_WORDS:
            if w in model.wv:
                sim = model.wv.cosine_similarities(vec_jianghu, [model.wv[w]])[0]
                sim_worldly.append(sim)
        avg_worldly = np.mean(sim_worldly) if sim_worldly else 0.0
        
        # 出世相似度
        sim_reclusive = []
        for w in RECLUSIVE_WORDS:
            if w in model.wv:
                sim = model.wv.cosine_similarities(vec_jianghu, [model.wv[w]])[0]
                sim_reclusive.append(sim)
        avg_reclusive = np.mean(sim_reclusive) if sim_reclusive else 0.0
        
        # 出世指数：出世强度 / (入世强度 + 出世强度)
        total = avg_worldly + avg_reclusive
        reclusive_index = avg_reclusive / total if total > 0 else 0.5
        
        results.append({
            "小说": name,
            "年份": year,
            "入世强度": round(avg_worldly, 4),
            "出世强度": round(avg_reclusive, 4),
            "出世指数": round(reclusive_index, 4)
        })
        print(f"《{name}》出世指数：{reclusive_index:.4f}")
    
    df = pd.DataFrame(results)
    df = df.sort_values("年份")
    df.to_csv(RESULT_CSV, index=False, encoding='utf-8-sig')
    print(f"\n结果已保存至 {RESULT_CSV}")
    return df

def plot_drift(df):
    """绘制出世指数随时间变化的折线图"""
    plt.figure(figsize=(12, 6))
    
    # 按年份排序
    df_sorted = df.sort_values("年份")
    years = df_sorted["年份"].tolist()
    indices = df_sorted["出世指数"].tolist()
    names = df_sorted["小说"].tolist()
    
    plt.plot(years, indices, marker='o', linewidth=2, markersize=8, color='#2c3e50')
    
    # 标注每部小说名称
    for x, y, name in zip(years, indices, names):
        offset = 0.01
        plt.text(x, y + offset, name, ha='center', fontsize=9,
                 bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.7))
    
    plt.xlabel("创作年份", fontsize=13)
    plt.ylabel("出世指数", fontsize=13)
    plt.title("金庸小说中江湖语义的出世指数演变（1955-1967）", fontsize=15, fontweight='bold')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.ylim(0, 1)
    plt.tight_layout()
    plt.savefig(RESULT_PNG, dpi=200)
    plt.show()
    print(f"图表已保存至 {RESULT_PNG}")

if __name__ == "__main__":
    print("=== 第一步：训练Word2Vec模型 ===")
    train_models()
    
    print("\n=== 第二步：计算语义漂移指数 ===")
    df = compute_drift()
    
    print("\n=== 第三步：绘制出世指数曲线 ===")
    plot_drift(df)
    
    print("\n全部完成！现在可以查看 CSV 数据和图表。")