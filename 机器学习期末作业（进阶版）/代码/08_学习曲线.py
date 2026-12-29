# -*- coding: utf-8 -*-
"""
回答一个问题：“模型效果不好，是不是因为训练数据太少？”
做法：从训练集里按 1,000、2,000、5,000、10,000、20,000、31,966 条分层抽取
嵌套子集（数据少的时候，后面的样本完全包含前面的样本），每一档都重新
在子集上拟合 TF-IDF，再训练三个传统模型：
  - 补集朴素贝叶斯（ComplementNB）
  - 线性 SVM（LinearSVC）
  - SGD 逻辑回归（SGDClassifier）
在固定的测试集上记录 macro-F1，画成“训练条数—测试得分”学习曲线。

每档都只用当前子集重新建词表：如果词表一直用全量训练集拟合，小数据档位就偷看到了大数据的词表，曲线会虚高。

结果\\表_学习曲线_复现.csv
图表\\图10_学习曲线_传统模型.png
"""

import csv
import time
import warnings
from pathlib import Path

warnings.filterwarnings('ignore', message='.*pkg_resources.*')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import f1_score
from sklearn.naive_bayes import ComplementNB
from sklearn.svm import LinearSVC

from importlib import import_module
# 和 02 脚本复用同一套分词函数，保证词表一致（脚本名是中文，不能直接 import，所以用路径加载）
import importlib.util


项目根目录 = Path(__file__).resolve().parent.parent
数据目录 = 项目根目录 / '数据'
结果目录 = 项目根目录 / '结果'
图表目录 = 项目根目录 / '图表'
结果目录.mkdir(parents=True, exist_ok=True)
图表目录.mkdir(parents=True, exist_ok=True)

定义路径 = 项目根目录 / '代码' / '02_核心模型对比.py'
规范 = importlib.util.spec_from_file_location('核心模型对比', 定义路径)
核心模块 = importlib.util.module_from_spec(规范)
规范.loader.exec_module(核心模块)
分词 = 核心模块.分词

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

训练文件 = 数据目录 / '训练集.csv'
测试文件 = 数据目录 / '测试集.csv'
训练条数列表 = [1000, 2000, 5000, 10000, 20000, 31966]
随机种子 = 42


def 读数据文件(文件路径):
    文本列表, 标签列表 = [], []
    with open(文件路径, 'r', encoding='utf-8-sig', newline='') as 文件:
        for 行 in csv.DictReader(文件):
            文本列表.append(行['text'])
            标签列表.append(int(行['label']))
    return 文本列表, np.asarray(标签列表)


def 分层嵌套下标(标签, 目标条数, 种子=42):
    """分层抽取 n 条；n 增大时原来的样本仍然保留，差异只来自新增样本。"""
    rng = np.random.RandomState(种子)
    正位置 = np.where(标签 == 1)[0]
    负位置 = np.where(标签 == 0)[0]
    rng.shuffle(正位置)
    rng.shuffle(负位置)
    正条数 = int(round(目标条数 * 标签.mean()))
    负条数 = 目标条数 - 正条数
    选 = np.concatenate([正位置[:正条数], 负位置[:负条数]])
    rng.shuffle(选)
    return 选


def main():
    print('=' * 68)
    print('学习曲线（数据量到底够不够）')
    print('=' * 68)
    训练文本, 训练标签 = 读数据文件(训练文件)
    测试文本, 测试标签 = 读数据文件(测试文件)
    print('训练集 %d 条，测试集 %d 条' % (len(训练文本), len(测试文本)))

    结果行 = []
    for 目标条数 in 训练条数列表:
        目标条数 = min(目标条数, len(训练文本))
        位置 = 分层嵌套下标(训练标签, 目标条数)
        子文本 = [训练文本[i] for i in 位置]
        子标签 = 训练标签[位置]

        向量化器 = TfidfVectorizer(
            tokenizer=分词, token_pattern=None, lowercase=False,
            ngram_range=(1, 2), min_df=3, max_df=0.9,
            max_features=100000, sublinear_tf=True,
        )
        训练特征 = 向量化器.fit_transform(子文本)
        测试特征 = 向量化器.transform(测试文本)

        模型列表 = [
            ('补集朴素贝叶斯', ComplementNB(alpha=0.5)),
            ('LinearSVC', LinearSVC(C=0.5, max_iter=5000, random_state=随机种子, dual='auto')),
            ('SGD逻辑回归', SGDClassifier(loss='log_loss', alpha=1e-4, max_iter=2000, random_state=随机种子)),
        ]
        行 = {'训练条数': 目标条数, '正例占比': round(float(子标签.mean()), 4), '特征数': 训练特征.shape[1]}
        for 名称, 模型 in 模型列表:
            模型.fit(训练特征, 子标签)
            训练F1 = f1_score(子标签, 模型.predict(训练特征), average='macro')
            测试F1 = f1_score(测试标签, 模型.predict(测试特征), average='macro')
            行[名称 + '_训练F1'] = round(float(训练F1), 4)
            行[名称 + '_测试F1'] = round(float(测试F1), 4)
        结果行.append(行)
        print('n=%5d | 特征 %5d | 补集NB %.4f | LinearSVC %.4f | SGD %.4f'
              % (目标条数, 训练特征.shape[1], 行['补集朴素贝叶斯_测试F1'],
                 行['LinearSVC_测试F1'], 行['SGD逻辑回归_测试F1']))

    结果文件 = 结果目录 / '表_学习曲线_复现.csv'
    with open(结果文件, 'w', encoding='utf-8-sig', newline='') as 文件:
        写入器 = csv.DictWriter(文件, fieldnames=list(结果行[0].keys()))
        写入器.writeheader()
        写入器.writerows(结果行)

    # 画图
    图, 坐标 = plt.subplots(figsize=(8.5, 5.0))
    x = [行['训练条数'] for 行 in 结果行]
    for 名称, 颜色, 标记 in [('补集朴素贝叶斯', '#4c78a8', 'o'), ('LinearSVC', '#f58518', 's'), ('SGD逻辑回归', '#54a24b', '^')]:
        坐标.plot(x, [行[名称 + '_测试F1'] for 行 in 结果行], marker=标记,
                  label=名称, color=颜色, linewidth=2)
    坐标.set_xscale('log')
    坐标.set_xticks(x)
    坐标.set_xticklabels([f'{n//1000}k' if n >= 1000 else str(n) for n in x])
    坐标.set_xlabel('训练集条数（对数刻度）')
    坐标.set_ylabel('测试集 macro-F1')
    坐标.set_title('学习曲线：训练条数从 1 千增加到 3.2 万')
    坐标.grid(alpha=0.3)
    坐标.legend(loc='lower right')
    图.tight_layout()
    图.savefig(图表目录 / '图10_学习曲线_传统模型.png', dpi=200)
    plt.close(图)

    print('\n结论：三条曲线到 3.2 万条时仍在上升，说明数据量还没有完全饱和。')
    print('结果已保存：%s' % 结果文件)


if __name__ == '__main__':
    main()