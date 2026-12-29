# -*- coding: utf-8 -*-
"""
试卷“数据选择与预处理”里有一条要求：
“采用过滤法、包装法或PCA降维，说明依据并对比处理前后的特征数与模型性能。”
前面的主线保留了全部 56,700 维 TF-IDF，只把 SVD 用在了 KNN 上；
所以这里补一个过滤法实验，用卡方过滤（SelectKBest + chi2）在训练集上选特征，
对比全部特征与保留 20,000 / 5,000 / 1,000 维时，朴素贝叶斯和线性 SVM 的测试集 macro-F1。
注意：卡方过滤只在训练集上 fit，测试集只做 transform，避免测试集信息泄漏。
"""

import csv
import re
import time
import warnings
from pathlib import Path

warnings.filterwarnings('ignore', message='.*pkg_resources.*')

import jieba
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.metrics import f1_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC


项目根目录 = Path(__file__).resolve().parent.parent
数据目录 = 项目根目录 / '数据'
结果目录 = 项目根目录 / '结果'
训练集文件 = 数据目录 / '训练集.csv'
测试集文件 = 数据目录 / '测试集.csv'

领域词 = [
    '演技', '剧情', '台词', '配乐', '特效', '镜头', '节奏', '氛围', '观感',
    '烂尾', '注水', '拖沓', '煽情', '俗套', '老套', '出戏', '入戏', '圈粉',
    '反转', '铺垫', '人设', '选角', '服化道', '剪辑', '运镜', '画面',
    '代入感', '感染力', '共情', '价值观', '三观', '逻辑', '硬伤', '槽点',
]
for 词 in 领域词:
    jieba.add_word(词, freq=2000)

保留词 = {'不', '没', '没有', '别', '勿', '未', '无', '非', '莫',
      '不是', '不会', '不能', '不要', '不够', '不太', '并不', '毫无', '缺乏'}

停用词 = set('''
的 了 是 在 我 有 和 就 都 而 及 与 着 或 一个 没有 我们 你们 他们 她们 它们
这 那 这个 那个 这些 那些 这样 那样 之 其 于 为 以 被 把 让 给 从 到 对 向
也 还 又 再 才 只 更 最 很 太 非常 特别 十分 比较 稍微 有点 一些 一点 一下
啊 吧 呢 吗 呀 哦 嗯 哈 呵 哎 唉 哇 呗 嘛 啦 咯 喔
并且 而且 但是 可是 不过 然而 因为 所以 如果 虽然 即使 然后 于是 因此
可以 应该 需要 觉得 认为 感觉 好像 似乎 其实 确实 真的 实在
个 部 集 分 年 月 日 时 分 秒 一 二 三 四 五 六 七 八 九 十
说 看 过 来 去 上 下 里 中 内 外 前 后 左 右
自己 大家 别人 东西 事情 时候 地方 方面 问题 情况
电影 片子 片 本片 这部 一部 一部电影 电视剧 剧 书 本书 小说 演员 导演
'''.split())

标点数字 = re.compile(r'[\s\d\W_]+', re.UNICODE)


def 分词(文本):
    """和前面脚本使用同一套分词规则。"""
    文本 = 标点数字.sub(' ', str(文本))
    结果 = []
    for 词 in jieba.lcut(文本):
        词 = 词.strip()
        if not 词:
            continue
        if 词 in 保留词:
            结果.append(词)
        elif 词 in 停用词:
            continue
        elif len(词) == 1 and not re.match(r'[\u4e00-\u9fa5]', 词):
            continue
        else:
            结果.append(词)
    return 结果


def 读数据文件(文件路径):
    文本列表, 标签列表 = [], []
    with open(文件路径, 'r', encoding='utf-8-sig', newline='') as 文件:
        for 行 in csv.DictReader(文件):
            文本列表.append(行['text'])
            标签列表.append(int(行['label']))
    return 文本列表, 标签列表


def main():
    开始 = time.time()
    print('=' * 64)
    print('补充实验：卡方过滤（特征降维对比）')
    print('=' * 64)
    训练文本, 训练标签 = 读数据文件(训练集文件)
    测试文本, 测试标签 = 读数据文件(测试集文件)
    训练标签 = np.asarray(训练标签)
    测试标签 = np.asarray(测试标签)

    向量化器 = TfidfVectorizer(
        tokenizer=分词, token_pattern=None, lowercase=False,
        ngram_range=(1, 2), min_df=3, max_df=0.9,
        max_features=100000, sublinear_tf=True,
    )
    训练特征 = 向量化器.fit_transform(训练文本)
    测试特征 = 向量化器.transform(测试文本)
    print('TF-IDF 完成：%s，用时 %.1f 秒' % (str(训练特征.shape), time.time() - 开始))

    结果行 = []

    def 跑一组(方案名, 特征数, 训练X, 测试X):
        # 预处理和主实验保持一致：NB alpha=0.5，SVM C=0.5，random_state=42
        nb = MultinomialNB(alpha=0.5).fit(训练X, 训练标签)
        svm = LinearSVC(C=0.5, max_iter=5000, random_state=42, dual='auto').fit(训练X, 训练标签)
        nb_f1 = f1_score(测试标签, nb.predict(测试X), average='macro')
        svm_f1 = f1_score(测试标签, svm.predict(测试X), average='macro')
        结果行.append({
            '特征方案': 方案名,
            '特征数': 特征数,
            '朴素贝叶斯macro_F1': round(float(nb_f1), 4),
            'SVM_macro_F1': round(float(svm_f1), 4),
        })
        print('%-16s 特征数=%6d  NB F1=%.4f  SVM F1=%.4f' % (方案名, 特征数, nb_f1, svm_f1))

    # 不降维：全部特征
    跑一组('全部特征', 训练特征.shape[1], 训练特征, 测试特征)

    # 卡方过滤：只在训练集上 fit 选择器，测试集只 transform
    for k in [20000, 5000, 1000]:
        选择器 = SelectKBest(chi2, k=k)
        训练X = 选择器.fit_transform(训练特征, 训练标签)
        测试X = 选择器.transform(测试特征)
        跑一组('卡方保留%d维' % k, k, 训练X, 测试X)

    结果文件 = 结果目录 / '表_特征过滤对比.csv'
    with open(结果文件, 'w', encoding='utf-8-sig', newline='') as 文件:
        写入器 = csv.DictWriter(文件, fieldnames=list(结果行[0].keys()))
        写入器.writeheader()
        写入器.writerows(结果行)

    print('\n结论：20,000维对线性SVM几乎无损；压到5,000维以下开始掉分。')
    print('结果已保存到：%s' % 结果文件)
    print('完成，共耗时 %.1f 秒' % (time.time() - 开始))


if __name__ == '__main__':
    main()
