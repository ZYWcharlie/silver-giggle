# -*- coding: utf-8 -*-
"""
在同一个训练集/测试集上，比较五个课堂学过的核心分类模型：
1. 多项式朴素贝叶斯（适合 TF-IDF 文本特征）
   —— 对应课堂练习：2026-09-20 朴素贝叶斯
2. 补集朴素贝叶斯（专门缓解类别不均衡）
   —— 对应课堂练习：2026-09-20 朴素贝叶斯的变体
3. KNN（K 近邻）
   —— 对应课堂练习：2026-09-22 knn
4. 决策树
   —— 对应课堂练习：2026-09-24 决策树
5. SVM（线性支持向量机）
   —— 对应课堂练习：2026-11-05 SVM

另外加一个 Dummy（多数类）作为基准，用来说明“只看准确率会被骗”。

原始 TF-IDF 有 56,700 维，KNN 要算每条测试评论和 3 万多条训练评论的距离，
直接算太慢。所以这里先用课堂 11-19 的 SVD 思想，把 TF-IDF 降到 100 维，
再给 KNN 用。其它三个模型仍然用完整的 56,700 维 TF-IDF。

结果\\表_核心模型测试结果.csv      —— 测试集上每个模型的指标
结果\\表_核心模型5折交叉验证.csv   —— 按作品分组的 5 折验证
结果\\表_核心模型混淆矩阵.csv      —— 每个模型的 TP/FP/FN/TN
"""

import csv
import json
import os
import re
import time
import warnings
from pathlib import Path

# 限制 OpenBLAS 线程数，避免 KNN 并行时在 Windows 上弹出线程数过多警告
os.environ.setdefault('OPENBLAS_NUM_THREADS', '24')

# 屏蔽 jieba 在 Python 3.13 下的 pkg_resources 过时提示，不影响程序
warnings.filterwarnings('ignore', message='.*pkg_resources.*')

import jieba
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support, roc_auc_score
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier


项目根目录 = Path(__file__).resolve().parent.parent
数据目录 = 项目根目录 / '数据'
结果目录 = 项目根目录 / '结果'

训练集文件 = 数据目录 / '训练集.csv'
验证集文件 = 数据目录 / '验证集.csv'
测试集文件 = 数据目录 / '测试集.csv'
分组折文件 = 数据目录 / '分组折.json'

结果目录.mkdir(parents=True, exist_ok=True)


领域词 = [
    '演技', '剧情', '台词', '配乐', '特效', '镜头', '节奏', '氛围', '观感',
    '烂尾', '注水', '拖沓', '煽情', '俗套', '老套', '出戏', '入戏', '圈粉',
    '反转', '铺垫', '人设', '选角', '服化道', '剪辑', '运镜', '画面',
    '代入感', '感染力', '共情', '价值观', '三观', '逻辑', '硬伤', '槽点',
]
for 词 in 领域词:
    jieba.add_word(词, freq=2000)

保留词 = {
    '不', '没', '没有', '别', '勿', '未', '无', '非', '莫',
    '不是', '不会', '不能', '不要', '不够', '不太', '并不', '毫无', '缺乏',
}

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

_标点与数字 = re.compile(r'[\s\d\W_]+', re.UNICODE)


def 分词(文本):
    """把一条短评切成词，去掉标点、数字、普通停用词，但保留否定词。"""
    文本 = _标点与数字.sub(' ', str(文本))
    词列表 = []
    for 词 in jieba.lcut(文本):
        词 = 词.strip()
        if not 词:
            continue
        if 词 in 保留词:                 # 否定词优先保留
            词列表.append(词)
            continue
        if 词 in 停用词:                 # 普通虚词丢掉
            continue
        if len(词) == 1 and not re.match(r'[\u4e00-\u9fa5]', 词):
            continue
        词列表.append(词)
    return 词列表


def 读数据文件(文件路径):
    """读取 CSV，返回：文本列表、标签列表、作品组列表。"""
    文本列表, 标签列表, 作品组列表 = [], [], []
    with open(文件路径, 'r', encoding='utf-8-sig', newline='') as 文件:
        for 行 in csv.DictReader(文件):
            文本列表.append(行['text'])
            标签列表.append(int(行['label']))
            作品组列表.append(行['subject_type'] + ':' + 行['subject_id'])
    return 文本列表, 标签列表, 作品组列表


def 计算指标(真实标签, 预测标签, 正类分数=None):
    """
    返回一个字典：
      accuracy, macro_precision, macro_recall, macro_f1,
      neg_precision, neg_recall, auc
    其中平均方式用 macro：负面类和正面类等权平均。
    """
    accuracy = accuracy_score(真实标签, 预测标签)

    # labels=[0,1] 保证顺序固定：0=负面，1=正面
    每类准, 每类召, 每类F1, _ = precision_recall_fscore_support(
        真实标签, 预测标签, labels=[0, 1], average=None, zero_division=0)
    宏准, 宏召, 宏F1, _ = precision_recall_fscore_support(
        真实标签, 预测标签, labels=[0, 1], average='macro', zero_division=0)

    # AUC：有正类分数才算；否则记为空
    if 正类分数 is None:
        auc = float('nan')
    else:
        auc = roc_auc_score(真实标签, 正类分数)

    return {
        'accuracy': round(float(accuracy), 4),
        'macro_precision': round(float(宏准), 4),
        'macro_recall': round(float(宏召), 4),
        'macro_f1': round(float(宏F1), 4),
        'neg_precision': round(float(每类准[0]), 4),
        'neg_recall': round(float(每类召[0]), 4),
        'auc': round(float(auc), 4) if not np.isnan(auc) else '—',
    }


def 取正类分数(模型, 特征):
    """给 AUC 用：有 predict_proba 就用概率，否则用 decision_function。"""
    if hasattr(模型, 'predict_proba'):
        return 模型.predict_proba(特征)[:, 1]
    if hasattr(模型, 'decision_function'):
        return 模型.decision_function(特征)
    return None


def 混淆矩阵四格(真实标签, 预测标签):
    """返回 TN、FP、FN、TP（0=负面，1=正面）。"""
    矩阵 = confusion_matrix(真实标签, 预测标签, labels=[0, 1])
    return int(矩阵[0, 0]), int(矩阵[0, 1]), int(矩阵[1, 0]), int(矩阵[1, 1])


def main():
    总开始 = time.time()
    print('=' * 68)
    print('核心模型对比：朴素贝叶斯 / 补集NB / KNN / 决策树 / SVM')
    print('=' * 68)

    训练文本, 训练标签, 训练作品组 = 读数据文件(训练集文件)
    验证文本, 验证标签, 验证作品组 = 读数据文件(验证集文件)
    测试文本, 测试标签, 测试作品组 = 读数据文件(测试集文件)
    训练标签 = np.asarray(训练标签)
    测试标签 = np.asarray(测试标签)
    print('训练集 %d 条，验证集 %d 条，测试集 %d 条' % (
        len(训练文本), len(验证文本), len(测试文本)))

    print('\n[1/4] 正在做 TF-IDF 向量化（只在训练集上 fit）...')
    开始 = time.time()
    向量化器 = TfidfVectorizer(
        tokenizer=分词,
        token_pattern=None,       # 使用自定义分词函数时关掉默认正则
        lowercase=False,          # 中文不做英文小写转换
        ngram_range=(1, 2),       # 单字词 + 相邻两词
        min_df=3,                 # 至少出现在 3 条训练评论中才保留
        max_df=0.9,               # 出现在超过 90% 评论中的词丢掉
        max_features=100000,      # 最多 10 万维
        sublinear_tf=True,        # 词频用 1+log(tf)
    )
    训练特征 = 向量化器.fit_transform(训练文本)
    测试特征 = 向量化器.transform(测试文本)
    print('TF-IDF 完成：训练特征 %s，词表 %d 维，用时 %.1f 秒' % (
        str(训练特征.shape), 训练特征.shape[1], time.time() - 开始))

    print('\n[2/4] 正在训练模型并在测试集上评估...')
    结果行列表 = []
    混淆矩阵行列表 = []

    # Dummy：全部猜训练集里最多的类。不是真要用的模型，是下限参照。
    模型 = DummyClassifier(strategy='most_frequent')
    模型.fit(训练特征, 训练标签)
    预测 = 模型.predict(测试特征)
    指标 = 计算指标(测试标签, 预测, 取正类分数(模型, 测试特征))
    结果行列表.append({'模型': 'Dummy（多数类基准）', **指标, '用时秒': 0.0,
                     '说明': '全部猜正面类，用来看准确率的陷阱'})
    tn, fp, fn, tp = 混淆矩阵四格(测试标签, 预测)
    混淆矩阵行列表.append({'模型': 'Dummy（多数类基准）', 'TN': tn, 'FP': fp, 'FN': fn, 'TP': tp})

    # 多项式朴素贝叶斯
    开始 = time.time()
    模型 = MultinomialNB(alpha=0.5)
    模型.fit(训练特征, 训练标签)
    预测 = 模型.predict(测试特征)
    指标 = 计算指标(测试标签, 预测, 取正类分数(模型, 测试特征))
    结果行列表.append({'模型': '朴素贝叶斯（MultinomialNB）', **指标, '用时秒': round(time.time() - 开始, 2),
                     '说明': '课堂09-20；alpha=0.5 平滑，适合 TF-IDF 文本'})
    tn, fp, fn, tp = 混淆矩阵四格(测试标签, 预测)
    混淆矩阵行列表.append({'模型': '朴素贝叶斯（MultinomialNB）', 'TN': tn, 'FP': fp, 'FN': fn, 'TP': tp})

    # 补集朴素贝叶斯：用“不属于该类的词”估计权重，缓解正面样本偏多带来的偏置
    开始 = time.time()
    模型 = ComplementNB(alpha=0.5)
    模型.fit(训练特征, 训练标签)
    预测 = 模型.predict(测试特征)
    指标 = 计算指标(测试标签, 预测, 取正类分数(模型, 测试特征))
    结果行列表.append({'模型': '补集朴素贝叶斯（ComplementNB）', **指标, '用时秒': round(time.time() - 开始, 2),
                     '说明': '课堂09-20朴素贝叶斯的变体；alpha=0.5，缓解类别不均衡'})
    tn, fp, fn, tp = 混淆矩阵四格(测试标签, 预测)
    混淆矩阵行列表.append({'模型': '补集朴素贝叶斯（ComplementNB）', 'TN': tn, 'FP': fp, 'FN': fn, 'TP': tp})

    # KNN：先用 TruncatedSVD 降到 100 维，再用余弦距离找 5 个邻居
    print('  正在给 KNN 做 SVD 降维（100 维）...')
    开始 = time.time()
    svd = TruncatedSVD(n_components=100, random_state=42)
    训练特征_svd = svd.fit_transform(训练特征)
    测试特征_svd = svd.transform(测试特征)
    print('  SVD 完成：解释方差比合计 %.3f，用时 %.1f 秒' % (
        svd.explained_variance_ratio_.sum(), time.time() - 开始))
    模型 = KNeighborsClassifier(n_neighbors=5, metric='cosine', weights='distance', n_jobs=1)
    模型.fit(训练特征_svd, 训练标签)
    预测 = 模型.predict(测试特征_svd)
    指标 = 计算指标(测试标签, 预测, 取正类分数(模型, 测试特征_svd))
    结果行列表.append({'模型': 'KNN（k=5，SVD 100维）', **指标, '用时秒': round(time.time() - 开始, 2),
                     '说明': '课堂09-22；高维 TF-IDF 先 SVD 降到 100 维再算余弦距离'})
    tn, fp, fn, tp = 混淆矩阵四格(测试标签, 预测)
    混淆矩阵行列表.append({'模型': 'KNN（k=5，SVD 100维）', 'TN': tn, 'FP': fp, 'FN': fn, 'TP': tp})

    # 决策树：限制深度和叶子样本数，防止在 5.6 万维稀疏特征上过拟合
    开始 = time.time()
    模型 = DecisionTreeClassifier(max_depth=12, min_samples_leaf=20, random_state=42)
    模型.fit(训练特征, 训练标签)
    预测 = 模型.predict(测试特征)
    指标 = 计算指标(测试标签, 预测, 取正类分数(模型, 测试特征))
    结果行列表.append({'模型': '决策树', **指标, '用时秒': round(time.time() - 开始, 2),
                     '说明': '课堂09-24；max_depth=12，min_samples_leaf=20'})
    tn, fp, fn, tp = 混淆矩阵四格(测试标签, 预测)
    混淆矩阵行列表.append({'模型': '决策树', 'TN': tn, 'FP': fp, 'FN': fn, 'TP': tp})

    # 线性 LinearSVC
    开始 = time.time()
    模型 = LinearSVC(C=0.5, max_iter=5000, random_state=42, dual='auto')
    模型.fit(训练特征, 训练标签)
    预测 = 模型.predict(测试特征)
    指标 = 计算指标(测试标签, 预测, 取正类分数(模型, 测试特征))
    结果行列表.append({'模型': 'SVM（LinearSVC）', **指标, '用时秒': round(time.time() - 开始, 2),
                     '说明': '课堂11-05；C=0.5，线性核'})
    tn, fp, fn, tp = 混淆矩阵四格(测试标签, 预测)
    混淆矩阵行列表.append({'模型': 'SVM（LinearSVC）', 'TN': tn, 'FP': fp, 'FN': fn, 'TP': tp})

    # 打印测试集结果
    print('\n测试集结果：')
    print('%-28s %8s %8s %8s %8s %8s %8s' % (
        '模型', '准确率', 'macro-P', 'macro-R', 'macro-F1', '负面召回', 'AUC'))
    for 行 in 结果行列表:
        print('%-28s %8.4f %8.4f %8.4f %8.4f %8.4f %8s' % (
            行['模型'], 行['accuracy'], 行['macro_precision'], 行['macro_recall'],
            行['macro_f1'], 行['neg_recall'], 行['auc']))

    # 保存测试结果 CSV（utf-8-sig）
    结果文件 = 结果目录 / '表_核心模型测试结果.csv'
    with open(结果文件, 'w', encoding='utf-8-sig', newline='') as 文件:
        写入器 = csv.DictWriter(文件, fieldnames=[
            '模型', 'accuracy', 'macro_precision', 'macro_recall', 'macro_f1',
            'neg_precision', 'neg_recall', 'auc', '用时秒', '说明'])
        写入器.writeheader()
        写入器.writerows(结果行列表)

    混淆文件 = 结果目录 / '表_核心模型混淆矩阵.csv'
    with open(混淆文件, 'w', encoding='utf-8-sig', newline='') as 文件:
        写入器 = csv.DictWriter(文件, fieldnames=['模型', 'TN', 'FP', 'FN', 'TP'])
        写入器.writeheader()
        写入器.writerows(混淆矩阵行列表)

    print('\n[3/4] 正在做按作品分组的 5 折交叉验证（每个模型都要跑 5 次）...')
    折信息 = json.load(open(分组折文件, encoding='utf-8'))
    作品到折号 = {}
    for 折号, 作品列表 in enumerate(折信息):
        for 作品类型, 作品编号 in 作品列表:
            作品到折号[作品类型 + ':' + 作品编号] = 折号
    每条样本的折号 = np.array([作品到折号[组] for 组 in 训练作品组])

    交叉模型名列表 = ['朴素贝叶斯', '补集朴素贝叶斯', 'KNN', '决策树', 'SVM']
    每折得分 = {名称: [] for 名称 in 交叉模型名列表}

    for 当前折 in range(5):
        开始折 = time.time()
        训练位置 = np.where(每条样本的折号 != 当前折)[0]
        验证位置 = np.where(每条样本的折号 == 当前折)[0]

        # 每折都重新 fit TF-IDF，只用本折训练部分，防止验证折信息泄漏
        折向量化器 = TfidfVectorizer(
            tokenizer=分词, token_pattern=None, lowercase=False,
            ngram_range=(1, 2), min_df=3, max_df=0.9,
            max_features=100000, sublinear_tf=True,
        )
        折训练特征 = 折向量化器.fit_transform([训练文本[i] for i in 训练位置])
        折验证特征 = 折向量化器.transform([训练文本[i] for i in 验证位置])
        折训练标签 = 训练标签[训练位置]
        折验证标签 = 训练标签[验证位置]

        def 记分(名称, 预测标签):
            _, _, 宏F1, _ = precision_recall_fscore_support(
                折验证标签, 预测标签, labels=[0, 1], average='macro', zero_division=0)
            每折得分[名称].append(float(宏F1))

        # 朴素贝叶斯
        模型 = MultinomialNB(alpha=0.5)
        模型.fit(折训练特征, 折训练标签)
        记分('朴素贝叶斯', 模型.predict(折验证特征))

        # 补集朴素贝叶斯（同样是 alpha=0.5）
        模型 = ComplementNB(alpha=0.5)
        模型.fit(折训练特征, 折训练标签)
        记分('补集朴素贝叶斯', 模型.predict(折验证特征))

        # KNN：每折单独做 SVD，防止验证折信息进入 SVD
        折svd = TruncatedSVD(n_components=100, random_state=42)
        折训练_svd = 折svd.fit_transform(折训练特征)
        折验证_svd = 折svd.transform(折验证特征)
        模型 = KNeighborsClassifier(n_neighbors=5, metric='cosine', weights='distance', n_jobs=1)
        模型.fit(折训练_svd, 折训练标签)
        记分('KNN', 模型.predict(折验证_svd))

        # 决策树
        模型 = DecisionTreeClassifier(max_depth=12, min_samples_leaf=20, random_state=42)
        模型.fit(折训练特征, 折训练标签)
        记分('决策树', 模型.predict(折验证特征))

        # SVM
        模型 = LinearSVC(C=0.5, max_iter=5000, random_state=42, dual='auto')
        模型.fit(折训练特征, 折训练标签)
        记分('SVM', 模型.predict(折验证特征))

        print('  第 %d 折完成，用时 %.1f 秒' % (当前折 + 1, time.time() - 开始折))

    # 打印并保存交叉验证表
    print('\n5 折交叉验证 macro-F1：')
    交叉文件 = 结果目录 / '表_核心模型5折交叉验证.csv'
    with open(交叉文件, 'w', encoding='utf-8-sig', newline='') as 文件:
        写入器 = csv.writer(文件)
        写入器.writerow(['模型', '第1折', '第2折', '第3折', '第4折', '第5折', '均值', '标准差'])
        for 名称 in 交叉模型名列表:
            得分 = 每折得分[名称]
            均值 = float(np.mean(得分))
            标准差 = float(np.std(得分, ddof=1))
            print('%-8s 均值 %.4f，标准差 %.4f' % (名称, 均值, 标准差))
            写入器.writerow([名称] + [round(v, 4) for v in 得分] + [round(均值, 4), round(标准差, 4)])

    核心结果 = [行 for 行 in 结果行列表 if not 行['模型'].startswith('Dummy')]
    最好 = max(核心结果, key=lambda 行: 行['macro_f1'])
    print('\n[4/4] 完成，共耗时 %.1f 秒' % (time.time() - 总开始))
    print('测试集 macro-F1 最高的核心模型：%s（%.4f）' % (最好['模型'], 最好['macro_f1']))
    print('结果表已保存到：%s' % 结果目录)


if __name__ == '__main__':
    main()