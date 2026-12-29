# -*- coding: utf-8 -*-
"""
把课堂练习里的 5 个集成学习比较：
这里的 TF-IDF 有 56,700 维、31,966 条训练样本
- 随机森林容易把大多数评论都猜成“正面”（因为正面占 69%）；
- AdaBoost 用单层树桩太弱，几乎学不到东西；
- XGBoost / LightGBM 在 5.6 万维特征上训练会明显变慢。
所以本文件保持算法不变，只对参数做适合文本数据的调整，并在每段注释里写清楚。

结果\\表_集成模型测试结果.csv
结果\\表_集成模型混淆矩阵.csv
"""

import csv
import re
import time
import warnings
from pathlib import Path

warnings.filterwarnings('ignore', message='.*pkg_resources.*')

import jieba
import numpy as np
from lightgbm import LGBMClassifier
from sklearn.ensemble import (
    AdaBoostClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
    StackingClassifier,
)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support, roc_auc_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier



项目根目录 = Path(__file__).resolve().parent.parent
数据目录 = 项目根目录 / '数据'
结果目录 = 项目根目录 / '结果'

训练集文件 = 数据目录 / '训练集.csv'
测试集文件 = 数据目录 / '测试集.csv'

结果目录.mkdir(parents=True, exist_ok=True)


# ============================================================================
# 读数据和分词（和 01、02 用同一套规则，保证前后结果能对比）
# ============================================================================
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
    """读取 CSV，返回：文本列表、标签列表。"""
    文本列表, 标签列表 = [], []
    with open(文件路径, 'r', encoding='utf-8-sig', newline='') as 文件:
        for 行 in csv.DictReader(文件):
            文本列表.append(行['text'])
            标签列表.append(int(行['label']))
    return 文本列表, 标签列表


# ============================================================================
# 评估指标（和 02 完全一样，方便把结果放在同一张表里比较）
# ============================================================================
def 计算指标(真实标签, 预测标签, 正类分数=None):
    每类准, 每类召, 每类F1, _ = precision_recall_fscore_support(
        真实标签, 预测标签, labels=[0, 1], average=None, zero_division=0)
    宏准, 宏召, 宏F1, _ = precision_recall_fscore_support(
        真实标签, 预测标签, labels=[0, 1], average='macro', zero_division=0)

    if 正类分数 is None:
        auc = float('nan')
    else:
        auc = roc_auc_score(真实标签, 正类分数)

    return {
        'accuracy': round(float(accuracy_score(真实标签, 预测标签)), 4),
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
    print('集成模型对比：随机森林 / AdaBoost / GBDT / XGBoost / LightGBM / Stacking')
    print('=' * 68)

    训练文本, 训练标签 = 读数据文件(训练集文件)
    测试文本, 测试标签 = 读数据文件(测试集文件)
    训练标签 = np.asarray(训练标签)
    测试标签 = np.asarray(测试标签)
    print('训练集 %d 条，测试集 %d 条' % (len(训练文本), len(测试文本)))

    print('\n[1/3] 正在做 TF-IDF 向量化（只在训练集上 fit）...')
    开始 = time.time()
    向量化器 = TfidfVectorizer(
        tokenizer=分词,
        token_pattern=None,
        lowercase=False,
        ngram_range=(1, 2),
        min_df=3,
        max_df=0.9,
        max_features=100000,
        sublinear_tf=True,
    )
    训练特征 = 向量化器.fit_transform(训练文本)
    测试特征 = 向量化器.transform(测试文本)
    print('TF-IDF 完成：训练特征 %s，词表 %d 维，用时 %.1f 秒' % (
        str(训练特征.shape), 训练特征.shape[1], time.time() - 开始))

    结果行列表 = []
    混淆矩阵行列表 = []

    def 评估并记录(名称, 模型, 说明, 开始时间):
        """统一的评估流程：预测 -> 算指标 -> 记录结果 -> 返回模型。"""
        预测 = 模型.predict(测试特征)
        指标 = 计算指标(测试标签, 预测, 取正类分数(模型, 测试特征))
        结果行列表.append({
            '模型': 名称, **指标,
            '用时秒': round(time.time() - 开始时间, 2),
            '说明': 说明,
        })
        tn, fp, fn, tp = 混淆矩阵四格(测试标签, 预测)
        混淆矩阵行列表.append({'模型': 名称, 'TN': tn, 'FP': fp, 'FN': fn, 'TP': tp})
        print('  %-30s 完成，用时 %.1f 秒，macro-F1=%.4f' % (
            名称, time.time() - 开始时间, 指标['macro_f1']))

    print('\n[2/3] 正在训练集成模型...')

    # 随机森林：100 棵树，depth=25，叶子最少 2 条，
    #     class_weight='balanced_subsample' 用来缓解“正面样本占 69%”带来的偏科。
    开始 = time.time()
    模型 = RandomForestClassifier(
        n_estimators=100, max_depth=25, min_samples_leaf=2,
        max_features='sqrt', class_weight='balanced_subsample',
        n_jobs=-1, random_state=42,
    )
    模型.fit(训练特征, 训练标签)
    评估并记录('随机森林', 模型,
             '课堂10-13；100棵树，max_depth=25，class_weight=balanced_subsample', 开始)

    # AdaBoost：100 个弱学习器，每个弱学习器是深度 2 的小决策树。。
    开始 = time.time()
    模型 = AdaBoostClassifier(
        estimator=DecisionTreeClassifier(max_depth=2, random_state=42),
        n_estimators=100, learning_rate=0.5, random_state=42,
    )
    模型.fit(训练特征, 训练标签)
    评估并记录('AdaBoost', 模型,
             '课堂10-20；100个弱分类器，弱学习器为深度2的决策树，learning_rate=0.5', 开始)

    # GBDT：150 棵树，每棵树深度 5，每次分裂只随机看 sqrt(56700)≈238 个特征。
    开始 = time.time()
    模型 = GradientBoostingClassifier(
        n_estimators=150, learning_rate=0.1, max_depth=5,
        max_features='sqrt', random_state=42,
    )
    模型.fit(训练特征, 训练标签)
    评估并记录('GBDT', 模型,
             '课堂10-22；150棵树，max_depth=5，max_features=sqrt', 开始)

    # XGBoost：直方图算法 tree_method='hist'，200 棵树，深度 6。
    #     colsample_bytree=0.3：每棵树只看 30% 的特征列，加快 5.6 万维的训练。
    开始 = time.time()
    模型 = XGBClassifier(
        n_estimators=200, max_depth=6, learning_rate=0.08,
        subsample=0.8, colsample_bytree=0.3, max_bin=128,
        tree_method='hist', eval_metric='logloss',
        random_state=42, n_jobs=8, verbosity=0,
    )
    模型.fit(训练特征, 训练标签)
    评估并记录('XGBoost', 模型,
             '课堂10-27；200棵树，depth=6，hist，colsample_bytree=0.3', 开始)

    # LightGBM：200 棵树，num_leaves=31，深度 6，同样每次只看 30% 特征列。
    开始 = time.time()
    模型 = LGBMClassifier(
        n_estimators=200, learning_rate=0.08, num_leaves=31, max_depth=6,
        colsample_bytree=0.3, subsample=0.8, subsample_freq=1,
        random_state=42, n_jobs=8, verbose=-1,
    )
    模型.fit(训练特征, 训练标签)
    评估并记录('LightGBM', 模型,
             '课堂11-03；200棵树，num_leaves=31，depth=6，colsample_bytree=0.3', 开始)

    # Stacking：三个基学习器（朴素贝叶斯 + SVM + 随机森林）
    #     用 5 折交叉验证生成“元特征”，再由逻辑回归做最终判断。
    #     换成三个差异大、表现好的基模型，Stacking 方法本身不变。
    开始 = time.time()
    基学习器列表 = [
        ('朴素贝叶斯', MultinomialNB(alpha=0.5)),
        ('SVM', LinearSVC(C=0.5, max_iter=5000, random_state=42, dual='auto')),
        ('随机森林', RandomForestClassifier(
            n_estimators=100, max_depth=25, min_samples_leaf=2,
            max_features='sqrt', class_weight='balanced_subsample',
            n_jobs=4, random_state=42,
        )),
    ]
    模型 = StackingClassifier(
        estimators=基学习器列表,
        final_estimator=LogisticRegression(max_iter=1000, random_state=42),
        cv=5,
        stack_method='auto',
        n_jobs=1,
    )
    模型.fit(训练特征, 训练标签)
    评估并记录('Stacking', 模型,
             '课堂11-03；基模型=朴素贝叶斯+SVM+随机森林，元模型=逻辑回归，5折', 开始)

    print('\n测试集结果：')
    print('%-12s %8s %8s %8s %8s %8s %8s' % (
        '模型', '准确率', 'macro-P', 'macro-R', 'macro-F1', '负面召回', 'AUC'))
    for 行 in 结果行列表:
        print('%-12s %8.4f %8.4f %8.4f %8.4f %8.4f %8s' % (
            行['模型'], 行['accuracy'], 行['macro_precision'], 行['macro_recall'],
            行['macro_f1'], 行['neg_recall'], 行['auc']))

    结果文件 = 结果目录 / '表_集成模型测试结果.csv'
    with open(结果文件, 'w', encoding='utf-8-sig', newline='') as 文件:
        写入器 = csv.DictWriter(文件, fieldnames=[
            '模型', 'accuracy', 'macro_precision', 'macro_recall', 'macro_f1',
            'neg_precision', 'neg_recall', 'auc', '用时秒', '说明'])
        写入器.writeheader()
        写入器.writerows(结果行列表)

    混淆文件 = 结果目录 / '表_集成模型混淆矩阵.csv'
    with open(混淆文件, 'w', encoding='utf-8-sig', newline='') as 文件:
        写入器 = csv.DictWriter(文件, fieldnames=['模型', 'TN', 'FP', 'FN', 'TP'])
        写入器.writeheader()
        写入器.writerows(混淆矩阵行列表)

    最好 = max(结果行列表, key=lambda 行: 行['macro_f1'])
    print('\n[3/3] 完成，共耗时 %.1f 秒' % (time.time() - 总开始))
    print('集成模型中测试集 macro-F1 最高的是：%s（%.4f）' % (最好['模型'], 最好['macro_f1']))
    print('结果表已保存到：%s' % 结果目录)


if __name__ == '__main__':
    main()