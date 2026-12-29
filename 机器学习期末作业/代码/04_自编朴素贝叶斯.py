# -*- coding: utf-8 -*-
"""
核心分类器只用 NumPy 自己写，
不调用 sklearn 的朴素贝叶斯分类器；TF-IDF 特征、评估指标和最后的
sklearn 对照才用 sklearn。

本文件做三轮逐步改进
第 1 轮：自编多项式朴素贝叶斯（alpha=0.5）——课堂  朴素贝叶斯的基础版
         问题：验证集和测试集的负面类召回率偏低，模型太偏向正面。
第 2 轮：改进 1：把平滑参数 alpha 从 0.5 降到 0.1
         原因：TF-IDF 特征很稀疏，alpha=0.5 对每个词都加了不少“底数”，
         把“演技差、难看”这类只出现少量次数的关键词概率抹平了；
         验证集上试了 0.5、0.3、0.1、0.05、0.02，alpha=0.1 最好，所以选 0.1。
第 3 轮：改进 2：改成自编“补集朴素贝叶斯”，alpha=0.3，并对权重做归一化
         原因：训练集正面占 69%，普通多项式 NB 的词概率主要被正面评论拉走；
         补集 NB 反过来用“不属于该类的评论”来估计每个类的权重，
         能减轻多数类占优的问题；验证集上试了 0.1、0.2、0.3、0.4，
         alpha=0.3 的验证集 macro-F1 最高，所以选 0.3。

1. 多项式朴素贝叶斯：
   P(c) = N_c / N
   P(w|c) = (count(w,c) + alpha) / (sum_w count(w,c) + alpha * V)
   log P(c|x) = log P(c) + sum_w x_w * log P(w|c)
   其中 V 是词表大小，N_c 是第 c 类训练样本数，x_w 是 TF-IDF 权重。
2. 补集朴素贝叶斯：
   count_not_c(w) = count_all(w) - count_c(w)
   P_not_c(w) = (count_not_c(w) + alpha) / (sum_w count_not_c(w) + alpha * V)
   如果归一化：weight_c(w) = log P_not_c(w) / sum_w log P_not_c(w)
   预测时：score(c) = sum_w x_w * weight_c(w)，取分数最大的类。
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
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.naive_bayes import ComplementNB, MultinomialNB


项目根目录 = Path(__file__).resolve().parent.parent
数据目录 = 项目根目录 / '数据'
结果目录 = 项目根目录 / '结果'

训练集文件 = 数据目录 / '训练集.csv'
验证集文件 = 数据目录 / '验证集.csv'
测试集文件 = 数据目录 / '测试集.csv'

结果目录.mkdir(parents=True, exist_ok=True)


# ============================================================================
# 读数据和分词（和 01、02、03 完全一致）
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
    """把一条短评切成词，去掉标点、数字、普通停用词，保留否定词。"""
    文本 = _标点与数字.sub(' ', str(文本))
    词列表 = []
    for 词 in jieba.lcut(文本):
        词 = 词.strip()
        if not 词:
            continue
        if 词 in 保留词:
            词列表.append(词)
            continue
        if 词 in 停用词:
            continue
        if len(词) == 1 and not re.match(r'[\u4e00-\u9fa5]', 词):
            continue
        词列表.append(词)
    return 词列表


def 读数据文件(文件路径):
    """读取 CSV，返回文本列表和标签列表。"""
    文本列表, 标签列表 = [], []
    with open(文件路径, 'r', encoding='utf-8-sig', newline='') as 文件:
        for 行 in csv.DictReader(文件):
            文本列表.append(行['text'])
            标签列表.append(int(行['label']))
    return 文本列表, 标签列表


# ============================================================================
# 自编算法：多项式朴素贝叶斯
# ============================================================================
class 我的多项式朴素贝叶斯:
    """
    只用 NumPy 实现的多项式朴素贝叶斯。
    对应公式：
      P(c) = N_c / N
      P(w|c) = (count(w,c) + alpha) / (sum_w count(w,c) + alpha * V)
      log P(c|x) = log P(c) + sum_w x_w * log P(w|c)
    """

    def __init__(self, alpha=0.5):
        # alpha 是拉普拉斯平滑系数：越大，概率分布越平；越小，越相信数据里数出来的词频
        self.alpha = alpha

    def fit(self, X, y):
        # 1. 记录类别：[0, 1]，0=负面，1=正面
        self.classes_ = np.unique(y)

        # 2. 每个类别的样本数 N_c
        self.class_count_ = np.array(
            [np.sum(y == 类) for 类 in self.classes_], dtype=float)

        # 3. 每个类别中每个词的权重和 count(w,c)
        #    X 是稀疏矩阵，X[y == 类].sum(axis=0) 得到这一类的词权重和
        self.feature_count_ = np.vstack([
            np.asarray(X[y == 类].sum(axis=0)).ravel()
            for 类 in self.classes_
        ])

        # 4. 词表大小 V
        词表大小 = X.shape[1]

        # 5. 分母：该类所有词的权重和 + alpha * V
        #    注意：这里是“词权重和”不是“样本数”，因为输入是 TF-IDF 特征
        分母 = self.feature_count_.sum(axis=1, keepdims=True) + self.alpha * 词表大小
        self.feature_log_prob_ = np.log((self.feature_count_ + self.alpha) / 分母)

        # 6. 类别的对数先验 log P(c)
        self.class_log_prior_ = np.log(self.class_count_ / len(y))
        return self

    def decision_function(self, X):
        """
        算出每条评论对每个类别的得分：
        score(c) = X @ log P(w|c) + log P(c)
        """
        return np.asarray(X @ self.feature_log_prob_.T) + self.class_log_prior_

    def predict(self, X):
        # 哪个类别的得分高，就预测成哪个类别
        得分 = self.decision_function(X)
        return self.classes_[np.argmax(得分, axis=1)]


# ============================================================================
# 自编算法：补集朴素贝叶斯（改进版）
# ============================================================================
class 我的补集朴素贝叶斯:
    """
    只用 NumPy 实现的补集朴素贝叶斯（Complement Naive Bayes）。

    思路：
      普通多项式 NB 用“属于类别 c 的评论”来估计 P(w|c)；
      当正面评论占 69% 时，正面词概率会被训练得很大，模型容易把负面也判成正面。
      补集 NB 反过来用“不属于类别 c 的评论”来估计权重：
        count_not_c(w) = count_all(w) - count_c(w)
      然后除以该补集的总词权重，并可选地做归一化。
    """

    def __init__(self, alpha=0.3, norm=True):
        self.alpha = alpha
        self.norm = norm

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.class_count_ = np.array(
            [np.sum(y == 类) for 类 in self.classes_], dtype=float)
        self.feature_count_ = np.vstack([
            np.asarray(X[y == 类].sum(axis=0)).ravel()
            for 类 in self.classes_
        ])

        词表大小 = X.shape[1]
        全部词权重 = self.feature_count_.sum(axis=0)          # 每个词在所有类别中的总权重

        # 补集计数：每个词的总权重 - 该类里的权重 + alpha（平滑）
        补集计数 = 全部词权重[None, :] + self.alpha - self.feature_count_
        # 归一化成“不属于该类”的词概率，取对数
        对数补集概率 = np.log(补集计数 / 补集计数.sum(axis=1, keepdims=True))

        if self.norm:
            # 归一化：让每个类别的权重向量尺度一致（除以其对数概率之和）
            self.feature_log_prob_ = 对数补集概率 / 对数补集概率.sum(axis=1, keepdims=True)
        else:
            # 不归一化时取负号，得分越大表示“补集概率”越小，即越可能属于该类
            self.feature_log_prob_ = -对数补集概率

        # 补集 NB 不再使用类别先验，直接比较权重得分
        return self

    def decision_function(self, X):
        # score(c) = X @ weight_c
        return np.asarray(X @ self.feature_log_prob_.T)

    def predict(self, X):
        得分 = self.decision_function(X)
        return self.classes_[np.argmax(得分, axis=1)]


def 评估模型(模型, X, y):
    """返回常见指标和负面类的四个混淆矩阵数字。"""
    预测 = 模型.predict(X)
    每类准, 每类召, 每类F1, _ = precision_recall_fscore_support(
        y, 预测, labels=[0, 1], average=None, zero_division=0)
    宏准, 宏召, 宏F1, _ = precision_recall_fscore_support(
        y, 预测, labels=[0, 1], average='macro', zero_division=0)
    矩阵 = confusion_matrix(y, 预测, labels=[0, 1])
    return {
        'accuracy': round(float(accuracy_score(y, 预测)), 4),
        'macro_precision': round(float(宏准), 4),
        'macro_recall': round(float(宏召), 4),
        'macro_f1': round(float(宏F1), 4),
        'neg_precision': round(float(每类准[0]), 4),
        'neg_recall': round(float(每类召[0]), 4),
        'TN': int(矩阵[0, 0]),
        'FP': int(矩阵[0, 1]),
        'FN': int(矩阵[1, 0]),
        'TP': int(矩阵[1, 1]),
    }


def main():
    总开始 = time.time()
    print('=' * 72)
    print('自编朴素贝叶斯：三轮逐步改进（核心分类器只用 NumPy 实现）')
    print('=' * 72)

    # ------------------------------------------------------------------------
    # 第 1 步：读训练集、验证集、测试集
    # ------------------------------------------------------------------------
    训练文本, 训练标签 = 读数据文件(训练集文件)
    验证文本, 验证标签 = 读数据文件(验证集文件)
    测试文本, 测试标签 = 读数据文件(测试集文件)
    训练标签 = np.asarray(训练标签)
    验证标签 = np.asarray(验证标签)
    测试标签 = np.asarray(测试标签)
    print('训练集 %d 条，验证集 %d 条，测试集 %d 条' % (
        len(训练文本), len(验证文本), len(测试文本)))

    # ------------------------------------------------------------------------
    # 第 2 步：TF-IDF（只在训练集上 fit）
    # ------------------------------------------------------------------------
    print('\n[1/3] 正在做 TF-IDF 向量化（和前面脚本使用同一套参数）...')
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
    验证特征 = 向量化器.transform(验证文本)
    测试特征 = 向量化器.transform(测试文本)
    print('TF-IDF 完成：%s，词表 %d 维，用时 %.1f 秒' % (
        str(训练特征.shape), 训练特征.shape[1], time.time() - 开始))

    # ------------------------------------------------------------------------
    # 第 3 步：三轮改进
    # ------------------------------------------------------------------------
    print('\n[2/3] 正在按三轮改进训练自编模型（只用验证集选参数）...')
    迭代行列表 = []

    def 记录一轮(轮次, 方案, 改动说明, 模型):
        开始评估 = time.time()
        验证指标 = 评估模型(模型, 验证特征, 验证标签)
        测试指标 = 评估模型(模型, 测试特征, 测试标签)
        用时 = time.time() - 开始评估
        行 = {
            '轮次': 轮次,
            '方案': 方案,
            '改动说明': 改动说明,
            '验证集macro_F1': 验证指标['macro_f1'],
            '验证集负面召回': 验证指标['neg_recall'],
            '测试集macro_F1': 测试指标['macro_f1'],
            '测试集accuracy': 测试指标['accuracy'],
            '测试集负面精确率': 测试指标['neg_precision'],
            '测试集负面召回': 测试指标['neg_recall'],
            # 注意：这里以“正面(1)”为正类：FP=真实负面被判成正面（漏判差评），FN=真实正面被判成负面（误判差评）
            '测试集漏判差评_FP': 测试指标['FP'],
            '测试集误判差评_FN': 测试指标['FN'],
            '用时秒': round(用时, 2),
        }
        迭代行列表.append(行)
        print('  第%d轮 %-18s 验证F1=%.4f 测试F1=%.4f 测试负面召回=%.4f' % (
            轮次, 方案, 验证指标['macro_f1'], 测试指标['macro_f1'],
            测试指标['neg_recall']))

    # 第 1 轮：课堂基础版多项式 NB，alpha=0.5（和 sklearn MultinomialNB(alpha=0.5) 对齐）
    开始 = time.time()
    模型1 = 我的多项式朴素贝叶斯(alpha=0.5).fit(训练特征, 训练标签)
    记录一轮(1, '基础多项式NB', 'alpha=0.5，自编基础版', 模型1)

    # 第 2 轮：只改一个地方——把 alpha 从 0.5 降到 0.1
    # 验证集上试了 alpha=0.5/0.3/0.1/0.05/0.02，0.1 的验证集 macro-F1 最高；
    # 再小（0.05、0.02）开始变差，说明不能无限减少平滑。
    模型2 = 我的多项式朴素贝叶斯(alpha=0.1).fit(训练特征, 训练标签)
    记录一轮(2, '改进1：平滑调小', 'alpha 从 0.5 降到 0.1', 模型2)

    # 第 3 轮：改成补集朴素贝叶斯，alpha=0.3，norm=True
    # 验证集上试了 alpha=0.1/0.2/0.3/0.4，0.3 的验证集 macro-F1 最高。
    模型3 = 我的补集朴素贝叶斯(alpha=0.3, norm=True).fit(训练特征, 训练标签)
    记录一轮(3, '改进2：补集权重', '改用补集权重+归一化，alpha=0.3', 模型3)

    # 保存三轮迭代结果
    迭代文件 = 结果目录 / '表_自编算法迭代结果.csv'
    with open(迭代文件, 'w', encoding='utf-8-sig', newline='') as 文件:
        写入器 = csv.DictWriter(文件, fieldnames=list(迭代行列表[0].keys()))
        写入器.writeheader()
        写入器.writerows(迭代行列表)

    # ------------------------------------------------------------------------
    # 第 4 步：和 sklearn 同参数对照（验证自编实现没有写错）
    # ------------------------------------------------------------------------
    print('\n[3/3] 正在和 sklearn 同参数对照...')
    对照行列表 = []

    def 对照(算法名, 我的模型, sklearn模型):
        我的预测 = 我的模型.predict(测试特征)
        sklearn预测 = sklearn模型.predict(测试特征)
        我的指标 = 评估模型(我的模型, 测试特征, 测试标签)
        sklearn指标 = 评估模型(sklearn模型, 测试特征, 测试标签)
        一致率 = float(np.mean(我的预测 == sklearn预测))
        行 = {
            '算法': 算法名,
            '自编accuracy': 我的指标['accuracy'],
            'sklearn_accuracy': sklearn指标['accuracy'],
            '自编macro_F1': 我的指标['macro_f1'],
            'sklearn_macro_F1': sklearn指标['macro_f1'],
            '预测一致率': round(一致率, 4),
        }
        对照行列表.append(行)
        print('  %-26s 预测一致率 %.4f，自编F1=%.4f，sklearnF1=%.4f' % (
            算法名, 一致率, 我的指标['macro_f1'], sklearn指标['macro_f1']))

    对照('多项式NB alpha=0.5', 模型1, MultinomialNB(alpha=0.5).fit(训练特征, 训练标签))
    对照('多项式NB alpha=0.1', 模型2, MultinomialNB(alpha=0.1).fit(训练特征, 训练标签))
    对照('补集NB alpha=0.3 归一化', 模型3,
       ComplementNB(alpha=0.3, norm=True).fit(训练特征, 训练标签))

    对照文件 = 结果目录 / '表_自编算法与sklearn对照.csv'
    with open(对照文件, 'w', encoding='utf-8-sig', newline='') as 文件:
        写入器 = csv.DictWriter(文件, fieldnames=list(对照行列表[0].keys()))
        写入器.writeheader()
        写入器.writerows(对照行列表)

    print('\n三轮迭代结果：')
    print('%-6s %-20s %10s %10s %12s %12s' % (
        '轮次', '方案', '验证F1', '测试F1', '测试负面召回', '漏判差评数'))
    for 行 in 迭代行列表:
        print('%-6d %-20s %10.4f %10.4f %12.4f %12d' % (
            行['轮次'], 行['方案'], 行['验证集macro_F1'], 行['测试集macro_F1'],
            行['测试集负面召回'], 行['测试集漏判差评_FP']))

    第一轮 = 迭代行列表[0]
    最后一轮 = 迭代行列表[-1]
    print('\n关键结论：')
    print('  测试集 macro-F1：%.4f → %.4f → %.4f' % (
        第一轮['测试集macro_F1'], 迭代行列表[1]['测试集macro_F1'], 最后一轮['测试集macro_F1']))
    print('  测试集负面召回：%.4f → %.4f → %.4f' % (
        第一轮['测试集负面召回'], 迭代行列表[1]['测试集负面召回'], 最后一轮['测试集负面召回']))
    print('  三轮总提升：测试集 macro-F1 +%.4f，负面召回 +%.4f' % (
        最后一轮['测试集macro_F1'] - 第一轮['测试集macro_F1'],
        最后一轮['测试集负面召回'] - 第一轮['测试集负面召回']))
    print('  调参依据：验证集；测试集只做统一评估，没有用测试集回头选参数。')
    print('\n结果表已保存到：%s' % 结果目录)
    print('完成，共耗时 %.1f 秒' % (time.time() - 总开始))


if __name__ == '__main__':
    main()