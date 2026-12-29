# -*- coding: utf-8 -*-
"""
把 02 和 03 跑出来的 CSV 结果读进来，画成报告里可以直接用的图：
1. 全部模型测试集 macro-F1 对比图
2. 全部模型“准确率 vs macro-F1”对比图（说明为什么不能只看准确率）
3. 4 个核心模型的 5 折交叉验证图（均值 ± 标准差）
4. 全部模型负面类召回率对比图（能不能把差评识别出来）
5. SVM 和 Stacking 的混淆矩阵对比图
6. 自编朴素贝叶斯三轮迭代优化图
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


项目根目录 = Path(__file__).resolve().parent.parent
结果目录 = 项目根目录 / '结果'
图表目录 = 项目根目录 / '图表'
图表目录.mkdir(parents=True, exist_ok=True)

核心结果文件 = 结果目录 / '表_核心模型测试结果.csv'
集成结果文件 = 结果目录 / '表_集成模型测试结果.csv'
核心交叉验证文件 = 结果目录 / '表_核心模型5折交叉验证.csv'
核心混淆文件 = 结果目录 / '表_核心模型混淆矩阵.csv'
集成混淆文件 = 结果目录 / '表_集成模型混淆矩阵.csv'
自编迭代文件 = 结果目录 / '表_自编算法迭代结果.csv'

# 中文字体
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def 读结果表(文件路径):
    """读 CSV，返回字典列表；文件不存在时给出明确提示。"""
    if not 文件路径.exists():
        raise FileNotFoundError('找不到结果文件：%s\n请先运行 02 和 03 脚本。' % 文件路径)
    with open(文件路径, 'r', encoding='utf-8-sig', newline='') as 文件:
        return list(csv.DictReader(文件))


def 转数字(行, 字段名):
    """把 CSV 里的字符串转成 float；空值或 '—' 转成 nan。"""
    值 = 行.get(字段名, '')
    if 值 in ('', '—', None):
        return float('nan')
    return float(值)


# 图上用短名字，避免坐标轴太长；CSV 里保留完整模型名
短名对照 = {
    'Dummy（多数类基准）': 'Dummy 基准',
    '朴素贝叶斯（MultinomialNB）': '朴素贝叶斯',
    'KNN（k=5，SVD 100维）': 'KNN',
    'SVM（LinearSVC）': 'SVM',
}


def main():
    print('=' * 68)
    print('结果可视化：读取结果表并生成报告插图')
    print('=' * 68)

    # ------------------------------------------------------------------------
    # 第 1 步：读结果并合并成“全部模型”表
    # ------------------------------------------------------------------------
    核心行 = 读结果表(核心结果文件)
    集成行 = 读结果表(集成结果文件)

    全部行 = []
    for 行 in 核心行:
        类别 = '基准' if 行['模型'].startswith('Dummy') else '核心分类'
        全部行.append({
            '模型': 行['模型'],
            '短名': 短名对照.get(行['模型'], 行['模型']),
            '类别': 类别,
            'accuracy': 转数字(行, 'accuracy'),
            'macro_precision': 转数字(行, 'macro_precision'),
            'macro_recall': 转数字(行, 'macro_recall'),
            'macro_f1': 转数字(行, 'macro_f1'),
            'neg_precision': 转数字(行, 'neg_precision'),
            'neg_recall': 转数字(行, 'neg_recall'),
            'auc': 转数字(行, 'auc'),
            '用时秒': 转数字(行, '用时秒'),
            '说明': 行['说明'],
        })

    for 行 in 集成行:
        全部行.append({
            '模型': 行['模型'],
            '短名': 行['模型'],
            '类别': '集成模型',
            'accuracy': 转数字(行, 'accuracy'),
            'macro_precision': 转数字(行, 'macro_precision'),
            'macro_recall': 转数字(行, 'macro_recall'),
            'macro_f1': 转数字(行, 'macro_f1'),
            'neg_precision': 转数字(行, 'neg_precision'),
            'neg_recall': 转数字(行, 'neg_recall'),
            'auc': 转数字(行, 'auc'),
            '用时秒': 转数字(行, '用时秒'),
            '说明': 行['说明'],
        })

    # 保存合并后的总表
    总表文件 = 结果目录 / '表_全部模型测试结果.csv'
    with open(总表文件, 'w', encoding='utf-8-sig', newline='') as 文件:
        写入器 = csv.DictWriter(文件, fieldnames=[
            '模型', '类别', 'accuracy', 'macro_precision', 'macro_recall', 'macro_f1',
            'neg_precision', 'neg_recall', 'auc', '用时秒', '说明'])
        写入器.writeheader()
        for 行 in 全部行:
            写入器.writerow({键: (round(值, 4) if isinstance(值, float) and 键 not in ('用时秒',) else 值)
                         for 键, 值 in 行.items() if 键 in 写入器.fieldnames})
    print('已生成总表：%s（共 %d 个模型）' % (总表文件.name, len(全部行)))

    # 图里按 macro-F1 从低到高排，画横向条形图时最高的会在最上面
    按F1排序 = sorted(全部行, key=lambda 行: 行['macro_f1'])
    类别颜色 = {'基准': '#9e9e9e', '核心分类': '#4c78a8', '集成模型': '#f58518'}

    # ------------------------------------------------------------------------
    # 图 1：全部模型 macro-F1 对比
    # ------------------------------------------------------------------------
    图, 坐标 = plt.subplots(figsize=(10, 7))
    名称列表 = [行['短名'] for 行 in 按F1排序]
    值列表 = [行['macro_f1'] for 行 in 按F1排序]
    颜色列表 = [类别颜色[行['类别']] for 行 in 按F1排序]
    横条 = 坐标.barh(名称列表, 值列表, color=颜色列表, height=0.65)
    for 条, 值 in zip(横条, 值列表):
        坐标.text(值 + 0.012, 条.get_y() + 条.get_height() / 2,
                 '%.4f' % 值, va='center', fontsize=9)
    坐标.set_xlim(0, 1.0)
    坐标.set_xlabel('测试集 macro-F1（越高越好）')
    坐标.set_title('全部模型测试集 macro-F1 对比')
    坐标.grid(axis='x', alpha=0.3)
    # 图例
    from matplotlib.patches import Patch
    图例项 = [Patch(facecolor=类别颜色[k], label=k) for k in ['基准', '核心分类', '集成模型']]
    坐标.legend(handles=图例项, loc='lower right')
    图.tight_layout()
    图.savefig(图表目录 / '图1_全部模型macro_F1对比.png', dpi=200)
    plt.close(图)

    # ------------------------------------------------------------------------
    # 图 2：准确率 vs macro-F1（分组横向条形图）
    # ------------------------------------------------------------------------
    图, 坐标 = plt.subplots(figsize=(10.5, 7.5))
    纵坐标 = np.arange(len(按F1排序))
    高度 = 0.36
    准确率列表 = [行['accuracy'] for 行 in 按F1排序]
    F1列表 = [行['macro_f1'] for 行 in 按F1排序]

    条1 = 坐标.barh(纵坐标 - 高度 / 2, 准确率列表, height=高度,
                   color='#a6cee3', label='准确率 accuracy')
    条2 = 坐标.barh(纵坐标 + 高度 / 2, F1列表, height=高度,
                   color='#e45756', label='macro-F1')
    for 条, 值 in zip(条1, 准确率列表):
        坐标.text(值 + 0.008, 条.get_y() + 条.get_height() / 2,
                 '%.3f' % 值, va='center', fontsize=8, color='#1f4e5f')
    for 条, 值 in zip(条2, F1列表):
        坐标.text(值 + 0.008, 条.get_y() + 条.get_height() / 2,
                 '%.3f' % 值, va='center', fontsize=8, color='#8b1a1a')
    坐标.set_yticks(纵坐标)
    坐标.set_yticklabels(名称列表)
    坐标.set_xlim(0, 1.0)
    坐标.set_xlabel('得分')
    坐标.set_title('准确率 vs macro-F1：不能只看准确率')
    坐标.grid(axis='x', alpha=0.3)
    坐标.legend(loc='lower right')
    图.tight_layout()
    图.savefig(图表目录 / '图2_准确率与macro_F1对比.png', dpi=200)
    plt.close(图)

    # ------------------------------------------------------------------------
    # 图 3：核心模型 5 折交叉验证（均值 ± 标准差）
    # ------------------------------------------------------------------------
    交叉行 = 读结果表(核心交叉验证文件)
    名称 = [行['模型'] for 行 in 交叉行]
    均值 = [float(行['均值']) for 行 in 交叉行]
    标准差 = [float(行['标准差']) for 行 in 交叉行]

    图, 坐标 = plt.subplots(figsize=(8, 5))
    横坐标 = np.arange(len(名称))
    柱子 = 坐标.bar(横坐标, 均值, yerr=标准差, capsize=6, width=0.55,
                  color=['#4c78a8', '#72b7b2', '#f58518', '#54a24b'])
    for 柱, 值 in zip(柱子, 均值):
        坐标.text(柱.get_x() + 柱.get_width() / 2, 值 + 0.03,
                 '%.4f' % 值, ha='center', fontsize=10)
    # 把每一折的小点也画出来，能看出稳不稳定
    for i, 行 in enumerate(交叉行):
        每折 = [float(行['第%d折' % j]) for j in range(1, 6)]
        坐标.scatter([i] * 5, 每折, color='black', s=18, alpha=0.55, zorder=3)
    坐标.set_xticks(横坐标)
    坐标.set_xticklabels(名称)
    坐标.set_ylim(0, 1.0)
    坐标.set_ylabel('验证集 macro-F1')
    坐标.set_title('4 个核心模型的 5 折交叉验证（柱子=均值，误差线=标准差，黑点=各折）')
    坐标.grid(axis='y', alpha=0.3)
    图.tight_layout()
    图.savefig(图表目录 / '图3_核心模型5折交叉验证.png', dpi=200)
    plt.close(图)

    # ------------------------------------------------------------------------
    # 图 4：负面类召回率对比
    # ------------------------------------------------------------------------
    按召回排序 = sorted(全部行, key=lambda 行: 行['neg_recall'])
    图, 坐标 = plt.subplots(figsize=(10, 7))
    名称列表 = [行['短名'] for 行 in 按召回排序]
    值列表 = [行['neg_recall'] for 行 in 按召回排序]
    颜色列表 = [类别颜色[行['类别']] for 行 in 按召回排序]
    横条 = 坐标.barh(名称列表, 值列表, color=颜色列表, height=0.65)
    for 条, 值 in zip(横条, 值列表):
        坐标.text(值 + 0.012, 条.get_y() + 条.get_height() / 2,
                 '%.4f' % 值, va='center', fontsize=9)
    坐标.set_xlim(0, 1.0)
    坐标.set_xlabel('负面类召回率（真实差评中被识别出来的比例）')
    坐标.set_title('负面类召回率对比：正面多、负面少时最容易暴露问题')
    坐标.grid(axis='x', alpha=0.3)
    坐标.legend(handles=图例项, loc='lower right')
    图.tight_layout()
    图.savefig(图表目录 / '图4_负面类召回率对比.png', dpi=200)
    plt.close(图)

    # ------------------------------------------------------------------------
    # 图 5：SVM 与 Stacking 混淆矩阵对比（按真实类别归一化）
    # ------------------------------------------------------------------------
    核心混淆行 = 读结果表(核心混淆文件)
    集成混淆行 = 读结果表(集成混淆文件)
    混淆字典 = {行['模型']: 行 for 行 in 核心混淆行 + 集成混淆行}
    要看的两行 = [('SVM（LinearSVC）', 'SVM（LinearSVC）'), ('Stacking', 'Stacking')]

    图, 坐标组 = plt.subplots(1, 2, figsize=(11, 4.8))
    for 坐标, (图名, 键名) in zip(坐标组, 要看的两行):
        行 = 混淆字典[键名]
        tn, fp, fn, tp = int(行['TN']), int(行['FP']), int(行['FN']), int(行['TP'])
        数量矩阵 = np.array([[tn, fp], [fn, tp]], dtype=float)
        比例矩阵 = 数量矩阵 / 数量矩阵.sum(axis=1, keepdims=True)
        图像 = 坐标.imshow(比例矩阵, cmap='Blues', vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                坐标.text(j, i, '%.2f\n(%d 条)' % (比例矩阵[i, j], int(数量矩阵[i, j])),
                         ha='center', va='center', fontsize=11,
                         color='white' if 比例矩阵[i, j] > 0.55 else 'black')
        坐标.set_xticks([0, 1])
        坐标.set_xticklabels(['预测负面', '预测正面'])
        坐标.set_yticks([0, 1])
        坐标.set_yticklabels(['真实负面', '真实正面'])
        坐标.set_title('%s 混淆矩阵（按真实类归一化）' % 图名)
        坐标.set_xlabel('模型预测')
        # 左边子图显示纵轴标题即可，右边再写会挤在一起
        坐标.set_ylabel('真实标签' if 图名.startswith('SVM') else '')
    图.colorbar(图像, ax=坐标组, fraction=0.025, pad=0.03)
    图.suptitle('SVM 与 Stacking 混淆矩阵对比', y=1.02)
    图.savefig(图表目录 / '图5_混淆矩阵对比_SVM与Stacking.png', dpi=200,
              bbox_inches='tight')
    plt.close(图)

    # ------------------------------------------------------------------------
    # 图 6：自编朴素贝叶斯三轮迭代优化
    # ------------------------------------------------------------------------
    if 自编迭代文件.exists():
        迭代行 = 读结果表(自编迭代文件)
        轮次标签 = []
        for 行 in 迭代行:
            轮次标签.append('第%s轮\n%s' % (行['轮次'], 行['方案'].replace('改进1：', '改进1\n').replace('改进2：', '改进2\n')))
        验证F1 = [float(行['验证集macro_F1']) for 行 in 迭代行]
        测试F1 = [float(行['测试集macro_F1']) for 行 in 迭代行]
        负面召回 = [float(行['测试集负面召回']) for 行 in 迭代行]
        漏判数 = [int(行['测试集漏判差评_FP']) for 行 in 迭代行]
        横坐标 = np.arange(len(迭代行))

        图, (坐标1, 坐标2) = plt.subplots(1, 2, figsize=(12, 4.8))
        宽度 = 0.34
        柱1 = 坐标1.bar(横坐标 - 宽度 / 2, 验证F1, width=宽度, label='验证集 macro-F1', color='#4c78a8')
        柱2 = 坐标1.bar(横坐标 + 宽度 / 2, 测试F1, width=宽度, label='测试集 macro-F1', color='#f58518')
        for 棒, 值 in zip(柱1, 验证F1):
            坐标1.text(棒.get_x() + 棒.get_width() / 2, 值 + 0.015, '%.4f' % 值,
                       ha='center', fontsize=9)
        for 棒, 值 in zip(柱2, 测试F1):
            坐标1.text(棒.get_x() + 棒.get_width() / 2, 值 + 0.015, '%.4f' % 值,
                       ha='center', fontsize=9)
        坐标1.set_xticks(横坐标)
        坐标1.set_xticklabels(轮次标签, fontsize=9)
        坐标1.set_ylim(0, 1.0)
        坐标1.set_ylabel('macro-F1')
        坐标1.set_title('三轮迭代：验证集与测试集 macro-F1')
        坐标1.grid(axis='y', alpha=0.3)
        坐标1.legend(loc='lower right', fontsize=9)

        柱3 = 坐标2.bar(横坐标, 负面召回, width=0.5, color='#54a24b')
        for 棒, 值, 漏 in zip(柱3, 负面召回, 漏判数):
            坐标2.text(棒.get_x() + 棒.get_width() / 2, 值 + 0.02,
                       '%.4f\n漏判 %d 条' % (值, 漏), ha='center', fontsize=9)
        坐标2.set_xticks(横坐标)
        坐标2.set_xticklabels(轮次标签, fontsize=9)
        坐标2.set_ylim(0, 1.0)
        坐标2.set_ylabel('测试集负面类召回率')
        坐标2.set_title('三轮迭代：测试集负面召回率与漏判差评数')
        坐标2.grid(axis='y', alpha=0.3)

        图.suptitle('自编朴素贝叶斯三轮逐步改进（调参只看验证集）', y=1.02)
        图.tight_layout()
        图.savefig(图表目录 / '图6_自编算法迭代优化.png', dpi=200, bbox_inches='tight')
        plt.close(图)

    # ------------------------------------------------------------------------
    # 第 4 步：打印文字结论，方便写报告时直接看
    # ------------------------------------------------------------------------
    最好全部 = max(全部行, key=lambda 行: 行['macro_f1'])
    核心非基准 = [行 for 行 in 全部行 if 行['类别'] == '核心分类']
    最好核心 = max(核心非基准, key=lambda 行: 行['macro_f1'])
    最好集成 = max([行 for 行 in 全部行 if 行['类别'] == '集成模型'],
                key=lambda 行: 行['macro_f1'])
    print('\n关键结论：')
    print('  全部模型中 macro-F1 最高：%s（%.4f）' % (最好全部['模型'], 最好全部['macro_f1']))
    print('  核心模型中 macro-F1 最高：%s（%.4f）' % (最好核心['模型'], 最好核心['macro_f1']))
    print('  集成模型中 macro-F1 最高：%s（%.4f）' % (最好集成['模型'], 最好集成['macro_f1']))
    print('  图表已保存到：%s' % 图表目录)


if __name__ == '__main__':
    main()