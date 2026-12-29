# -*- coding: utf-8 -*-
"""
不重新训练模型，只读取结果表 / JSON，生成报告里的三张图：
图7  四个深度模型在五万条数据上的对比
图8  第一版学习曲线 + 第二版数据扩容曲线
图9  两类标签低质量占比 + 六种去噪策略对比

运行前 结果 文件夹里需要有：
- 表_深度模型5轮汇总.csv
- 表_学习曲线.csv
- 表_数据扩容.csv
- 噪声估计.json
- 去噪结果.json
"""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


项目根目录 = Path(__file__).resolve().parent.parent
结果目录 = 项目根目录 / '结果'
图表目录 = 项目根目录 / '图表'
图表目录.mkdir(parents=True, exist_ok=True)

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def 读csv(文件路径):
    with open(文件路径, 'r', encoding='utf-8-sig', newline='') as 文件:
        return list(csv.DictReader(文件))


def 画深度模型图():
    行列表 = 读csv(结果目录 / '表_深度模型5轮汇总.csv')
    名称 = [行['模型'] for 行 in 行列表]
    均值 = [float(行['macro-F1均值']) for 行 in 行列表]
    标准差 = [float(行['标准差']) for 行 in 行列表]
    最好 = [float(行['最好种子F1']) for 行 in 行列表]
    图, 坐标 = plt.subplots(figsize=(8.6, 5.0))
    横坐标 = np.arange(len(名称))
    柱子 = 坐标.bar(横坐标, 均值, yerr=标准差, capsize=6, width=0.56,
                    color=['#1b9e77', '#377eb8', '#377eb8', '#377eb8'])
    for 柱, 值, 标准差v in zip(柱子, 均值, 标准差):
        坐标.text(柱.get_x() + 柱.get_width() / 2, 值 + 标准差v + 0.0045,
                  '%.4f' % 值, ha='center', va='bottom', fontsize=10)
    坐标.set_xticks(横坐标)
    坐标.set_xticklabels(名称, fontsize=10)
    坐标.set_ylim(0.74, 0.82)
    坐标.set_ylabel('测试集 macro-F1（3 个种子均值）')
    坐标.set_title('四个深度模型在五万条数据上的对比（误差线=标准差）')
    坐标.grid(axis='y', alpha=0.3)
    图.tight_layout()
    图.savefig(图表目录 / '图7_深度模型对比.png', dpi=200, bbox_inches='tight')
    plt.close(图)


def 画学习曲线与数据扩容图():
    学习 = 读csv(结果目录 / '表_学习曲线.csv')
    扩容 = 读csv(结果目录 / '表_数据扩容.csv')
    图, (左图, 右图) = plt.subplots(1, 2, figsize=(13.5, 5.0))

    横坐标1 = [int(行['训练条数']) for 行 in 学习]
    for 列名, 标签, 颜色, 标记 in [
            ('补集NB_测试F1', '补集朴素贝叶斯', '#4c78a8', 'o'),
            ('LinearSVC_测试F1', 'LinearSVC', '#f58518', 's'),
            ('TextCNN_测试F1', 'TextCNN', '#54a24b', '^')]:
        左图.plot(横坐标1, [float(行[列名]) for 行 in 学习], marker=标记,
                 label=标签, color=颜色, linewidth=2)
    左图.set_xscale('log')
    左图.set_xticks(横坐标1)
    左图.set_xticklabels(['%dk' % (n // 1000) if n >= 1000 else str(n) for n in 横坐标1])
    左图.set_xlabel('训练集条数（第一版，对数刻度）')
    左图.set_ylabel('测试集 macro-F1')
    左图.set_title('（a）第一版学习曲线：到 3.2 万条仍在上升')
    左图.legend(loc='lower right')
    左图.grid(alpha=0.3)

    横坐标2 = [int(行['训练条数']) for 行 in 扩容]
    for 列名, 标签, 颜色, 标记 in [
            ('补集NB_测试F1', '补集朴素贝叶斯', '#4c78a8', 'o'),
            ('LinearSVC_测试F1', 'LinearSVC', '#f58518', 's'),
            ('TextCNN_测试F1', 'TextCNN', '#54a24b', '^')]:
        右图.plot(横坐标2, [float(行[列名]) for 行 in 扩容], marker=标记,
                 label=标签, color=颜色, linewidth=2)
    右图.set_xticks(横坐标2)
    右图.set_xticklabels(['%.1fk' % (n / 10000) for n in 横坐标2])
    右图.set_xlabel('训练集条数（第二版扩容数据）')
    右图.set_ylabel('测试集 macro-F1')
    右图.set_title('（b）第二版数据扩容曲线：末段增速变慢')
    右图.legend(loc='lower right')
    右图.grid(alpha=0.3)

    图.tight_layout()
    图.savefig(图表目录 / '图8_学习曲线与数据扩容.png', dpi=200, bbox_inches='tight')
    plt.close(图)


def 画噪声与去噪图():
    with open(结果目录 / '噪声估计.json', 'r', encoding='utf-8') as 文件:
        噪声 = json.load(文件)
    with open(结果目录 / '去噪结果.json', 'r', encoding='utf-8') as 文件:
        去噪 = json.load(文件)['real_data']

    图, (左图, 右图) = plt.subplots(1, 2, figsize=(13.5, 5.0))
    负面低质 = 噪声['per_class_quality']['neg(1-2star)']['low_quality_frac(<0.5)'] * 100
    正面低质 = 噪声['per_class_quality']['pos(4-5star)']['low_quality_frac(<0.5)'] * 100
    柱子 = 左图.bar(['负面（1-2星）', '正面（4-5星）'], [负面低质, 正面低质],
                   color=['#d95f02', '#1f78b4'], width=0.5)
    for 柱, 值 in zip(柱子, [负面低质, 正面低质]):
        左图.text(柱.get_x() + 柱.get_width() / 2, 值 + 0.8, '%.1f%%' % 值,
                  ha='center', fontsize=10)
    左图.set_ylim(0, 40)
    左图.set_ylabel('低质量标签占比（%）')
    左图.set_title('（a）两类标签中“低质量”占比：负面类更严重')
    左图.grid(axis='y', alpha=0.3)

    键列表 = ['W0_baseline', 'W1_weight', 'W2_drop10', 'W2_drop20', 'W3_relabel', 'W4_smooth']
    短名 = ['W0 基线', 'W1 加权', 'W2 丢10%', 'W2 丢20%', 'W3 改标', 'W4 平滑']
    值列表 = [去噪[k]['full']['macro_f1'] for k in 键列表]
    柱子2 = 右图.bar(短名, 值列表, width=0.6,
                    color=['#999999', '#377eb8', '#377eb8', '#377eb8', '#377eb8', '#1b9e77'])
    for 柱, 值 in zip(柱子2, 值列表):
        右图.text(柱.get_x() + 柱.get_width() / 2, 值 + 0.004, '%.3f' % 值,
                  ha='center', fontsize=8.5)
    右图.set_ylim(0.66, 0.83)
    右图.set_ylabel('测试集 macro-F1')
    右图.set_title('（b）真实数据（约 5% 噪声）上的六种去噪策略')
    右图.tick_params(axis='x', labelsize=8.5)
    右图.grid(axis='y', alpha=0.3)

    图.tight_layout()
    图.savefig(图表目录 / '图9_噪声与去噪.png', dpi=200, bbox_inches='tight')
    plt.close(图)


def main():
    print('=' * 68)
    print('生成三张进阶结果图')
    print('=' * 68)
    画深度模型图()
    print('已生成：图7_深度模型对比.png')
    画学习曲线与数据扩容图()
    print('已生成：图8_学习曲线与数据扩容.png')
    画噪声与去噪图()
    print('已生成：图9_噪声与去噪.png')
    print('全部图片已保存到：%s' % 图表目录)


if __name__ == '__main__':
    main()
