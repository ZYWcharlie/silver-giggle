# -*- coding: utf-8 -*-
"""
在同一个训练集 / 验证集 / 测试集上，比较四个从零训练的深度文本模型：
1. TextCNN：多尺度卷积提局部短语特征，适合短文本。
2. BiLSTM：双向 LSTM，能看前后文。
3. CNN-LSTM（+注意力）：先用卷积把短语压出来，再用双向 LSTM 看顺序，最后用注意力给关键词加权。
4. CNN-LSTM（-注意力）：和第 3 个一样，但去掉注意力，用来做消融对比。

和课堂 CNN-LSTM 示例的区别：示例里池化层把序列长度压成了 1（max_pool1d(c, c.size(2))），
后面的 LSTM 只看得到 1 个时间步，学不到顺序信息。这里改成 max_pool1d(c, 2)，池化后还保留大约一半时间步；
BiLSTM 里掩码用 -1e4 而不是 -1e9，避免 float32 下 loss 被放大成几万。

深度模型对随机初始化很敏感，只跑一个种子容易碰巧偏高或偏低，
所以正式结果是 3 个种子（42、43、44）的均值 ± 标准差。默认只跑种子 42，想跑三个种子加：--seeds 42 43 44。
第一次运行可以先加 --fast 做冒烟测试，确认环境没问题再跑完整版。

结果\\表_深度学习模型结果.csv
结果\\深度模型\\deep_<模型>_s<种子>.json
"""

import argparse
import csv
import json
import re
import time
import warnings
from collections import Counter
from pathlib import Path

warnings.filterwarnings('ignore', message='.*pkg_resources.*')

import jieba
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score


项目根目录 = Path(__file__).resolve().parent.parent
数据目录 = 项目根目录 / '数据'
结果目录 = 项目根目录 / '结果'

训练集文件 = 数据目录 / '训练集.csv'
验证集文件 = 数据目录 / '验证集.csv'
测试集文件 = 数据目录 / '测试集.csv'

# 词典和停用词与 01～06 脚本保持一致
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

标点数字 = re.compile(r'[\s\d\W_]+', re.UNICODE)


def 分词(文本):
    """把短评切成词，保留否定词，去掉标点和普通停用词。"""
    文本 = 标点数字.sub(' ', str(文本))
    结果 = []
    for 词 in jieba.lcut(文本):
        词 = 词.strip()
        if not 词:
            continue
        if 词 in 保留词:
            结果.append(词)
            continue
        if 词 in 停用词:
            continue
        if len(词) == 1 and not re.match(r'[\u4e00-\u9fa5]', 词):
            continue
        结果.append(词)
    return 结果


def 读数据文件(文件路径):
    """读取 CSV，返回文本列表和 0/1 标签数组。"""
    文本列表, 标签列表 = [], []
    with open(文件路径, 'r', encoding='utf-8-sig', newline='') as 文件:
        for 行 in csv.DictReader(文件):
            文本列表.append(行['text'])
            标签列表.append(int(行['label']))
    return 文本列表, np.asarray(标签列表)


class 词表:
    """把词映射成整数编号：0 是补齐 <PAD>，1 是生词 <UNK>。"""

    def __init__(self, 最小词频=3, 最大词数=60000):
        self.stoi = {'<PAD>': 0, '<UNK>': 1}
        self.最小词频 = 最小词频
        self.最大词数 = 最大词数

    def 建立(self, 分词列表):
        计数 = Counter()
        for 词列表 in 分词列表:
            计数.update(词列表)
        候选 = [(词, 次数) for 词, 次数 in 计数.items() if 次数 >= self.最小词频]
        候选.sort(key=lambda 对: (-对[1], 对[0]))
        for 词, _ in 候选[:self.最大词数]:
            self.stoi[词] = len(self.stoi)
        return self

    def 编码(self, 词列表, 最大长度=224):
        编号 = [self.stoi.get(词, 1) for 词 in 词列表][:最大长度]
        编号 += [0] * (最大长度 - len(编号))
        return 编号

    def __len__(self):
        return len(self.stoi)


class TextCNN(nn.Module):
    """多尺度一维卷积 + 时间维最大池化。"""

    def __init__(self, 词表大小, 词向量维=64, 卷积核数=64, 窗口列表=(2, 3, 4), dropout=0.4):
        super().__init__()
        self.emb = nn.Embedding(词表大小, 词向量维, padding_idx=0)
        self.convs = nn.ModuleList([nn.Conv1d(词向量维, 卷积核数, k, padding=k // 2) for k in 窗口列表])
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(卷积核数 * len(窗口列表), 2)

    def forward(self, x):
        e = self.emb(x).transpose(1, 2)          # (批, 词向量维, 长度)
        池化结果 = []
        for conv in self.convs:
            h = F.relu(conv(e))
            池化结果.append(h.max(dim=2).values)
        z = self.drop(torch.cat(池化结果, dim=1))
        return self.fc(z)


class BiLSTM(nn.Module):
    """双向 LSTM + 均值池化和最大池化拼接。"""

    def __init__(self, 词表大小, 词向量维=64, 隐藏维=64, dropout=0.4):
        super().__init__()
        self.emb = nn.Embedding(词表大小, 词向量维, padding_idx=0)
        self.lstm = nn.LSTM(词向量维, 隐藏维, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(隐藏维 * 4, 2)

    def forward(self, x):
        e = self.drop(self.emb(x))
        h, _ = self.lstm(e)
        掩码 = (x != 0).unsqueeze(-1).float()
        均值 = (h * 掩码).sum(1) / 掩码.sum(1).clamp(min=1)
        最大 = h.masked_fill(掩码 == 0, -1e4).max(1).values
        空样本 = (掩码.sum(1) == 0)
        if 空样本.any():
            最大 = torch.where(空样本, torch.zeros_like(最大), 最大)
        return self.fc(self.drop(torch.cat([均值, 最大], dim=1)))


class CNNLSTM(nn.Module):
    """卷积降采样一半长度 → 双向 LSTM → 注意力池化（或均值池化）。"""

    def __init__(self, 词表大小, 词向量维=64, 卷积核数=64, 隐藏维=64,
                 dropout=0.4, 用注意力=True):
        super().__init__()
        self.用注意力 = 用注意力
        self.emb = nn.Embedding(词表大小, 词向量维, padding_idx=0)
        self.conv = nn.Conv1d(词向量维, 卷积核数, 3, padding=1)
        self.lstm = nn.LSTM(卷积核数, 隐藏维, batch_first=True, bidirectional=True)
        if 用注意力:
            self.att = nn.Linear(隐藏维 * 2, 1)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(隐藏维 * 2, 2)

    def forward(self, x):
        e = self.emb(x).transpose(1, 2)
        c = F.relu(self.conv(e))
        c = F.max_pool1d(c, 2)                   # 长度减半，LSTM 能拿到约 112 个时间步
        长度 = (x != 0).sum(dim=1)
        池化后长 = (长度 + 1) // 2
        位置 = torch.arange(c.size(2), device=x.device).unsqueeze(0)
        掩码 = 位置 < 池化后长.unsqueeze(1)
        c = c * 掩码.unsqueeze(1).float()
        h, _ = self.lstm(c.transpose(1, 2))
        if self.用注意力:
            分数 = self.att(h).squeeze(-1)
            分数 = 分数.masked_fill(~掩码, -1e9)
            权重 = torch.softmax(分数, dim=1).unsqueeze(-1)
            z = (h * 权重).sum(dim=1)
        else:
            m = 掩码.unsqueeze(-1).float()
            z = (h * m).sum(1) / m.sum(1).clamp(min=1)
        return self.fc(self.drop(z))


def 建模型(名称, 词表大小):
    名称 = 名称.lower()
    if 名称 == 'textcnn':
        return TextCNN(词表大小)
    if 名称 == 'bilstm':
        return BiLSTM(词表大小)
    if 名称 == 'cnnlstm':
        return CNNLSTM(词表大小, 用注意力=True)
    if 名称 == 'cnnlstm_noatt':
        return CNNLSTM(词表大小, 用注意力=False)
    raise ValueError('不认识的模型名：' + 名称)


@torch.no_grad()
def 预测logits(模型, X, 批大小=256):
    模型.eval()
    输出 = []
    for i in range(0, len(X), 批大小):
        xb = torch.from_numpy(X[i:i + 批大小]).long()
        输出.append(模型(xb))
    return torch.cat(输出).cpu().numpy()


def 训练模型(模型, Xtr, ytr, Xva, yva, 轮数=5, 批大小=64,
            学习率=1e-3, 类别权重=None, 随机种子=42, 耐心=2):
    """用验证集 loss 早停，返回 (历史曲线, 最好验证loss, 最佳轮次)。"""
    torch.manual_seed(随机种子)
    np.random.seed(随机种子)
    # torch.set_num_threads(4)  # CPU 上适当限制线程，避免机器太卡
    torch.set_num_threads(min(4, torch.get_num_threads()))

    优化器 = torch.optim.Adam(模型.parameters(), lr=学习率)
    权重 = None
    if 类别权重 is not None:
        权重 = torch.tensor(类别权重, dtype=torch.float32)

    Xtr_t = torch.from_numpy(Xtr).long()
    ytr_t = torch.from_numpy(ytr).long()
    Xva_t = torch.from_numpy(Xva).long()
    yva_t = torch.from_numpy(yva).long()

    历史 = {'train_loss': [], 'val_loss': [], 'val_acc': []}
    最好 = (1e9, None, -1)
    n = len(Xtr_t)

    for 轮 in range(轮数):
        模型.train()
        顺序 = torch.randperm(n)
        总损失 = 0.0
        for i in range(0, n, 批大小):
            位置 = 顺序[i:i + 批大小]
            xb, yb = Xtr_t[位置], ytr_t[位置]
            优化器.zero_grad()
            输出 = 模型(xb)
            损失 = F.cross_entropy(输出, yb, weight=权重)
            损失.backward()
            nn.utils.clip_grad_norm_(模型.parameters(), 5.0)
            优化器.step()
            总损失 += 损失.item() * len(位置)

        模型.eval()
        with torch.no_grad():
            va_out = 模型(Xva_t)
            va_loss = F.cross_entropy(va_out, yva_t, weight=权重).item()
            va_acc = (va_out.argmax(1) == yva_t).float().mean().item()

        历史['train_loss'].append(总损失 / n)
        历史['val_loss'].append(va_loss)
        历史['val_acc'].append(va_acc)
        print('      第%d轮 train_loss=%.4f val_loss=%.4f val_acc=%.4f'
              % (轮 + 1, 总损失 / n, va_loss, va_acc))

        if va_loss < 最好[0]:
            最好 = (va_loss, {k: v.detach().clone() for k, v in 模型.state_dict().items()}, 轮)
        elif 轮 - 最好[2] >= 耐心:
            print('      验证集 loss 连续 %d 轮没变好，提前停止，最佳轮次=%d' % (耐心, 最好[2] + 1))
            break

    模型.load_state_dict(最好[1])
    return 历史, 最好


def main():
    解析器 = argparse.ArgumentParser(description='四个深度文本模型的对比实验')
    解析器.add_argument('--models', nargs='+',
                        default=['textcnn', 'bilstm', 'cnnlstm', 'cnnlstm_noatt'],
                        help='要训练的模型，可多选')
    解析器.add_argument('--seeds', nargs='+', type=int, default=[42],
                        help='随机种子列表，例如 --seeds 42 43 44')
    解析器.add_argument('--epochs', type=int, default=5, help='最大训练轮数')
    解析器.add_argument('--max-len', type=int, default=224, help='每条评论最多保留多少个词')
    解析器.add_argument('--out', default=str(结果目录 / '深度模型'), help='单个实验 JSON 输出目录')
    解析器.add_argument('--fast', action='store_true', help='快速冒烟测试：少数据、1 轮')
    参数 = 解析器.parse_args()
    if 参数.fast:
        参数.epochs = 1

    print('=' * 70)
    print('深度模型对比（TextCNN / BiLSTM / CNN-LSTM / 去注意力）')
    print('torch 版本：', torch.__version__)
    print('=' * 70)

    训练文本, 训练标签 = 读数据文件(训练集文件)
    验证文本, 验证标签 = 读数据文件(验证集文件)
    测试文本, 测试标签 = 读数据文件(测试集文件)
    if 参数.fast:
        训练文本, 训练标签 = 训练文本[:1000], 训练标签[:1000]
        验证文本, 验证标签 = 验证文本[:300], 验证标签[:300]
        测试文本, 测试标签 = 测试文本[:300], 测试标签[:300]
    print('训练 %d 条 / 验证 %d 条 / 测试 %d 条' % (len(训练文本), len(验证文本), len(测试文本)))

    print('正在分词并建立词表……')
    训练词 = [分词(t) for t in 训练文本]
    验证词 = [分词(t) for t in 验证文本]
    测试词 = [分词(t) for t in 测试文本]
    词表对象 = 词表(最小词频=3, 最大词数=60000).建立(训练词)
    print('词表大小：%d' % len(词表对象))

    Xtr = np.asarray([词表对象.编码(t, 参数.max_len) for t in 训练词], dtype=np.int64)
    Xva = np.asarray([词表对象.编码(t, 参数.max_len) for t in 验证词], dtype=np.int64)
    Xte = np.asarray([词表对象.编码(t, 参数.max_len) for t in 测试词], dtype=np.int64)

    # 类别权重：正面样本多，给少数类更高的权重，避免模型全猜正面
    类别计数 = np.bincount(训练标签, minlength=2).astype(float)
    类别权重 = (len(训练标签) / (2 * 类别计数)).tolist()
    print('训练集类别计数：%s，类别权重：%s' % (类别计数.tolist(), [round(x, 3) for x in 类别权重]))

    输出目录 = Path(参数.out)
    输出目录.mkdir(parents=True, exist_ok=True)
    汇总文件 = 结果目录 / '表_深度学习模型结果.csv'
    if 参数.fast:
        # 快速冒烟测试只写入临时输出目录，避免覆盖正式结果表
        汇总文件 = 输出目录 / '快速测试_深度学习模型结果.csv'
    现有行 = []
    if 汇总文件.exists():
        with open(汇总文件, 'r', encoding='utf-8-sig', newline='') as 文件:
            现有行 = list(csv.DictReader(文件))

    for 模型名 in 参数.models:
        for 种子 in 参数.seeds:
            标签名 = '%s_s%d' % (模型名, 种子)
            json路径 = 输出目录 / ('deep_%s.json' % 标签名)
            if json路径.exists() and not 参数.fast:
                with open(json路径, 'r', encoding='utf-8') as 文件:
                    记录 = json.load(文件)
                行 = 记录['summary']
                print('[跳过] %s 已有结果：macro-F1=%.4f' % (标签名, 行['macro_f1']))
            else:
                print('\n开始训练 %s ……' % 标签名)
                开始 = time.time()
                模型 = 建模型(模型名, len(词表对象))
                参数量 = sum(p.numel() for p in 模型.parameters())
                print('      参数量：%d' % 参数量)
                历史, 最好 = 训练模型(模型, Xtr, 训练标签, Xva, 验证标签,
                                      轮数=参数.epochs, 类别权重=类别权重, 随机种子=种子)
                用时 = time.time() - 开始
                logits = 预测logits(模型, Xte)
                prob = np.exp(logits - logits.max(1, keepdims=True))
                prob = prob / prob.sum(1, keepdims=True)
                预测 = prob.argmax(1)
                行 = {
                    '模型': 模型名, '随机种子': 种子, '参数量': 参数量,
                    'macro_F1': round(float(f1_score(测试标签, 预测, average='macro')), 4),
                    '准确率': round(float(accuracy_score(测试标签, 预测)), 4),
                    'AUC': round(float(roc_auc_score(测试标签, prob[:, 1])), 4),
                    '最佳轮次': int(最好[2] + 1), '用时秒': round(用时, 1),
                }
                with open(json路径, 'w', encoding='utf-8') as 文件:
                    json.dump({'summary': 行, 'history': 历史,
                               'test_true': 测试标签.tolist(),
                               'test_prob': prob[:, 1].tolist()},
                              文件, ensure_ascii=False)
                print('      → macro-F1=%.4f  准确率=%.4f  AUC=%.4f  用时 %.0f 秒'
                      % (行['macro_F1'], 行['准确率'], 行['AUC'], 用时))
            # 合并汇总：同一模型同一随机种子只保留最新一行
            现有行 = [r for r in 现有行 if not (r.get('模型') == 模型名 and str(r.get('随机种子')) == str(种子))]
            现有行.append({k: str(v) for k, v in 行.items()})

    if 现有行:
        with open(汇总文件, 'w', encoding='utf-8-sig', newline='') as 文件:
            写入器 = csv.DictWriter(文件, fieldnames=['模型', '随机种子', '参数量', 'macro_F1', '准确率', 'AUC', '最佳轮次', '用时秒'])
            写入器.writeheader()
            写入器.writerows(现有行)
        print('\n结果表已保存：%s' % 汇总文件)
    print('完成。')


if __name__ == '__main__':
    main()