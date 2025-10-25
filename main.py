import torch
import torch.optim as optim
import torch.nn as nn
import numpy as np
import argparse
from model.ModelDDI import ModelDDI  # 导入HetDDI模型
from utils.data_loader import load_data, get_train_test  # 导入数据加载工具
from train_test import train_one_epoch, test  # 导入训练和测试函数
from utils.pytorchtools import EarlyStopping  # 导入早停机制工具

def parse_args():
    ap = argparse.ArgumentParser(description='AidanDDI模型训练和评估参数')
    # 训练配置参数
    ap.add_argument('--batch_size', type=int, default=2 ** 15, help='批处理大小')
    ap.add_argument('--fold_num', type=int, default=5, help='K折交叉验证的折数')
    ap.add_argument('--hgnn_hidden_dim', type=int, default=300, help='隐藏层维度，默认300')
    ap.add_argument('--hgnn_num_layer', type=int, default=3, help='HGNN层数')
    ap.add_argument('--epoch', type=int, default=1000, help='最大训练轮数')
    ap.add_argument('--patience', type=int, default=50, help='早停机制的耐心值')
    ap.add_argument('--lr', type=float, default=1e-3, help='学习率')
    ap.add_argument('--weight_decay', type=float, default=1e-5, help='L2正则化系数')

    # 任务配置参数
    ap.add_argument('--label_type', type=str, choices=['multi_class', 'binary_class'],
                    default='binary_class', help='标签类型：多分类/二分类')
    ap.add_argument('--condition', type=str, choices=['s1', 's2', 's3'], default='s1',
                    help='实验场景（s1/s2/s3，论文中定义）')
    ap.add_argument('--data_path', type=str, default='./data', help='数据根目录')

    # ap.add_argument('--schnet_cutoff', default=10.0, type=float, required=False,
    #                     help='SchNet中原子间相互作用的距离 cutoff（单位：Å）')
    # ap.add_argument('--schnet_num_layers', default=6, type=int, required=False,
    #                     help='SchNet模型的层数')
    # ap.add_argument('--schnet_hidden_channels', default=128, type=int, required=False,
    #                     help='SchNet中隐藏层通道数')
    # ap.add_argument('--schnet_num_filters', default=128, type=int, required=False,
    #                     help='SchNet中过滤器数量')
    # ap.add_argument('--schnet_num_gaussians', default=50, type=int, required=False,
    #                     help='SchNet中用于距离嵌入的高斯函数数量')
    # ap.add_argument('--schnet_g_out_channels', default=2, type=int, required=False,
    #                     help='SchNet输出特征的通道数')
    # 解析参数（args=[]避免命令行参数冲突，适合IDE运行）
    args = ap.parse_args(args=[])
    print(args)  # 打印参数配置
    return args

def run(args):
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(42)

    kg_g, smiles ,three_d_coords = load_data(args.data_path, device=device)
    train_sample, test_sample = get_train_test(
        args.data_path,
        fold_num=args.fold_num,
        label_type=args.label_type,
        condition=args.condition
    )

    # 存储所有折的评估分数
    scores = []
    # 遍历每个交叉验证折
    for i in range(0, args.fold_num):
        # 提取当前折的训练数据（药物对的左右节点ID和标签）
        train_x_left = train_sample[i][:, 0]  # 药物对左侧ID
        train_x_right = train_sample[i][:, 1]  # 药物对右侧ID
        train_y = train_sample[i][:, 2:]  # 交互作用标签

        # 提取当前折的测试数据
        test_x_left = test_sample[i][:, 0]
        test_x_right = test_sample[i][:, 1]
        test_y = test_sample[i][:, 2:]

        # 根据标签类型转换数据类型（多分类用long，其他用float）
        if args.label_type == 'multi_class':
            train_y = torch.from_numpy(train_y).long()
            test_y = torch.from_numpy(test_y).long()
        else:
            train_y = torch.from_numpy(train_y).float()
            test_y = torch.from_numpy(test_y).float()

        # 根据标签类型初始化模型和损失函数
        if args.label_type == 'multi_class':
            # 多分类任务：86种交互类型
            model = ModelDDI(
                kg_g, smiles,three_d_coords,
                86,  # 类别数
                args.condition
            ).to(device)
            loss_func = nn.CrossEntropyLoss()  # 多分类交叉熵损失

        elif args.label_type == 'binary_class':
            # 二分类任务：是否存在交互
            model = ModelDDI(
                kg_g, smiles,three_d_coords,
                1,  # 输出维度
                args.condition
            ).to(device)
            loss_func = nn.BCEWithLogitsLoss()  # 二分类交叉熵损失（含sigmoid）

        # 打印第一折的模型结构
        if i == 0:
            print(model)

        # 划分模型参数：区分需要L2正则化和不需要的参数
        weight_p, bias_bn_emb_p = [], []
        for name, p in model.named_parameters():
            # 偏置、批归一化层、嵌入层不使用L2正则化
            if 'bias' in name or 'bn' in name or 'embedding' in name:
                 bias_bn_emb_p += [p]
            else:
                weight_p += [p]
        model_parameters = [
            {'params': weight_p, 'weight_decay': args.weight_decay},  # 权重参数加L2正则
            {'params': bias_bn_emb_p, 'weight_decay': 0},  # 其他参数不加正则
        ]

        # 初始化优化器（Adam）
        optimizer = optim.Adam(model_parameters, lr=args.lr)
        # 初始化早停机制（耐心值为args.patience）
        early_stopping = EarlyStopping(patience=args.patience, verbose=True)

        best_test_score = None  # 记录当前折的最佳测试分数
        # 开始训练迭代
        for epoch in range(args.epoch):
            # 训练一个 epoch
            train_one_epoch(
                model, loss_func, optimizer,
                train_x_left, train_x_right, train_y,
                i, epoch, args.batch_size,
                args.label_type, device
            )

            # 在测试集上评估
            test_score = test(
                model, loss_func,
                test_x_left, test_x_right, test_y,
                i, epoch, args.batch_size,
                args.label_type, device
            )

            # 提取测试准确率作为早停判断指标
            test_acc = test_score[0]
            # 训练超过50个epoch后启动早停机制（避免初期波动影响）
            if epoch > 50:
                early_stopping(test_acc, model)
                # 如果当前是最佳性能，更新最佳分数
                if early_stopping.counter == 0:
                    best_test_score = test_score
                # 早停条件满足或达到最大epoch，终止训练
                if early_stopping.early_stop or epoch == args.epoch - 1:
                    break

            # 打印当前最佳分数和分隔线
            print(best_test_score)
            print("=" * 100)

        # 保存当前折的最佳分数
        scores.append(best_test_score)
        print('Test set score:', scores)

    # 所有折完成后，计算平均分数并输出
    scores = np.array(scores)
    scores = scores.mean(axis=0)  # 按列求平均（各指标的平均）

    # 根据标签类型输出对应的评估指标
    if args.label_type == 'multi_class':
        print(
            "\033[1;31mFinal DDI result:\n"
            "acc:{:.3f}, f1:{:.3f}, precision:{:.3f}, recall:{:.3f}, kappa:{:.3f}\033[0m"
            .format(scores[0], scores[1], scores[2], scores[3], scores[4])
        )
    elif args.label_type == 'binary_class':
        print(
            "\033[1;31mFinal DDI result:\n"
            "acc:{:.3f}, f1:{:.3f}, precision:{:.3f}, recall:{:.3f}, auc:{:.3f}\033[0m"
            .format(scores[0], scores[1], scores[2], scores[3], scores[4])
        )

if __name__ == '__main__':
    args=parse_args()
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    run(args)

