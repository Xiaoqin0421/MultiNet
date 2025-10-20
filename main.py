import os
import shutil
import time
import torch
import random
import argparse
import numpy as np
import networkx as nx
import torch.nn as nn
import sklearn.metrics as metrics
import torch.nn.functional as F
from torch.autograd import Variable
from torch_geometric.datasets import TUDataset
from torch.utils.data import Dataset, DataLoader

from collections import Counter
import warnings
from model import *

warnings.filterwarnings("ignore")


def get_argparse():
    parser = argparse.ArgumentParser(description='Adaptive Multi-Viewed Subgraph Convolutional Networks')
    parser.add_argument('--bmname', dest='bmname',
                                  help='Name of the benchmark dataset')
    parser.add_argument('--num-conv', dest='num_conv', type=int,
                                 help='number of conv layers')
    parser.add_argument('--output-dims', dest='output_dims',
                                 help='output_dims')
    parser.add_argument('--subgraphs-nums', dest='subgraphs_nums',
                                 help='subgraphs_nums')
    parser.add_argument('--datadir', dest='datadir',
                        help='Directory where benchmark is located')
    parser.add_argument('--cuda', dest='cuda',
                        help='CUDA.')
    parser.add_argument('--max-nodes', dest='max_nodes', type=int,
                        help='Maximum number of nodes (ignore graghs with nodes exceeding the number.')
    parser.add_argument('--lr', dest='lr', type=float,
                        help='Learning rate.')
    parser.add_argument('--weight_decay', dest='weight_decay', type=float,
                        help='weight_decay.')
    parser.add_argument('--clip', dest='clip', type=float,
                        help='Gradient clipping.')
    parser.add_argument('--batch-size', dest='batch_size', type=int,
                        help='Batch size.')
    parser.add_argument('--epochs', dest='num_epochs', type=int,
                        help='Number of epochs to train.')
    parser.add_argument('--feature', dest='feature_type',
                        help='Feature used for encoder. Can be: id, deg')
    parser.add_argument('--bn', dest='bn', action='store_const',
                        const=False, default=True,
                        help='Whether batch normalization is used')
    parser.add_argument('--dropout', dest='dropout', type=float,
                        help='Dropout rate.')
    parser.add_argument('--nobias', dest='bias', action='store_const',
                        const=False, default=True,
                        help='Whether to add bias. Default to True.')
    parser.add_argument('--rand_seed', dest='rand_seed', type=int, default="0",
                        help='random seed (default: 0)')
    parser.set_defaults(datadir='data',
                        bmname="PTC_MR",
                        max_nodes=64,
                        cuda=0,
                        feature_type='default',
                        lr=0.0001,
                        weight_decay=0.001,
                        clip=2.0,
                        bn=True,
                        dropout=0.1,
                        batch_size=32,
                        num_epochs=100,
                        num_conv=3,
                        output_dims=32,
                        subgraphs_nums=8,
                        label_dim=2,
                        rand_seed=0
                        )
    
    return parser.parse_args()

class GraphDataset(Dataset):
    def __init__(self, graphs):
        self.graphs = graphs

    def __len__(self):
        return len(self.graphs)

    def __getitem__(self, idx):
        return self.graphs[idx]

def get_graphset(graphs, args, max_nodes=0):
    print(len(graphs))
    print('Number of graphs: ', len(graphs))
    print('Max, avg, std of graph size: ',
          max([G.num_nodes for G in graphs]), ', '"{0:.2f}".format(np.mean([G.num_nodes for G in graphs])), ', '
               "{0:.2f}".format(np.std([G.num_nodes for G in graphs])))

    graphset = []
    numnum=0
    for G in graphs:
        adj_matrix = torch.zeros((G.num_nodes, G.num_nodes))
        adj_matrix[G.edge_index[0], G.edge_index[1]] = 1
        if max_nodes - G.num_nodes >= 0:
            adj_padded = torch.zeros((max_nodes, max_nodes))
            adj_padded[:G.num_nodes, :G.num_nodes] = adj_matrix + torch.eye(G.num_nodes)
            numnum += 1
        else:
            adj_padded = adj_matrix[:max_nodes, :max_nodes] + torch.eye(max_nodes)
        if args.feature_type == 'default':
            feat = G.x
            if max_nodes - G.num_nodes >= 0:
                feat = F.pad(feat, (0, 0, 0, max_nodes - G.num_nodes), 'constant', value=0)
            else:
                feat = feat[:max_nodes, :]
        elif args.feature_type == 'deg':
            max_deg = 5
            degs = torch.sum(adj_matrix, dim=1).int()
            degs[degs > max_deg] = max_deg
            feat = torch.zeros((len(degs), max_deg + 1))
            feat[torch.arange(len(degs)), degs] = 1

            if max_nodes - G.num_nodes >= 0:
                feat = F.pad(feat, (0, 0, 0, max_nodes - G.num_nodes), 'constant', value=0)
            else:
                feat = feat[:max_nodes, :]
        elif args.feature_type == 'deg_distribution':
            degs = torch.sum(adj_matrix, dim=1).int()
            degs_sum = torch.sum(degs, dim=0).int()
            feat = degs / degs_sum
            feat = torch.unsqueeze(feat, 1)
            if max_nodes - G.num_nodes >= 0:
                feat = F.pad(feat, (0, 0, 0, max_nodes - G.num_nodes), 'constant', value=0)
            else:
                feat = feat[:max_nodes, :]

        graphset.append({'adj': adj_padded,
                         'feats': feat,
                         'label': G.y,
                         'num_nodes': G.num_nodes})
    print(numnum)

    return graphset, feat.shape[1]


def prepare_val_data(graphs, args, val_idx):
    val_size = len(graphs) // 10
    train_graphs = graphs[:val_idx * val_size]
    if val_idx < 9:
        train_graphs = train_graphs + graphs[(val_idx + 1) * val_size:]
    test_graphs = graphs[val_idx * val_size: (val_idx + 1) * val_size]
    print('Num training graphs: ', len(train_graphs),
          '; Num validation graphs: ', len(test_graphs))

    # minibatch
    dataset_sampler = GraphDataset(train_graphs)
    train_dataset_loader = DataLoader(
        dataset_sampler,
        batch_size=args.batch_size,
        shuffle=True)
    dataset_sampler = GraphDataset(test_graphs)
    test_dataset_loader = DataLoader(
        dataset_sampler,
        batch_size=args.batch_size,
        shuffle=True)
    return train_dataset_loader, test_dataset_loader


def train(dataset, test_dataset, model, args, device):
    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr, weight_decay=args.weight_decay)
    iter = 0
    for epoch in range(args.num_epochs):
        total_time = 0
        avg_loss = 0.0
        model.train()
        for batch_idx, data in enumerate(dataset):
            begin_time = time.time()
            model.zero_grad()
            adj = Variable(data['adj'].float(), requires_grad=False).to(device)
            h0 = Variable(data['feats'].float()).to(device)
            labels = torch.squeeze(Variable(data['label'].long()).to(device))
            ypred = model(h0, adj).to(device)

            loss = model.loss(ypred, labels).to(device)

            loss.backward()
            # nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            optimizer.step()
            iter += 1
            avg_loss += loss
            elapsed = time.time() - begin_time
            total_time += elapsed

        avg_loss /= batch_idx + 1
        if epoch % 10 == 0:
            model.eval()
            acc = evaluate(dataset, model, args,device)
            test_acc = evaluate(test_dataset, model, args,device)
            print('Epoch: ', epoch, ' Avg loss: ', avg_loss.item(), '; train acc: ', acc, '; test acc: ', test_acc, '; epoch time: ', total_time)
    return model, test_acc


def evaluate(dataset, model, args,device):
    model.eval()

    labels = []
    preds = []
    for batch_idx, data in enumerate(dataset):
        adj = Variable(data['adj'].float(), requires_grad=False).to(device)
        h0 = Variable(data['feats'].float()).to(device)
        labels.append(torch.squeeze(data['label'].long()).numpy())

        ypred = model(h0, adj)
        _, indices = torch.max(ypred, 1)
        preds.append(indices.cpu().data.numpy())
    labels = np.concatenate(labels, axis=0)
    preds = np.concatenate(preds, axis=0)

    result =  metrics.accuracy_score(labels, preds)
    return result


def main():
    args = get_argparse()
    print(args)
    rand_seed = args.rand_seed
    torch.manual_seed(rand_seed)
    np.random.seed(rand_seed)
    device = torch.device('cuda:' + str(args.cuda) if torch.cuda.is_available() else 'cpu')
    print(device)
    graphs_ = TUDataset(root='/tmp/TUDataset', name=args.bmname)
    graphs = graphs_.shuffle()
    graphset, input_dim = get_graphset(graphs, args, max_nodes=args.max_nodes)
    train_dataset, test_dataset = prepare_val_data(graphset, args, 0)
    model = Separated_Subgraphs_GNN(input_dim=input_dim, num_conv=args.num_conv,
                                            subgraphs_nums=args.subgraphs_nums,
                                            output_dims=args.output_dims, label_dim=args.label_dim,
                                            bn=args.bn, add_self=False, dropout=args.dropout, args=args, device=device).to(device)
    model, test_acc = train(train_dataset, test_dataset, model, args, device)
    print("test_acc: ", test_acc)


if __name__ == "__main__":
    main()
