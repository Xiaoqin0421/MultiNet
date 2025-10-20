import torch
import torch.nn as nn
from torch.nn import init
import torch.nn.functional as F
import numpy as np


class GraphConv(nn.Module):
    def __init__(self, input_dim, output_dim, add_self=False, normalize_embedding=True,
                 dropout=0.0, bias=True,device = torch.device('cuda:0')):
        super(GraphConv, self).__init__()
        self.add_self = add_self
        self.dropout = dropout
        self.device = device
        if dropout > 0.001:
            self.dropout_layer = nn.Dropout(p=dropout)
        self.normalize_embedding = normalize_embedding
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.weight = nn.Parameter(torch.FloatTensor(input_dim, output_dim)).to(self.device)
        if bias:
            self.bias = nn.Parameter(torch.FloatTensor(output_dim)).to(self.device)
        else:
            self.bias = None
        self.reset_parameters()

    def reset_parameters(self):
        init.xavier_uniform_(self.weight, gain=nn.init.calculate_gain('relu'))
        if self.bias is not None:
            init.constant_(self.bias, 0.0)

    def forward(self, x, adj):
        degree = torch.sum(adj, dim=2).to(self.device)
        degree_with_zeros_handled = torch.where(degree == 0, torch.tensor(float('inf')).to(self.device), degree).to(self.device)
        inv_sqrt_degree = (1.0 / torch.sqrt(degree_with_zeros_handled)).to(self.device)
        inv_sqrt_degree_matrix = torch.diag_embed(inv_sqrt_degree).to(self.device)
        adj = torch.matmul(torch.matmul(inv_sqrt_degree_matrix, adj), inv_sqrt_degree_matrix).to(self.device)
        if self.dropout > 0.001:
            x = self.dropout_layer(x).to(self.device)
        y = torch.matmul(adj, x).to(self.device)
        if self.add_self:
            y += x.to(self.device)
        y = torch.matmul(y, self.weight).to(self.device)
        if self.bias is not None:
            y =( y + self.bias).to(self.device)
        if self.normalize_embedding:
            y = F.normalize(y, p=2, dim=2).to(self.device)
        return y


class SubgraphGCN_Conv(nn.Module):
    def __init__(self,
                 subgraph_num,
                 input_dim,
                 output_dim,
                 add_self=False,
                 normalize_embedding=True, dropout=0.0, bias=False,device = torch.device('cuda:0')
                 ):
        super(SubgraphGCN_Conv,self).__init__()
        self.subgraph_num = subgraph_num
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.dropout = dropout
        self.bias = bias
        self.add_self = add_self
        self.device = device
        self.normalize_embedding = normalize_embedding

        if dropout > 0.001:
            self.dropout_layer = nn.Dropout(p=dropout)
        self.weight = nn.Parameter(torch.FloatTensor(input_dim, output_dim)).to(self.device)
        if bias:
            self.bias = nn.Parameter(torch.FloatTensor(output_dim)).to(self.device)
        else:
            self.bias = None
        self.reset_parameters()

    def reset_parameters(self):
        init.xavier_uniform_(self.weight, gain=nn.init.calculate_gain('relu'))
        if self.bias is not None:
            init.constant_(self.bias, 0.0)

    def forward(self, x, adj):
        degree = torch.sum(adj, dim=2).to(adj.device).to(self.device)
        degree_with_zeros_handled = torch.where(degree == 0, torch.tensor(float('inf')).to(adj.device), degree).to(self.device)
        inv_sqrt_degree = (1.0 / torch.sqrt(degree_with_zeros_handled)).to(self.device)
        inv_sqrt_degree_matrix = torch.diag_embed(inv_sqrt_degree).to(self.device)
        adj = torch.matmul(torch.matmul(inv_sqrt_degree_matrix, adj), inv_sqrt_degree_matrix).to(self.device)
        if self.dropout > 0.001:
            x = self.dropout_layer(x).to(self.device)
        y = torch.matmul(adj.unsqueeze(1).to(self.device), x.to(self.device)).to(self.device)
        if self.add_self:
            y += x.to(self.device)
        y = torch.matmul(y, self.weight).to(self.device)
        if self.bias is not None:
            y = (y + self.bias).to(self.device)
        if self.normalize_embedding:
            y = F.normalize(y, p=2, dim=3).to(self.device)
        return y

class Separated_Subgraphs_GraphConv(nn.Module):
    def __init__(self, input_dim, subgraphs_num, output_dim, bn=True, add_self=False,
                 normalize_embedding=True,
                 dropout=0.0, bias=True,device = torch.device('cuda:0')):
        super(Separated_Subgraphs_GraphConv, self).__init__()
        self.device = device
        self.assign_gcn = GraphConv(input_dim=input_dim, output_dim=subgraphs_num, add_self=add_self,
                                    normalize_embedding=normalize_embedding,
                                    dropout=dropout, bias=bias,device=device)
        self.subgraphs_gcn = SubgraphGCN_Conv(subgraph_num=subgraphs_num,input_dim=input_dim, output_dim=output_dim,
                                                  add_self=add_self,normalize_embedding=normalize_embedding,
                                                  dropout=dropout, bias=bias,device=device)
        self.linear = nn.Linear(output_dim*subgraphs_num, output_dim)
        self.act = nn.ReLU()
        self.bn = bn


    def apply_bn(self, x):
        bn_module = nn.BatchNorm1d(x.size()[1]).to(x.device)
        return bn_module(x)

    def forward(self, x, adj):
        assign_tensor = self.assign_gcn(x, adj).to(self.device)
        if self.bn:
            assign_tensor = self.apply_bn(assign_tensor).to(self.device)
        assign_tensor = nn.Softmax(dim=-1)(assign_tensor).to(self.device)
        sub_feats = torch.zeros(adj.shape[0], assign_tensor.shape[2], adj.shape[1], x.shape[2]).to(self.device)
        for j in range(assign_tensor.shape[2]):
            sub_feats[:, j, :, :] = (x * torch.unsqueeze(assign_tensor[:, :, j], 2)).to(self.device)
        subgraph_x = self.subgraphs_gcn(sub_feats, adj).to(self.device)
        subgraph_x = self.act(subgraph_x).to(self.device)
        subgraph_x = subgraph_x.permute(0, 2, 1, 3).to(self.device)
        subgraph_x = subgraph_x.reshape(subgraph_x.shape[0], subgraph_x.shape[1], -1).to(self.device)
        subgraph_x = self.apply_bn(subgraph_x).to(self.device)
        subgraph_x = self.linear(subgraph_x).to(self.device)
        return subgraph_x,assign_tensor

class Separated_Subgraphs_GNN(nn.Module):
    def __init__(self, input_dim, num_conv, subgraphs_nums, output_dims, label_dim, bn=True, add_self=False,
                 normalize_embedding=True,
                 dropout=0.0, bias=True, args=None,device=torch.device('cuda:0')):
        super(Separated_Subgraphs_GNN, self).__init__()
        self.num_conv = num_conv
        self.fully_dim = 32
        self.device = device
        self.conv = GraphConv(input_dim=input_dim, output_dim=input_dim, add_self=add_self,
                              normalize_embedding=normalize_embedding,
                              dropout=dropout, bias=bias,device = self.device)
        self.conv_modules = nn.ModuleList()
        self.conv_modules.append(
            Separated_Subgraphs_GraphConv(input_dim, subgraphs_nums, output_dims,
                                          bn=bn, add_self=add_self, normalize_embedding=normalize_embedding,
                                          dropout=dropout, bias=bias,device = self.device))

        for i in range(num_conv - 1):
            self.conv_modules.append(
                Separated_Subgraphs_GraphConv(output_dims, subgraphs_nums, output_dims,
                                              bn=bn, add_self=add_self, normalize_embedding=normalize_embedding,
                                              dropout=dropout, bias=bias,device = self.device))
        self.align_conv = GraphConv(input_dim=output_dims, output_dim=subgraphs_nums, add_self=add_self,
                              normalize_embedding=normalize_embedding,
                              dropout=dropout, bias=bias,device = self.device)
        self.linear = nn.Linear(subgraphs_nums * output_dims, label_dim).to(self.device)


    def forward(self, x, adj):
        x = self.conv(x, adj).to(self.device)
        for i in range(self.num_conv):
            x,ass = self.conv_modules[i](x, adj)
            x = x.to(self.device)
            if i == 0:
                self.ass = ass
        S = self.align_conv(x,adj).to(self.device)
        S = F.softmax(S, dim=-1).to(self.device)
        x = torch.transpose(S, 1, 2).matmul(x).to(self.device)
        x = x.reshape(x.shape[0],-1).to(self.device)
        x = self.linear(x).to(self.device)

        return x

    def loss(self, pred, y):
        loss_fn = nn.CrossEntropyLoss()
        loss = loss_fn(pred, y).to(self.device)
        return loss
