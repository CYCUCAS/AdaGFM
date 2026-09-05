import torch
import torch.nn as nn
from torch_geometric.nn import global_add_pool, global_max_pool, GlobalAttention
from torch_geometric.nn import GCNConv, GATConv, SAGEConv, GINConv, TransformerConv, global_mean_pool


class AdaGFMLayer(nn.Module):
    def __init__(self, backbone, dim_in, dim_out, dropout=0.1):
        super().__init__()
        self.dim_in = dim_in
        self.dim_out = dim_out
        self.dropout = dropout

        self.bn_node_x = nn.BatchNorm1d(dim_out)

        self.act = nn.Sequential(
            nn.LeakyReLU(),
            nn.Dropout(self.dropout),
        )

        self.gfm_layer = backbone(dim_in, dim_out, bias=True)

        self.norm1_local = nn.BatchNorm1d(dim_out)
        self.ff_linear1 = nn.Linear(dim_out, dim_out * 2)
        self.ff_linear2 = nn.Linear(dim_out * 2, dim_out)
        self.act_fn_ff = nn.GELU()
        self.norm2 = nn.BatchNorm1d(dim_out)
        self.ff_dropout1 = nn.Dropout(self.dropout)
        self.ff_dropout2 = nn.Dropout(self.dropout)

    def ffn(self, x):
        """Feed Forward Network"""
        x = self.ff_dropout1(self.act_fn_ff(self.ff_linear1(x)))
        return self.ff_dropout2(self.ff_linear2(x))

    def forward(self, x, edge_index, smt=None, rft=None):
        x_init = x
        if smt is not None:
            x = x + smt
        x = self.gfm_layer(x, edge_index)
        x = self.act(self.bn_node_x(x))
        if rft is not None:
            x = x_init + (1 - rft[:, 0]).view(-1, 1) * x
        else:
            x = x_init + x
        x = self.norm1_local(x)
        if rft is not None:
            x = x +  (1 - rft[:, 1]).view(-1, 1) * self.ffn(x)
        else:
            x = x + self.ffn(x)
        x = self.norm2(x)

        return x

class AdaGFM(torch.nn.Module):
    def __init__(self, backbone, input_dim, hid_dim=None, out_dim=None, num_layer=8, dropout=0.1, pool='mean'):
        super().__init__()
        """
        Args:
            num_layer (int): the number of GNN layers
            num_tasks (int): number of tasks in multi-task learning scenario
            drop_ratio (float): dropout rate
            pool (str): sum, mean, max, attention, set2set
        """
        # Backbone
        if backbone == "GCN":
            GraphConv = GCNConv
        elif backbone == "GAT":
            GraphConv = GATConv
        elif backbone == "GraphSAGE":
            GraphConv = SAGEConv
        elif backbone == "GIN":
            GraphConv = lambda i, h, **kwargs: GINConv(nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, h)))
        elif backbone == "GraphTransformer":
            GraphConv = TransformerConv
        else:
            raise NotImplementedError("Backbone {} is not implemented".format(backbone))

        if hid_dim is None:
            hid_dim = int(0.618 * input_dim)
        if out_dim is None:
            out_dim = hid_dim
            
        self.encoder = nn.Linear(input_dim, hid_dim)
        self.dropout = dropout
        self.num_layer = num_layer

        # AdaGFMLayer
        if num_layer < 2:
            raise ValueError('AdaGFM layer_num should >=2 but you set {}'.format(num_layer))
        elif num_layer == 2:
            self.adagfm_layers = torch.nn.ModuleList([AdaGFMLayer(GraphConv, hid_dim, hid_dim, self.dropout),
                                                    AdaGFMLayer(GraphConv, hid_dim, out_dim, self.dropout)])
        else:
            layers = []
            for i in range(num_layer - 1):
                layers.append(AdaGFMLayer(GraphConv, hid_dim, hid_dim, self.dropout))
            layers.append(AdaGFMLayer(GraphConv, hid_dim, out_dim, self.dropout))
            self.adagfm_layers = torch.nn.ModuleList(layers)

        # Pooling
        if pool == "sum":
            self.pool = global_add_pool
        elif pool == "mean":
            self.pool = global_mean_pool
        elif pool == "max":
            self.pool = global_max_pool
        elif pool == "attention":
            self.pool = GlobalAttention(gate_nn=torch.nn.Linear(out_dim, 1))
        else:
            raise ValueError("Invalid graph pooling type.")

    def forward(self, x, edge_index, batch=None):
        x = self.encoder(x)
        for adagfm_layer in self.adagfm_layers:
            x = adagfm_layer(x, edge_index)
        node_emb = x

        if batch is None:
            return node_emb
        else:
            graph_emb = self.pool(node_emb, batch.long())
            return graph_emb

    def decode(self, z, edge_label_index):
        return (z[edge_label_index[0]] * z[edge_label_index[1]]).sum(dim=-1)

    def decode_all(self, z):
        prob_adj = z @ z.t()
        return (prob_adj > 0).nonzero(as_tuple=False).t()