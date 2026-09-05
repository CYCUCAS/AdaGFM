import torch
import torch.nn as nn
import torch.nn.functional as F
from adagfm.model import AdaGFM

class AdaGFM_MPT(AdaGFM):
    def __init__(self, backbone, input_dim, hid_dim=None, out_dim=None, dropout=0.1, num_layer=8, pool='mean', model_prompt_space_dim=128,
                 shared_message_tuning=False, residual_flow_tuning=False, adaptive_architecture_tuning=False):
        super().__init__(backbone=backbone, input_dim=input_dim, hid_dim=hid_dim,
                         out_dim=out_dim, num_layer=num_layer, dropout=dropout, pool=pool)
        """AdaGFM with model prompt tuning"""
        assert model_prompt_space_dim > 0
        assert shared_message_tuning or residual_flow_tuning or adaptive_architecture_tuning
        self.mp_space_dim = model_prompt_space_dim
        self.shared_message_tuning = shared_message_tuning
        self.residual_flow_tuning = residual_flow_tuning
        self.adaptive_architecture_tuning = adaptive_architecture_tuning

        self.model_prompt_space = nn.Parameter(torch.Tensor(1, model_prompt_space_dim))
        if self.shared_message_tuning:
            self.smt_proj = nn.ParameterList([
                nn.Linear(model_prompt_space_dim, adagfm_layer.dim_in) for adagfm_layer in self.adagfm_layers
            ])
        if self.residual_flow_tuning:
            self.rft_proj = nn.ParameterList([
                nn.Linear(model_prompt_space_dim, 2) for adagfm_layer in self.adagfm_layers
            ])
        if self.adaptive_architecture_tuning:
            self.aat_proj = nn.Linear(model_prompt_space_dim, self.num_layer)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.normal_(self.model_prompt_space, mean=0.0, std=0.01)
        if self.shared_message_tuning:
            for proj in self.smt_proj:
                proj.reset_parameters()
        if self.residual_flow_tuning:
            for proj in self.rft_proj:
                proj.reset_parameters()
        if self.adaptive_architecture_tuning:
            self.aat_proj.reset_parameters()

    def freeze_pretrained_params(self):
        for param in super().parameters():
            param.requires_grad = False

        self.model_prompt_space.requires_grad = True
        if self.shared_message_tuning:
            for proj in self.smt_proj:
                for param in proj.parameters():
                    param.requires_grad = True
        if self.residual_flow_tuning:
            for proj in self.rft_proj:
                for param in proj.parameters():
                    param.requires_grad = True
        if self.adaptive_architecture_tuning:
            for param in self.aat_proj.parameters():
                param.requires_grad = True

    def forward(self, x, edge_index, batch=None):
        x = self.encoder(x)
        output_list = []
        for idx, adagfm_layer in enumerate(self.adagfm_layers):
            smt = None
            rft = None
            if self.shared_message_tuning:
                smt = self.smt_proj[idx](self.model_prompt_space)
            if self.residual_flow_tuning:
                rft = torch.sigmoid(self.rft_proj[idx](self.model_prompt_space))
            x = adagfm_layer(x, edge_index, smt, rft)
            output_list.append(x)

        if self.adaptive_architecture_tuning:
            aat = F.softmax(self.aat_proj(self.model_prompt_space), dim=-1)  # [1, num_layer]
            stacked_outputs = torch.stack(output_list)  # [num_layer, num_nodes, hidden_dim]
            node_emb = (aat.T.unsqueeze(-1) * stacked_outputs).sum(dim=0)  # [num_nodes, hidden_dim]
        else:
            node_emb = output_list[-1]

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