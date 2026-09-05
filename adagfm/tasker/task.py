import torch
from torch import optim
from model_prompt_tuning import AdaGFM_MPT


class BaseTask:
    def __init__(self, pre_train_model_path='None', gnn_type='GCN',
                 hid_dim=128, num_layer=2, dataset_name='Cora', prompt_type='None', epochs=100, shot_num=1,
                 device: int = 5, lr=0.001, wd=5e-4,
                 batch_size=16, mps_dim=128, mpt_smt=False, mpt_rft=False, mpt_aat=False):

        self.pre_train_model_path = pre_train_model_path
        self.pre_train_type = self.return_pre_train_type(pre_train_model_path)
        self.device = torch.device('cuda:' + str(device) if torch.cuda.is_available() else 'cpu')
        self.hid_dim = hid_dim
        self.num_layer = num_layer
        self.dataset_name = dataset_name
        self.shot_num = shot_num
        self.gnn_type = gnn_type
        self.prompt_type = prompt_type
        self.epochs = epochs
        self.lr = lr
        self.wd = wd
        self.batch_size = batch_size
        self.mps_dim = mps_dim
        self.mpt_smt = mpt_smt
        self.mpt_rft = mpt_rft
        self.mpt_aat = mpt_aat
        self.initialize_lossfn()

    def initialize_lossfn(self):
        self.criterion = torch.nn.CrossEntropyLoss()

    def initialize_optimizer(self):
        if self.prompt_type == 'MPT':
            model_param_group = []
            model_param_group.append({"params": self.adagfm.model_prompt_space})
            if self.mpt_smt:
                model_param_group.append({"params": self.adagfm.smt_proj.parameters()})
            if self.mpt_rft:
                model_param_group.append({"params": self.adagfm.rft_proj.parameters()})
            if self.mpt_aat:
                model_param_group.append({"params": self.adagfm.aat_proj.parameters()})
            model_param_group.append({"params": self.answering.parameters()})
            self.optimizer = optim.Adam(model_param_group, lr=self.lr, weight_decay=self.wd)

    def initialize_gfm(self):
        self.adagfm = AdaGFM_MPT(backbone=self.gnn_type, input_dim=self.input_dim, hid_dim=self.hid_dim,
                                 num_layer=self.num_layer, model_prompt_space_dim=self.mps_dim,
                                 shared_message_tuning=self.mpt_smt, residual_flow_tuning=self.mpt_rft,
                                 adaptive_architecture_tuning=self.mpt_aat)
        self.adagfm.to(self.device)
        print(self.adagfm)

        if self.pre_train_model_path != 'None':
            if self.gnn_type not in self.pre_train_model_path:
                raise ValueError(f"the Downstream gnn '{self.gnn_type}' does not match the pre-train model")
            if self.dataset_name not in self.pre_train_model_path:
                raise ValueError(
                    f"the Downstream dataset '{self.dataset_name}' does not match the pre-train dataset")

            pretrained_dict = torch.load(self.pre_train_model_path, map_location='cpu')
            model_dict = self.adagfm.state_dict()
            pretrained_dict = {k: v for k, v in pretrained_dict.items() if k in model_dict}
            model_dict.update(pretrained_dict)

            self.adagfm.load_state_dict(model_dict)
            self.adagfm.to(self.device)

            print("Successfully loaded pre-trained weights!")
    def return_pre_train_type(self, pre_train_model_path):
        names = ['DGI', 'GraphMAE', 'Edgepred_GPPT', 'Edgepred_Gprompt', 'GraphCL', 'SimGRACE']
        for name in names:
            if name in pre_train_model_path:
                return name
