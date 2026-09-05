import argparse

from adagfm.defines import GRAPH_TASKS, NODE_TASKS
from adagfm.pretrain import Edgepred_GPPT, Edgepred_Gprompt, GraphCL, SimGRACE, DGI, GraphMAE
from adagfm.utils import seed_everything
from adagfm.utils import get_args


def get_pretrain_task_by_dataset_name(dataset_name: str) -> str:
    if dataset_name in GRAPH_TASKS:
        return "GraphTask"
    elif dataset_name in NODE_TASKS:
        return "NodeTask"
    else:
        raise ValueError(f"Does not support this kind of dataset {dataset_name}.")


def get_pretrain_task_delegate(args: argparse.Namespace):
    seed_everything(args.seed)
    if args.pretrain_task == 'SimGRACE':
        pt = SimGRACE(dataset_name=args.dataset_name, gnn_type=args.gnn_type, hid_dim=args.hid_dim, gln=args.num_layer,
                      num_epoch=args.epochs, device=args.device, num_workers=args.num_workers)
    elif args.pretrain_task == 'GraphCL':
        pt = GraphCL(dataset_name=args.dataset_name, gnn_type=args.gnn_type, hid_dim=args.hid_dim, gln=args.num_layer,
                     num_epoch=args.epochs, device=args.device, num_workers=args.num_workers)
    elif args.pretrain_task == 'Edgepred_GPPT':
        pt = Edgepred_GPPT(dataset_name=args.dataset_name, gnn_type=args.gnn_type, hid_dim=args.hid_dim,
                           gln=args.num_layer, num_epoch=args.epochs, device=args.device, num_workers=args.num_workers)
    elif args.pretrain_task == 'Edgepred_Gprompt':
        pt = Edgepred_Gprompt(dataset_name=args.dataset_name, gnn_type=args.gnn_type, hid_dim=args.hid_dim,
                              gln=args.num_layer, num_epoch=args.epochs, device=args.device,
                              num_workers=args.num_workers)
    elif args.pretrain_task == 'DGI':
        pt = DGI(dataset_name=args.dataset_name, gnn_type=args.gnn_type, hid_dim=args.hid_dim, gln=args.num_layer,
                 num_epoch=args.epochs, device=args.device, num_workers=args.num_workers)
    elif args.pretrain_task == 'GraphMAE':
        pt = GraphMAE(dataset_name=args.dataset_name, gnn_type=args.gnn_type, hid_dim=args.hid_dim, gln=args.num_layer,
                      num_epoch=args.epochs, device=args.device,
                      mask_rate=0.75, drop_edge_rate=0.0, replace_rate=0.1, loss_fn='sce', alpha_l=2,
                      num_workers=args.num_workers)
    else:
        raise ValueError(f"Unexpected args.pretrain_task type: {args.pretrain_task}.")
    return pt


if __name__ == "__main__":
    args = get_args()
    pt = get_pretrain_task_delegate(args=args)
    pt.pretrain()