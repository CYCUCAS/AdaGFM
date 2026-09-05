import argparse
from adagfm.tasker import NodeTask, GraphTask
from adagfm.utils import seed_everything
from adagfm.utils import get_args
from adagfm.data import load4node, load4graph, load_induced_graph


def get_downstream_task_delegate(args: argparse.Namespace):
    seed_everything(args.seed)

    if args.downstream_task == 'NodeTask':
        data, input_dim, output_dim = load4node(args.dataset_name)
        data = data.to(args.device)
        graphs_list = load_induced_graph(args.dataset_name, data, args.device)

        tasker = NodeTask(pre_train_model_path=args.pre_train_model_path,
                          dataset_name=args.dataset_name, num_layer=args.num_layer,
                          gnn_type=args.gnn_type, hid_dim=args.hid_dim, prompt_type=args.prompt_type,
                          epochs=args.epochs, shot_num=args.shot_num, device=args.device, lr=args.lr, wd=args.decay,
                          batch_size=args.batch_size, data=data, input_dim=input_dim, output_dim=output_dim,
                          graphs_list=graphs_list, mps_dim=args.mps_dim, mpt_smt=args.mpt_smt, mpt_rft=args.mpt_rft, mpt_aat=args.mpt_aat)
    elif args.downstream_task == 'GraphTask':
        input_dim, output_dim, dataset = load4graph(args.dataset_name)

        tasker = GraphTask(pre_train_model_path=args.pre_train_model_path,
                           dataset_name=args.dataset_name, num_layer=args.num_layer, gnn_type=args.gnn_type,
                           hid_dim=args.hid_dim, prompt_type=args.prompt_type, epochs=args.epochs,
                           shot_num=args.shot_num, device=args.device, lr=args.lr, wd=args.decay,
                           batch_size=args.batch_size, dataset=dataset, input_dim=input_dim, output_dim=output_dim,
                           mps_dim=args.mps_dim, mpt_smt=args.mpt_smt, mpt_rft=args.mpt_rft, mpt_aat=args.mpt_aat)
    else:
        raise ValueError(f"Unexpected args.downstream_task type {args.downstream_task}.")

    return tasker


if __name__ == "__main__":
    args = get_args()
    print('dataset_name', args.dataset_name)

    tasker = get_downstream_task_delegate(args=args)

    _, test_acc, std_test_acc, f1, std_f1, roc, std_roc = tasker.run()

    print("Final Accuracy {:.4f}±{:.4f}(std)".format(test_acc, std_test_acc))
    print("Final F1 {:.4f}±{:.4f}(std)".format(f1, std_f1))
    print("Final AUROC {:.4f}±{:.4f}(std)".format(roc, std_roc))
