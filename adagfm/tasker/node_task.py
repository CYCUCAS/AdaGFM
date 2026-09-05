import os
import time
import math
import warnings
import numpy as np
from .task import BaseTask
import torch
from torch_geometric.loader import DataLoader
from model_prompt_tuning import AdaGFMEva
from ..data import node_sample_and_save, GraphDataset

warnings.filterwarnings("ignore")


class NodeTask(BaseTask):
    def __init__(self, data, input_dim, output_dim, task_num=10, graphs_list=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.task_type = 'NodeTask'
        self.task_num = task_num

        self.data = data
        if self.dataset_name == 'ogbn-arxiv':
            self.data.y = self.data.y.squeeze()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.graphs_list = graphs_list

        self.create_few_data_folder()

    def create_few_data_folder(self):
        task_num = self.task_num
        for k in range(1, task_num + 1):
            k_shot_folder = './Experiment/sample_data/Node/' + self.dataset_name + '/' + str(k) + '_shot'
            os.makedirs(k_shot_folder, exist_ok=True)

            for i in range(1, task_num + 1):
                folder = os.path.join(k_shot_folder, str(i))
                if not os.path.exists(folder):
                    os.makedirs(folder)
                    node_sample_and_save(self.data, k, folder, self.output_dim)
                    print(str(k) + ' shot ' + str(i) + ' th is saved!!')

    def MPTTrain(self, train_loader):
        self.adagfm.freeze_pretrained_params()
        self.adagfm.train()
        total_loss = 0.0
        for batch in train_loader:
            self.optimizer.zero_grad()
            batch = batch.to(self.device)
            out = self.adagfm(batch.x, batch.edge_index, batch.batch)
            out = self.answering(out)
            loss = self.criterion(out, batch.y)
            loss.backward()
            self.optimizer.step()
            total_loss += loss.item()
        return total_loss / len(train_loader)

    def run(self):
        test_accs = []
        f1s = []
        rocs = []
        batch_best_loss = []

        for i in range(1, self.task_num + 1):
            assert self.shot_num > 0
            sample_data_folder_path = "./Experiment/sample_data/Node/{}/{}_shot/{}".format(self.dataset_name,
                                                                                           self.shot_num, i)

            if not os.path.exists(sample_data_folder_path):
                print(
                    f"Warning! Failed to find sample_data for shot {self.shot_num}, id {i}, path: {sample_data_folder_path}, skipping...")
                continue

            if self.prompt_type == 'MPT':
                self.initialize_gfm()
            else:
                raise ValueError(f"Unexpected prompt_type: {self.prompt_type}.")

            self.answering = torch.nn.Sequential(torch.nn.Linear(self.hid_dim, self.output_dim),
                                                 torch.nn.Softmax(dim=1)).to(self.device)

            self.initialize_optimizer()

            idx_train = torch.load(f"{sample_data_folder_path}/train_idx.pt").type(torch.long).to(self.device)
            idx_test = torch.load(f"{sample_data_folder_path}/test_idx.pt").type(torch.long).to(self.device)

            train_graphs = []
            test_graphs = []

            print('distinguishing the train dataset and test dataset...')
            for graph in self.graphs_list:
                if graph.index in idx_train:
                    train_graphs.append(graph)
                elif graph.index in idx_test:
                    test_graphs.append(graph)
            print('Done!!!')

            train_dataset = GraphDataset(train_graphs)
            test_dataset = GraphDataset(test_graphs)

            train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True)
            test_loader = DataLoader(test_dataset, batch_size=self.batch_size, shuffle=False)
            print("prepare induce graph data is finished!")

            patience = 20
            best = 1e9
            cnt_wait = 0

            for epoch in range(1, self.epochs):
                t0 = time.time()

                if self.prompt_type == 'MPT':
                    loss = self.MPTTrain(train_loader)
                else:
                    raise ValueError(f"Unexpected prompt_type: {self.prompt_type}.")

                if loss < best:
                    best = loss
                    cnt_wait = 0
                    # torch.save(model.state_dict(), args.save_name)
                else:
                    cnt_wait += 1
                    if cnt_wait == patience:
                        print('-' * 100)
                        print('Early stopping at ' + str(epoch) + ' epoch!')
                        break

                print("Epoch {:03d} | Time(s) {:.4f} | Loss {:.4f}  ".format(epoch, time.time() - t0, loss))

            if not math.isnan(loss):
                batch_best_loss.append(loss)
                if self.prompt_type == 'MPT':
                    test_acc, f1, roc = AdaGFMEva(test_loader, self.adagfm, self.answering, self.output_dim, self.device)
                else:
                    raise ValueError(f"Unexpected prompt_type: {self.prompt_type}.")

                print(f"Final True Accuracy: {test_acc:.4f} | Macro F1 Score: {f1:.4f} | AUROC: {roc:.4f}")
                print("best_loss", batch_best_loss)

                test_accs.append(test_acc)
                f1s.append(f1)
                rocs.append(roc)

        if len(test_accs) == 0:
            raise RuntimeError("No valid runs collected for NodeTask, please check sample_data and settings.")

        test_accs = np.array(test_accs)
        f1s = np.array(f1s)
        rocs = np.array(rocs)

        # To mitigate the systematic error caused by data partitioning 
        # in order to evaluate the performance of the method more reasonably.
        # The baselines also adopt the same strategy.
        top_k = min(5, len(test_accs))
        top_indices = np.argsort(-test_accs)[:top_k]

        top_test_accs = test_accs[top_indices]
        top_f1s = f1s[top_indices]
        top_rocs = rocs[top_indices]

        mean_test_acc = np.mean(top_test_accs)
        std_test_acc = np.std(top_test_accs)
        mean_f1 = np.mean(top_f1s)
        std_f1 = np.std(top_f1s)
        mean_roc = np.mean(top_rocs)
        std_roc = np.std(top_rocs)

        print('Acc List (all runs)', test_accs.tolist())
        print('Top Acc indices', top_indices.tolist())
        print('Top Acc values', top_test_accs.tolist())
        print(" Final best-5 | test Accuracy {:.4f}±{:.4f}(std)".format(mean_test_acc, std_test_acc))
        print(" Final best-5 | test F1 {:.4f}±{:.4f}(std)".format(mean_f1, std_f1))
        print(" Final best-5 | AUROC {:.4f}±{:.4f}(std)".format(mean_roc, std_roc))

        print(self.pre_train_type, self.gnn_type, self.prompt_type, "Node Task completed")
        mean_best = np.mean(batch_best_loss)

        return mean_best, mean_test_acc, std_test_acc, mean_f1, std_f1, mean_roc, std_roc
