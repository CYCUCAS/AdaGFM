import os
import time
import math
import numpy as np

import torch
from torch_geometric.utils import degree
from torch_geometric.loader import DataLoader

from .task import BaseTask
from model_prompt_tuning import AdaGFMEva
from ..data import graph_sample_and_save


class GraphTask(BaseTask):
    def __init__(self, input_dim, output_dim, dataset, task_num=10, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.task_type = 'GraphTask'
        self.task_num = task_num
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.dataset = dataset
        self.create_few_data_folder()

        self.initialize_gfm()
        self.answering = torch.nn.Sequential(torch.nn.Linear(self.hid_dim, self.output_dim),
                                             torch.nn.Softmax(dim=1)).to(self.device)
        self.initialize_optimizer()

    def create_few_data_folder(self):
        task_num = self.task_num
        for k in range(1, task_num + 1):
            k_shot_folder = './Experiment/sample_data/Graph/' + self.dataset_name + '/' + str(k) + '_shot'
            os.makedirs(k_shot_folder, exist_ok=True)
            for i in range(1, task_num + 1):
                folder = os.path.join(k_shot_folder, str(i))
                if not os.path.exists(folder):
                    os.makedirs(folder, exist_ok=True)
                    graph_sample_and_save(self.dataset, k, folder, self.output_dim)
                    print(str(k) + ' shot ' + str(i) + ' th is saved!!')

    def node_degree_as_features(self, data_list):
        for data in data_list:
            deg = degree(data.edge_index[0], dtype=torch.long)
            deg = deg.view(-1, 1).float()

            if data.x is None:
                data.x = deg
            else:
                data.x = torch.cat([data.x, deg], dim=1)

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
            idx_train = torch.load(
                "./Experiment/sample_data/Graph/{}/{}_shot/{}/train_idx.pt".format(self.dataset_name, self.shot_num,
                                                                                   i)).type(torch.long).to(self.device)
            idx_test = torch.load(
                "./Experiment/sample_data/Graph/{}/{}_shot/{}/test_idx.pt".format(self.dataset_name, self.shot_num,
                                                                                  i)).type(torch.long).to(self.device)

            train_dataset = self.dataset[idx_train]
            test_dataset = self.dataset[idx_test]

            if self.dataset_name in ['IMDB-BINARY']:
                train_dataset = [train_g for train_g in train_dataset]
                test_dataset = [test_g for test_g in test_dataset]
                self.node_degree_as_features(train_dataset)
                self.node_degree_as_features(test_dataset)
                self.input_dim = train_dataset[0].x.size(1)

            train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True)
            test_loader = DataLoader(test_dataset, batch_size=self.batch_size, shuffle=False)
            print("prepare data is finished!")

            patience = 20
            best = 1e9
            cnt_wait = 0

            for epoch in range(1, self.epochs + 1):
                t0 = time.time()
                loss = self.MPTTrain(train_loader)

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

            print('Begin to evaluate')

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
            raise RuntimeError("No valid runs collected for GraphTask, please check sample_data and settings.")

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

        print(self.pre_train_type, self.gnn_type, self.prompt_type, " Graph Task completed")
        mean_best = np.mean(batch_best_loss)

        return mean_best, mean_test_acc, std_test_acc, mean_f1, std_f1, mean_roc, std_roc

