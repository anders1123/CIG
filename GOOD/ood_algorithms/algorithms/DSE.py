
from typing import Tuple

import torch
from torch import Tensor
from torch.nn.modules import Module
from torch_geometric.data import Batch
import torch.nn.functional as F

from GOOD import register
from GOOD.utils.config_reader import Union, CommonArgs, Munch
from GOOD.utils.initial import reset_random_seed
from GOOD.utils.train import at_stage
from .BaseOOD import BaseOODAlg
from collections import OrderedDict


@register.ood_alg_register
class DSE(BaseOODAlg):
    r"""
    Implementation of D-Seperation method for OOD detection

        Args:
            config (Union[CommonArgs, Munch]): munchified dictionary of args (:obj:`config.device`, :obj:`config.dataset.num_envs`, :obj:`config.ood.ood_param`)
    """

    def __init__(self, config: Union[CommonArgs, Munch]):
        super(DSE, self).__init__(config)
        self.targets = None
        self.node_repr = None
        self.att = None
        self.hard_node_mask = None
        self.soft_node_mask = None
        self.hard_edge_mask = None
        self.soft_edge_mask = None
        self.node_logit_rationale = None

        self.coef_task = config.ood.extra_param[0]
        self.coef_conn = config.ood.extra_param[1]
        # self.coef_size = config.ood.extra_param[2]
        self.div_type = config.ood.extra_param[4]

        self.config = config

    def output_postprocess(self, model_output: Tensor, **kwargs) -> Tensor:
        r"""
        Process the raw output of model

        Args:
            model_output (Tensor): model raw output

        Returns (Tensor):
            model raw predictions.

        """
        self.soft_edge_mask, self.logit_rationale, self.logit_original = model_output
        return self.logit_rationale


    def loss_calculate(self, raw_pred: Tensor, targets: Tensor, mask: Tensor, node_norm: Tensor,
                       config: Union[CommonArgs, Munch]) -> Tensor:
        r"""
        Calculate loss

        Args:
            raw_pred (Tensor): model predictions
            targets (Tensor): input labels
            mask (Tensor): NAN masks for data formats
            node_norm (Tensor): node weights for normalization (for node prediction only)
            config (Union[CommonArgs, Munch]): munchified dictionary of args (:obj:`config.metric.loss_func()`, :obj:`config.model.model_level`)

        .. code-block:: python

            config = munchify({model: {model_level: str('graph')},
                                   metric: {loss_func: Accuracy}
                                   })


        Returns (Tensor):
            cross entropy loss

        """
        loss = config.metric.loss_func(self.logit_rationale, targets, reduction='none') * self.coef_task * mask + \
            config.metric.loss_func(self.logit_original, targets, reduction='none') * self.coef_task * mask
        self.targets = targets
        self.config = config
        return loss

    def loss_postprocess(self, loss: Tensor, data: Batch, mask: Tensor, config: Union[CommonArgs, Munch],
                         **kwargs) -> Tensor:
        r"""
        Process loss based on GSAT algorithm

        Args:
            loss (Tensor): base loss between model predictions and input labels
            data (Batch): input data
            mask (Tensor): NAN masks for data formats
            config (Union[CommonArgs, Munch]): munchified dictionary of args (:obj:`config.device`, :obj:`config.dataset.num_envs`, :obj:`config.ood.ood_param`)

        .. code-block:: python

            config = munchify({device: torch.device('cuda'),
                                   dataset: {num_envs: int(10)},
                                   ood: {ood_param: float(0.1)}
                                   })


        Returns (Tensor):
            loss based on DIR algorithm

        """
        # if config.dataset.dataset_name == 'GOODHIV' and getattr(data, 'domain_id') is not None:
        #     data.env_id = data.domain_id

        # node_mask = self.node_mask * 0.99 + 0.005
        # mask_ent = - node_mask * torch.log(node_mask) - (1 - node_mask) * torch.log(1 - node_mask)

        self.spec_loss = OrderedDict()

        self.spec_loss['CONN'] = self.coef_conn * get_conn_loss(self.soft_edge_mask)
        # self.spec_loss['SIZE'] = self.coef_size * get_size_loss(self.soft_edge_mask)

        self.mean_loss = loss.sum()/mask.sum()
        loss = self.mean_loss + sum(self.spec_loss.values())
        return loss
    
    def set_up(self, model: torch.nn.Module, config: Union[CommonArgs, Munch]):

        self.model: torch.nn.Module = model

        self.params_gen = list(model.feature_mlp.parameters())+list(model.gen.parameters())+list(model.mlp_gen.parameters())
        self.params_pre = list(model.pre.parameters())+list(model.classifier.parameters())

        self.optimizer_gen = torch.optim.Adam(self.params_gen, lr=config.train.lr,
                                          weight_decay=config.train.weight_decay)
        self.optimizer_pre = torch.optim.Adam(self.params_pre, lr=config.train.lr,
                                          weight_decay=config.train.weight_decay)
        self.optimizer = DSEOptimizer(self.optimizer_gen, self.optimizer_pre)

        self.scheduler_gen = torch.optim.lr_scheduler.MultiStepLR(self.optimizer_gen, milestones=config.train.mile_stones,gamma=0.1)
        self.scheduler_pre = torch.optim.lr_scheduler.MultiStepLR(self.optimizer_pre, milestones=config.train.mile_stones,gamma=0.1)
        self.scheduler = DSEScheduler(self.scheduler_gen, self.scheduler_pre)
    
    def backward(self, loss, model, data, edge_weight, ood_algorithm, mask):

        # update parameters of pred and gen
        loss.backward()
        self.optimizer.step()
        self.optimizer.zero_grad()

        # froze the parameters of pred and update the parameters of gen
        for param in self.params_pre:
            param.requires_grad = False

        soft_edge_mask, logit_rationale, logit_original = model(data=data, edge_weight=edge_weight, ood_algorithm=ood_algorithm)

        self.spec_loss['CONN2'] = self.coef_conn * get_conn_loss(soft_edge_mask)

        # convert 1-dim logit to 2-dim for KL divergence calculation
        if logit_rationale.shape[-1] == 1: # for binary classification
            logit_rationale = torch.cat([1-torch.sigmoid(logit_rationale), torch.sigmoid(logit_rationale)], dim=-1)
            logit_original = torch.cat([1-torch.sigmoid(logit_original), torch.sigmoid(logit_original)], dim=-1)
            
        self.spec_loss['TASK2'] = self.coef_task * js_divergence(logit_rationale, logit_original) if self.div_type == 0 else self.coef_task * kl_divergence(logit_rationale, logit_original)

        loss2 = self.spec_loss['CONN2']+self.spec_loss['TASK2']

        loss2.backward()
        self.optimizer_gen.step()
        self.optimizer_gen.zero_grad()

        for param in self.params_pre:
            param.requires_grad = True


class DSEOptimizer:

    def __init__(self, optimizer_gen, optimizer_pre):
        self.optimizer_gen = optimizer_gen
        self.optimizer_pre = optimizer_pre
        
    def zero_grad(self):
        self.optimizer_gen.zero_grad()
        self.optimizer_pre.zero_grad()

    def step(self):
        self.optimizer_gen.step()
        self.optimizer_pre.step()

class DSEScheduler:

    def __init__(self, scheduler_gen, scheduler_pre):
        self.scheduler_gen = scheduler_gen
        self.scheduler_pre = scheduler_pre

    def step(self):
        self.scheduler_gen.step()
        self.scheduler_pre.step()

def kl_divergence(p, q, reduction='batchmean'):
    p = F.softmax(p, dim=-1)
    q = F.softmax(q, dim=-1)
    return F.kl_div(p.log(), q, reduction = reduction)

def js_divergence(p, q, reduction='batchmean'):
    p = F.softmax(p, dim=-1)
    q = F.softmax(q, dim=-1)
    m = 0.5 * (p + q)
    return 0.5 * kl_divergence(p, m, reduction = reduction) + 0.5 * kl_divergence(q, m, reduction = reduction)    
    
def get_size_loss(edge_mask):
    """
    Compute the size loss in PGExp.
    """
    return edge_mask.sum()/edge_mask.size(0)

def get_conn_loss(edge_mask):
    """
    Compute the connectivity loss in PGExp.
    """
    edge_mask = edge_mask * 0.99 + 0.005
    mask_ent = - edge_mask * torch.log(edge_mask) - (1 - edge_mask) * torch.log(1 - edge_mask)
    
    return torch.mean(mask_ent)

def get_conti_loss_like_rnp(hard_node_mask):
    """
    Compute the continuity loss like RNP.
    Inputs:
        z -- (batch_size, sequence_length)
    """
    return torch.mean(torch.abs(hard_node_mask[1:] - hard_node_mask[:-1]))

# def get_conn_loss_by_edge(soft_node_mask, edge_index):
#     """
#     Compute the connectivity loss in PGExp by node.
#     """
#     edge_mask = torch.tensor([(soft_node_mask[edge_index[0][i]] + soft_node_mask[edge_index[1][i]])/2 for i in range(edge_index.shape[-1])]).to(soft_node_mask.device)
    

#     edge_mask_adj = torch.zeros((soft_node_mask.shape[0],soft_node_mask.shape[0]))
#     for i in range(edge_mask.shape[-1]):
#         edge_mask_adj[edge_index[0][i]][edge_index[1][i]] = edge_mask[i]

#     edge_mask = edge_mask * 0.99 + 0.005
#     mask_ent = - edge_mask * torch.log(edge_mask) - (1 - edge_mask) * torch.log(1 - edge_mask)

#     return torch.mean(mask_ent)



