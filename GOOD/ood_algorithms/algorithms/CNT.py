# based on united contrastive learning of environment and label

from typing import Tuple

import torch
from torch import Tensor
from torch_geometric.data import Batch

from GOOD import register
from GOOD.utils.config_reader import Union, CommonArgs, Munch
from GOOD.utils.initial import reset_random_seed
from GOOD.utils.train import at_stage
from .BaseOOD import BaseOODAlg
from collections import OrderedDict

import torch.nn.functional as F


@register.ood_alg_register
class CNT(BaseOODAlg):

    def __init__(self, config: Union[CommonArgs, Munch]):
        super(CNT, self).__init__(config)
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
        self.coef_cnt = config.ood.extra_param[4]


    def output_postprocess(self, model_output: Tensor, **kwargs) -> Tensor:
        r"""
        Process the raw output of model

        Args:
            model_output (Tensor): model raw output

        Returns (Tensor):
            model raw predictions.

        """
        self.soft_edge_mask, self.hard_edge_mask, self.logit_pre, self.repr_gen, self.repr_pre = model_output
        return self.logit_pre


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
        loss = config.metric.loss_func(raw_pred, targets, reduction='none') * self.coef_task * mask
        self.targets = targets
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
        self.spec_loss['CNT'] = get_info_nce_loss(self.repr_gen,data.env_id) + get_info_nce_loss(self.repr_pre, data.y)

        # self.spec_loss['SIZE'] = self.coef_size * get_size_loss(self.soft_edge_mask)

        self.mean_loss = loss.sum()/mask.sum()
        loss = self.mean_loss + sum(self.spec_loss.values())
        return loss
    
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

def get_info_nce_loss(repr,label):

    loss = 0.0
    for i in range(repr.shape[0]):
        mask = torch.ones(repr.size(0), dtype=torch.bool).cuda()
        pos_index = torch.where(label == label[i])[0]
        mask[pos_index] = False
        pos = repr[mask]
        neg = repr[~mask]
        loss += info_nce_loss(repr[i], pos, neg)/repr.shape[0]
    
    return loss

def info_nce_loss(anchor, positive, negative, temperature=0.5):

    anchor = F.normalize(anchor, dim=0)
    positive = F.normalize(positive, dim=1)
    negative = F.normalize(negative, dim=1)

    pos_sim = torch.exp(torch.matmul(anchor, positive.T))
    neg_sim = torch.exp(torch.matmul(anchor, negative.T))
    loss = -torch.log(pos_sim.sum() / (pos_sim.sum() + neg_sim.sum()))

    return loss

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



