from __future__ import absolute_import, print_function
import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F
import math
from utils.utils import kl_loss, Gaussian

class GatheringLoss(nn.Module):
    def __init__(self,reduce=True):
        super(GatheringLoss, self).__init__()
        self.reduce = reduce
        self.similarity_function = torch.nn.CosineSimilarity(dim=-1)

    def get_score(self, query, key):
        score = torch.einsum('btc,bmc->btm', query, key)
        score = F.softmax(score, dim=-1)
        return score

    def forward(self, queries, items):
        loss_mse = torch.nn.MSELoss(reduce=self.reduce)
        queries = queries.contiguous()
        score = self.get_score(queries, items)
        _, indices = torch.topk(score, 1, dim=-1)

        indices_items = items.gather(dim=1, index=indices.expand(-1, -1, items.size(-1)))

        gathering_loss = loss_mse(queries, indices_items)
        if self.reduce:
            return gathering_loss
        gathering_loss = torch.sum(gathering_loss, dim=-1)
        gathering_loss = gathering_loss.contiguous()
        return gathering_loss


class KLLoss(nn.Module):
    def __init__(self,device,reduce=True):
        super(KLLoss, self).__init__()
        self.reduce = reduce
        self.device = device

        self.similarity_function = torch.nn.CosineSimilarity(dim=-1)
    def get_score(self, query, key):
        score = torch.einsum('btc,bmc->btm', query, key)
        score = F.softmax(score, dim=-1)
        return score

    def forward(self, queries, items,sigma):
        queries = queries.contiguous()
        score = self.get_score(queries, items)

        prior = Gaussian(score, sigma,self.device)
        kld_loss = kl_loss(prior , score) + kl_loss(score, prior)
        kld_loss = kld_loss.contiguous()
        return kld_loss
class ContrastLoss(torch.nn.Module):
    def __init__(self, temperature,d_model, device):
        super(ContrastLoss, self).__init__()
        self.temperature = temperature
        self.device = device
        self.similarity_function = torch.nn.CosineSimilarity(dim=-1)
        self.lsoftmax = torch.nn.LogSoftmax(dim=-1)
        self.criterion = torch.nn.CrossEntropyLoss(reduction="sum")
        self.lsoftmax = nn.LogSoftmax()
        self.d_model = d_model
    def get_score(self, query, key):
        score = torch.einsum("btc,bmc->btm", query, key)
        soft_score = F.softmax(score, dim=-1)
        return soft_score, score
    def euclidean_distance(self,A,B):
        diff = A - B
        squared_diff = torch.sum(diff ** 2, dim=-1)
        euclidean_distance = torch.sqrt(squared_diff)
        return euclidean_distance
    def forward(self, queries, items,sigma):
        batch_size = queries.size(0)
        timestep = queries.size(1)
        queries = queries.contiguous()
        soft_score, score = self.get_score(queries, items)
        distribution = torch.distributions.Categorical(logits= score)
        indices = distribution.sample()
        prior = Gaussian(soft_score, sigma,self.device)
        kld_loss = torch.mean(kl_loss(prior , soft_score)) + torch.mean(kl_loss(soft_score ,prior))
        loss_mse = nn.MSELoss(reduce=False)
        _, indices_soft = torch.topk(soft_score, 1, dim=-1)
        indices_items = items.gather(dim=1, index=indices.unsqueeze(-1).expand(-1, -1, items.size(-1)))
        indices_soft_items = items.gather(dim=1, index=indices_soft.expand(-1, -1, items.size(-1)))
        weight = torch.sum(loss_mse(indices_items, indices_soft_items),dim=-1)
        gather_loss = torch.sum(torch.sum(loss_mse(queries, indices_soft_items),dim=-1))
        gather_loss /= batch_size * timestep

        logits = torch.einsum("btc,bmc->btm",queries, items)
        logits /= self.temperature
        nec = self.lsoftmax(logits)
        contrast_loss = nec.gather(dim=2, index=indices.unsqueeze(-1))
        contrast_loss = torch.sum(contrast_loss)  # T
        contrast_loss /= -1. * batch_size * timestep
        return contrast_loss, gather_loss,kld_loss
