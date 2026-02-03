import numpy as np

from statistics_calculation.statistics_utils_l2 import compute_scores_l2
from statistics_calculation.constants import *


class statistics_l2:
    def __init__(self, logits, labels, dataset_name, func=JSD_LOSS, finite_sampling=True):
        self.logits = logits
        self.labels = labels
        self.func = func
        self.finite_sampling = finite_sampling
        
        if dataset_name=='CIFAR100':
            self.num_classes = 100
        else:
            self.num_classes = 10
            
        self.func_ess_sup = FUNCS_ESS_SUP[func]
        self.func_ess_inf = FUNCS_ESS_INF[func]

    def certify(self, distances, upper_bound=True):
        
        # compute sample mean and variance                      
        mean_l2, n_l2 = compute_scores_l2(self.logits, self.labels, self.func, self.num_classes, REDUCE_MEAN, return_count=True)
        variance_l2 = compute_scores_l2(self.logits, self.labels, self.func, self.num_classes, REDUCE_VAR_UNBIASED)
        
        # compute certified bounds for each rho
        if upper_bound:
            return np.array([self._certify_upper_bound_at_rho(mean_l2,variance_l2,rho,n_l2) for rho in distances])

        return np.array([self._certify_lower_bound_at_rho(mean_l2,variance_l2,rho,n_l2) for rho in distances])

    def _certify_upper_bound_at_rho(self,m_l2,v_l2,rho,n_l2):
        # account for finite sampling error with union bound (Hoeffding + Maurer)
        if self.finite_sampling:
            width = self.func_ess_sup - self.func_ess_inf            
            m_l2 = min(1, m_l2 + width * np.sqrt(np.log(2 / CONFIDENCE_LEVEL) / (2 * n_l2)))
            v_l2 = (np.sqrt(v_l2) + width * np.sqrt(2 * np.log(2 / CONFIDENCE_LEVEL) / (n_l2 - 1))) ** 2

        rho = rho ** 2
        if rho >= 1 - 1.0 / np.sqrt(1 + (self.func_ess_sup**2 - m_l2) ** 2 / v_l2):
            return self.func_ess_sup
        c = np.sqrt(rho * (2 - rho) * (1 - rho) ** 2)
        upper_bound_l2 = m_l2 + 2 * c * np.sqrt(v_l2) + rho * (2 - rho) * (self.func_ess_sup**2 - m_l2 - v_l2 / (self.func_ess_sup**2 - m_l2))
        
        return upper_bound_l2
               

    def _certify_lower_bound_at_rho(self,m_l2,v_l2,rho,n_l2):
        # account for finite sampling error
        if self.finite_sampling:
            width = self.func_ess_sup - self.func_ess_inf
            m_l2 = max(0, m_l2 + width * np.sqrt(np.log(2 / CONFIDENCE_LEVEL) / (2 * n_l2)))
            v_l2 = (np.sqrt(v_l2) + width * np.sqrt(2 * np.log(2 / CONFIDENCE_LEVEL) / (n_l2 - 1))) ** 2

        rho = rho ** 2
        
        if rho > 1 - np.sqrt(1.0 / (1.0 + m_l2 ** 2 / v_l2)):
            return .0
        c = np.sqrt(rho * (2 - rho) * (1 - rho) ** 2)
        
        lower_bound_l2 = m_l2 - 2 * c * np.sqrt(v_l2) - rho * (2 - rho) * (m_l2 - v_l2 / m_l2)
        return lower_bound_l2
               