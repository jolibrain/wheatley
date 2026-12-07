#
# Wheatley
# Copyright (c) 2023 Jolibrain
# Authors:
#    Guillaume Infantes <guillaume.infantes@jolibrain.com>
#
#
# This file is part of Wheatley.
#
# Wheatley is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# Wheatley is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with Wheatley. If not, see <https://www.gnu.org/licenses/>.
#

import torch
from generic.mlp import MLP


class DistValue(torch.nn.Module):
    def __init__(self, n_layers, input_dim, hidden_dim, n_quantiles, norm, activation):
        super(DistValue, self).__init__()
        self.input_dim = input_dim
        self.n_quantiles = n_quantiles
        self.center = MLP(n_layers, input_dim, hidden_dim, 1, norm, activation)
        self.deltas = MLP(
            n_layers, input_dim, hidden_dim, n_quantiles - 1, norm, activation
        )
        self.mid_index = int(self.n_quantiles / 2)
        self.left_count = self.mid_index
        self.right_count = (self.n_quantiles - 1) - self.mid_index

    def forward(self, x):
        center_values = self.center(x)
        raw_deltas = self.deltas(x)

        nonneg_deltas = torch.nn.functional.softplus(raw_deltas)

        left_deltas = nonneg_deltas[:, : self.left_count]
        left_cum = left_deltas.flip(-1).cumsum(dim=-1).flip(-1)
        left_vals = center_values - left_cum

        right_deltas = nonneg_deltas[:, self.left_count :]
        right_cum = right_deltas.cumsum(dim=-1)
        right_vals = center_values + right_cum
        values = torch.cat([left_vals, center_values, right_vals], dim=-1).contiguous()

        return values
