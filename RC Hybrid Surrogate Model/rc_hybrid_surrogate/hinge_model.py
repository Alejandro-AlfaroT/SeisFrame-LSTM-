"""The hinge model: a graph encoder run once, one frame-level LSTM, and one recurrent cell per hinge with shared weights.

Layout (decision record of 2026-11-12):

  1. graph encoder   the design's graph (grid nodes, floor nodes, members in both directions) is encoded once per
                     sample by message passing; nothing in it depends on time;
  2. frame LSTM      the only part that sees the ground motion: both components on the 0.02 s clock, with a context
                     vector of the building (pooled node states, building-level inputs, peak ground accelerations)
                     given at every step. An auxiliary head reads the floor displacements from its state;
  3. hinge cell      one recurrent cell with the same weights for every spring, driven by the frame state and by the
                     spring's own static embedding (its inputs and the states of its joint and of the node at the far
                     end of its member), which also sets its initial state. No predicted value is fed back in. The cell
                     is a GRU (hinge_cell "gru", the baseline) or a unidirectional LSTM ("lstm", 2026-11-16): same
                     input, hidden width and head; its hidden state starts from the same learned initializer and its
                     cell state from zero (lstm_cell_init "zero") or from its own learned initializer ("learned").

Outputs per spring and clock step, both measured from the gravity state (clock row 0):

  moment ratio      m_t = B tanh(atanh(m_gravity / B) + z_t - z_0)     bounded by B, equal to the gravity ratio at row 0
  plastic rotation  p_t = q_t - q_0                                    zero at row 0

so the gravity state is reproduced by construction and the moment ratio cannot leave (-B, B). B is a little above the
capping ratio of the installed springs. Springs can be given in any subset and any order: each one is computed from
the shared frame state alone, so a subset gives the same values as the full set.

Plastic head (2026-11-17, GATED_HEAD_DESIGN_NOTE.md in research/hinge_imk_loss_20261116): plastic_head "level" (the
default, as above) or "gated". The gated head reads the head's second channel z as the size of a plastic increment:

  d_t = sign(m_t) g_t GATE_SCALE relu(z_t + GATE_OFFSET)   for t >= 1,    p_t = d_1 + ... + d_t,    p_0 = 0
  g_t = 0 where the predicted moment unloads (m_t m_t-1 > 0 and |m_t| < |m_t-1| - GATE_FALL), otherwise 1

so a plastic increment never opposes the predicted moment and is exactly zero while it unloads (the IMK rules R1 and
R2 of the reference histories), whatever the weights. The sign and the gate pass no gradient; the relu passes the
gradient of softplus while its value stays exactly relu. The moment channel is the same in both heads.

gate_gradient (2026-11-17): "full" passes the running sum's own gradient, in which each increment receives the error of
every later step; measured on the 75-building inventory, it is about 25 times the level head's gradient and stalls the
shared layers. "local" keeps the same values and passes each increment only its own step's error.
"""

from __future__ import annotations

import hashlib

import torch
from torch import nn

MOMENT_BOUND = 1.15
HINGE_CELLS = ("gru", "lstm")
LSTM_CELL_INITS = ("zero", "learned")
PLASTIC_HEADS = ("level", "gated")
GATE_SCALE = 0.05         # increment per unit of relu(z + GATE_OFFSET), in 0.01 rad (reference: p99 0.06, largest 0.24)
GATE_OFFSET = -0.5        # increments start at zero: the head's channel is about -0.14 at initialisation
GATE_FALL = 1e-3          # unloading: |m| falls by more than this over one clock step at the same sign (= IMK_FALL)
GATE_GRADIENTS = ("full", "local")


def derived_seed(seed, name):
    """A seed for one named module of the model, the same for that module whatever the rest of the model holds."""
    return int.from_bytes(hashlib.sha256(f"{int(seed)}:{name}".encode("utf-8")).digest()[:8], "little") % (2 ** 63)


def _mlp(sizes, final_activation=False):
    layers = []
    for index in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[index], sizes[index + 1]))
        if index < len(sizes) - 2 or final_activation:
            layers.append(nn.SiLU())
    return nn.Sequential(*layers)


def _relu_softplus_gradient(x):
    """relu(x) in value (exactly), with the gradient of softplus(x), so a unit below zero still learns."""
    smooth = nn.functional.softplus(x)
    return torch.relu(x).detach() + (smooth - smooth.detach())


def gated_plastic(ratio, raw, scale=GATE_SCALE, offset=GATE_OFFSET, fall=GATE_FALL, gradient="full"):
    """Plastic rotation (n, rows) of the gated head (see the module text) from the moment ratio and the head's raw
    plastic channel, both (n, rows). ``gradient``: "full" or "local" (same values; see the module text)."""
    held = ratio.detach()
    unloading = (held[:, 1:] * held[:, :-1] > 0) & (held[:, 1:].abs() < held[:, :-1].abs() - fall)
    size = scale * _relu_softplus_gradient(raw[:, 1:] + offset)
    step = torch.where(unloading, torch.zeros_like(size), torch.sign(held[:, 1:]) * size)
    steps = torch.cat([torch.zeros_like(raw[:, :1]), step], dim=1)
    total = torch.cumsum(steps, dim=1)
    if gradient == "local":
        return total.detach() + (steps - steps.detach())
    return total


class MessageLayer(nn.Module):
    """One round of message passing: each node gathers the mean message of its incoming edges and updates its state."""

    def __init__(self, hidden):
        super().__init__()
        self.message = _mlp([3 * hidden, hidden, hidden])
        self.update = _mlp([2 * hidden, hidden, hidden])
        self.norm = nn.LayerNorm(hidden)

    def forward(self, node, edge, edge_index):
        source, target = edge_index
        message = self.message(torch.cat([node[source], node[target], edge], dim=-1))
        total = torch.zeros_like(node).index_add_(0, target, message)
        count = torch.zeros(node.shape[0], 1, device=node.device, dtype=node.dtype).index_add_(
            0, target, torch.ones(len(target), 1, device=node.device, dtype=node.dtype))
        return self.norm(node + self.update(torch.cat([node, total / count.clamp(min=1.0)], dim=-1)))


class GraphEncoder(nn.Module):
    def __init__(self, node_dim, edge_dim, hidden, layers):
        super().__init__()
        self.node_in = _mlp([node_dim, hidden, hidden])
        self.edge_in = _mlp([edge_dim, hidden, hidden])
        self.layers = nn.ModuleList(MessageLayer(hidden) for _ in range(layers))

    def forward(self, node_x, edge_attr, edge_index):
        node, edge = self.node_in(node_x), self.edge_in(edge_attr)
        for layer in self.layers:
            node = layer(node, edge, edge_index)
        return node


class HingeModel(nn.Module):
    """See the module text. ``config`` holds every size, so a checkpoint can rebuild the model."""

    def __init__(self, node_dim, edge_dim, spring_dim, global_dim, motion_dim, hidden=128, graph_layers=4,
                 frame_hidden=128, frame_layers=2, frame_out=64, hinge_embed=64, hinge_hidden=64, dropout=0.0,
                 moment_bound=MOMENT_BOUND, hinge_cell="gru", lstm_cell_init="zero", plastic_head="level",
                 gate_scale=GATE_SCALE, gate_offset=GATE_OFFSET, gate_fall=GATE_FALL, gate_gradient="full"):
        super().__init__()
        if hinge_cell not in HINGE_CELLS or lstm_cell_init not in LSTM_CELL_INITS:
            raise ValueError(f"hinge_cell must be one of {HINGE_CELLS} and lstm_cell_init one of {LSTM_CELL_INITS}")
        if plastic_head not in PLASTIC_HEADS:
            raise ValueError(f"plastic_head must be one of {PLASTIC_HEADS}")
        if gate_gradient not in GATE_GRADIENTS:
            raise ValueError(f"gate_gradient must be one of {GATE_GRADIENTS}")
        self.config = dict(node_dim=node_dim, edge_dim=edge_dim, spring_dim=spring_dim, global_dim=global_dim,
                           motion_dim=motion_dim, hidden=hidden, graph_layers=graph_layers, frame_hidden=frame_hidden,
                           frame_layers=frame_layers, frame_out=frame_out, hinge_embed=hinge_embed,
                           hinge_hidden=hinge_hidden, dropout=dropout, moment_bound=moment_bound,
                           hinge_cell=hinge_cell, lstm_cell_init=lstm_cell_init, plastic_head=plastic_head,
                           gate_scale=gate_scale, gate_offset=gate_offset, gate_fall=gate_fall,
                           gate_gradient=gate_gradient)
        self.hinge_cell = hinge_cell
        self.plastic_head = plastic_head
        self.gate_scale, self.gate_offset, self.gate_fall = float(gate_scale), float(gate_offset), float(gate_fall)
        self.gate_gradient = gate_gradient
        self.moment_bound = float(moment_bound)
        self.encoder = GraphEncoder(node_dim, edge_dim, hidden, graph_layers)
        self.context = _mlp([2 * hidden + global_dim + 2, hidden, hidden], final_activation=True)
        self.frame = nn.LSTM(motion_dim + hidden, frame_hidden, num_layers=frame_layers, batch_first=True,
                             dropout=dropout if frame_layers > 1 else 0.0)
        self.frame_start = nn.Linear(hidden, 2 * frame_layers * frame_hidden)
        self.frame_out = _mlp([frame_hidden, frame_out], final_activation=True)
        self.floor_head = _mlp([frame_out + hidden, hidden, 2])
        self.spring_embed = _mlp([spring_dim + 2 * hidden, hidden, hinge_embed], final_activation=True)
        cell = nn.GRU if hinge_cell == "gru" else nn.LSTM
        self.hinge = cell(frame_out + hinge_embed, hinge_hidden, batch_first=True)
        self.hinge_start = nn.Linear(hinge_embed, hinge_hidden)
        self.hinge_cell_start = (nn.Linear(hinge_embed, hinge_hidden)
                                 if hinge_cell == "lstm" and lstm_cell_init == "learned" else None)
        self.head = _mlp([hinge_hidden + hinge_embed, hinge_hidden, 2])

    @torch.no_grad()
    def initialize(self, seed):
        """Re-initialises every top-level module from derived_seed(seed, its name), on the CPU default generator only
        (inside fork_rng, so the caller's CPU state is restored and no CUDA generator is touched): the modules a GRU
        model and an LSTM model share start identical. Call it before moving the model to a device."""
        for name, module in self.named_children():
            with torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(derived_seed(seed, name))
                for part in module.modules():
                    if hasattr(part, "reset_parameters"):
                        part.reset_parameters()
        return self

    def frame_state(self, sample):
        """(node states, frame state per clock step (rows, frame_out)) of one sample."""
        node = self.encoder(sample["node_x"], sample["edge_attr"], sample["edge_index"])
        pooled = torch.cat([node.mean(dim=0), node.max(dim=0).values, sample["global_x"], sample["intensity"]], dim=-1)
        context = self.context(pooled)
        motion = sample["ground_motion"]
        layers, size = self.frame.num_layers, self.frame.hidden_size
        start = torch.tanh(self.frame_start(context)).view(2, layers, 1, size)
        sequence = torch.cat([motion, context.expand(motion.shape[0], -1)], dim=-1).unsqueeze(0)
        state, _ = self.frame(sequence, (start[0].contiguous(), start[1].contiguous()))
        return node, self.frame_out(state.squeeze(0))

    def floors(self, sample, node, frame):
        """Floor displacement over floor elevation in percent, (rows, floors, 2), measured from clock row 0."""
        floor = node[sample["floor_node"]]
        rows, count = frame.shape[0], floor.shape[0]
        out = self.floor_head(torch.cat([frame.unsqueeze(1).expand(rows, count, -1),
                                         floor.unsqueeze(0).expand(rows, count, -1)], dim=-1))
        return out - out[:1]

    def springs(self, sample, node, frame, index=None):
        """(moment ratio, plastic rotation), each (rows, n), for the springs ``index`` (all of them when None)."""
        if index is None:
            index = torch.arange(sample["spring_x"].shape[0], device=frame.device)
        embed = self.spring_embed(torch.cat([sample["spring_x"][index], node[sample["spring_joint"][index]],
                                             node[sample["spring_far"][index]]], dim=-1))
        rows, count = frame.shape[0], embed.shape[0]
        static = embed.unsqueeze(1).expand(count, rows, -1)
        start = torch.tanh(self.hinge_start(embed)).unsqueeze(0).contiguous()
        if self.hinge_cell == "lstm":
            cell = (self.hinge_cell_start(embed).unsqueeze(0).contiguous() if self.hinge_cell_start is not None
                    else torch.zeros_like(start))
            start = (start, cell)
        state, _ = self.hinge(torch.cat([frame.unsqueeze(0).expand(count, rows, -1), static], dim=-1), start)
        out = self.head(torch.cat([state, static], dim=-1))
        bound = self.moment_bound
        gravity = (sample["spring_gravity_ratio"][index] / bound).clamp(-0.999, 0.999)
        if self.plastic_head == "gated":
            ratio = bound * torch.tanh(torch.atanh(gravity).unsqueeze(1) + (out[..., 0] - out[:, :1, 0]))
            plastic = gated_plastic(ratio, out[..., 1], self.gate_scale, self.gate_offset, self.gate_fall,
                                    self.gate_gradient)
            return ratio.transpose(0, 1), plastic.transpose(0, 1)
        out = out - out[:, :1]
        ratio = bound * torch.tanh(torch.atanh(gravity).unsqueeze(1) + out[..., 0])
        return ratio.transpose(0, 1), out[..., 1].transpose(0, 1)

    def forward(self, sample, index=None):
        node, frame = self.frame_state(sample)
        ratio, plastic = self.springs(sample, node, frame, index)
        return {"moment_ratio": ratio, "plastic": plastic, "floor_drift": self.floors(sample, node, frame)}

    @torch.no_grad()
    def predict(self, sample, chunk=512):
        """All springs of one sample, computed ``chunk`` springs at a time."""
        node, frame = self.frame_state(sample)
        parts = [self.springs(sample, node, frame, torch.arange(start, min(start + chunk, sample["spring_x"].shape[0]),
                                                                device=frame.device))
                 for start in range(0, sample["spring_x"].shape[0], chunk)]
        return {"moment_ratio": torch.cat([p[0] for p in parts], dim=1), "plastic": torch.cat([p[1] for p in parts], dim=1),
                "floor_drift": self.floors(sample, node, frame)}
