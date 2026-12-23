"""A static graph encoder, a frame LSTM and a recurrent sequence per hinge.

Layout (decision record of 2026-11-12):

  1. graph encoder   the design's graph (grid nodes, floor nodes, members in both directions) is encoded once per
                     sample by message passing; nothing in it depends on time;
  2. frame LSTM      the only part that sees the ground motion: both components on the 0.02 s clock, with a context
                     vector of the building (pooled node states, building-level inputs, peak ground accelerations)
                     given at every step. An auxiliary head reads the floor displacements from its state;
  3. hinge cell      by default one cell with the same weights for every spring, driven by the frame state and by the
                     spring's own static embedding (its inputs and the states of its joint and of the node at the far
                     end of its member), which also sets its initial state. No predicted value is fed back in. The cell
                     is a GRU (hinge_cell "gru", the baseline) or a unidirectional LSTM ("lstm", 2026-11-16): same
                     input, hidden width and head; its hidden state starts from the same learned initializer and its
                     cell state from zero (lstm_cell_init "zero") or from its own learned initializer ("learned").

Optional ablations: role_split gives beams and columns their own GRUs and heads. With film the embedding modulates
the dynamic inputs and recurrent outputs instead of being repeated in the recurrent input. With story_context the
predicted motion across each story accompanies the frame signal. All three leave the target definitions unchanged.

Outputs per spring and clock step, both measured from the gravity state (clock row 0):

  moment ratio      m_t = B tanh(atanh(m_gravity / B) + z_t - z_0)     bounded by B, equal to the gravity ratio at row 0
  plastic rotation  p_t = q_t - q_0                                    zero at row 0

so the gravity state is reproduced by construction and the moment ratio cannot leave (-B, B). B is a little above the
capping ratio of the installed springs. Springs can be given in any subset and any order. No spring depends on
another spring's prediction.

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
STORY_DIM = 32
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


class _FiLMGenerator(nn.Linear):
    """Start at the identity both on construction and on the study trainer's seeded reset."""

    def reset_parameters(self):
        nn.init.zeros_(self.weight)
        nn.init.zeros_(self.bias)

    def modulate(self, x, embed):
        # One pair of vectors per hinge, broadcast across the entire clock.
        gamma, beta = self(embed).unsqueeze(1).chunk(2, dim=-1)
        return torch.addcmul(beta, x, 1 + gamma)


def story_drift(floor_drift):
    """Convert [T,F,2] floor displacement / elevation (%) to interstory drift (%).

    For equal story heights h, u_i / h = i f_i / 100. The ground is fixed and the
    two floors bounding a story both contribute, including any missing values.
    """
    step = torch.arange(1, floor_drift.shape[1] + 1, device=floor_drift.device, dtype=floor_drift.dtype).view(1, -1, 1)
    displacement = floor_drift * step
    below = torch.cat([torch.zeros_like(displacement[:, :1]), displacement[:, :-1]], dim=1)
    return displacement - below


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
                 gate_scale=GATE_SCALE, gate_offset=GATE_OFFSET, gate_fall=GATE_FALL, gate_gradient="full",
                 role_split=False, film=False, story_context=False):
        super().__init__()
        if hinge_cell not in HINGE_CELLS or lstm_cell_init not in LSTM_CELL_INITS:
            raise ValueError(f"hinge_cell must be one of {HINGE_CELLS} and lstm_cell_init one of {LSTM_CELL_INITS}")
        if plastic_head not in PLASTIC_HEADS:
            raise ValueError(f"plastic_head must be one of {PLASTIC_HEADS}")
        if gate_gradient not in GATE_GRADIENTS:
            raise ValueError(f"gate_gradient must be one of {GATE_GRADIENTS}")
        if role_split and hinge_cell != "gru":
            raise ValueError("role_split requires hinge_cell='gru'")
        self.config = dict(node_dim=node_dim, edge_dim=edge_dim, spring_dim=spring_dim, global_dim=global_dim,
                           motion_dim=motion_dim, hidden=hidden, graph_layers=graph_layers, frame_hidden=frame_hidden,
                           frame_layers=frame_layers, frame_out=frame_out, hinge_embed=hinge_embed,
                           hinge_hidden=hinge_hidden, dropout=dropout, moment_bound=moment_bound,
                           hinge_cell=hinge_cell, lstm_cell_init=lstm_cell_init, plastic_head=plastic_head,
                           gate_scale=gate_scale, gate_offset=gate_offset, gate_fall=gate_fall,
                           gate_gradient=gate_gradient, role_split=role_split, film=film, story_context=story_context)
        self.role_split, self.film, self.story_context = role_split, film, story_context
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
        dynamic_dim = frame_out
        if story_context:
            self.story_proj = nn.Linear(4, STORY_DIM)
            dynamic_dim += STORY_DIM
        if film:
            self.film_in = _FiLMGenerator(hinge_embed, 2 * dynamic_dim)
            self.film_out = _FiLMGenerator(hinge_embed, 2 * hinge_hidden)
        input_dim = dynamic_dim if film else dynamic_dim + hinge_embed
        if role_split:
            self.beam_gru = nn.GRU(input_dim, hinge_hidden, batch_first=True)
            self.col_gru = nn.GRU(input_dim, hinge_hidden, batch_first=True)
        else:
            cell = nn.GRU if hinge_cell == "gru" else nn.LSTM
            self.hinge = cell(input_dim, hinge_hidden, batch_first=True)
        self.hinge_start = nn.Linear(hinge_embed, hinge_hidden)
        self.hinge_cell_start = (nn.Linear(hinge_embed, hinge_hidden)
                                 if hinge_cell == "lstm" and lstm_cell_init == "learned" else None)
        head_dims = [hinge_hidden + hinge_embed, hinge_hidden, 2]
        if role_split:
            self.beam_head = _mlp(head_dims)
            self.col_head = _mlp(head_dims)
        else:
            self.head = _mlp(head_dims)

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

    def story_features(self, floor_drift):
        """[F,T,32] from the model's predicted X/Y interstory drift and change over the last clock step."""
        drift = story_drift(floor_drift).transpose(0, 1)
        change = torch.diff(drift, dim=1, prepend=drift[:, :1])
        return nn.functional.silu(self.story_proj(torch.cat([drift, change], dim=-1)))

    def _branch(self, recurrent, head, embed, frame, story, story_index):
        """Run one fused sequence batch for the selected springs of a role."""
        dynamic = frame.expand(embed.shape[0], -1, -1)
        if self.story_context:
            dynamic = torch.cat([dynamic, story.index_select(0, story_index)], dim=-1)
        static = embed.unsqueeze(1).expand(-1, frame.shape[0], -1)
        x = self.film_in.modulate(dynamic, embed) if self.film else torch.cat([dynamic, static], dim=-1)
        start = torch.tanh(self.hinge_start(embed)).unsqueeze(0).contiguous()
        if self.hinge_cell == "lstm":
            cell = (self.hinge_cell_start(embed).unsqueeze(0).contiguous() if self.hinge_cell_start is not None
                    else torch.zeros_like(start))
            start = (start, cell)
        state, _ = recurrent(x, start)
        if self.film:
            state = self.film_out.modulate(state, embed)
        return head(torch.cat([state, static], dim=-1))

    def spring_outputs(self, sample, node, frame, index=None, story=None):
        """[K,T,2] in requested order, with channels M/My and theta_p/0.01. Accept cached story features."""
        if index is None:
            index = slice(None)
        embed = self.spring_embed(torch.cat([sample["spring_x"][index], node[sample["spring_joint"][index]],
                                             node[sample["spring_far"][index]]], dim=-1))
        if embed.shape[0] == 0:
            return embed.new_empty((0, frame.shape[0], 2))
        story_index = None
        if self.story_context:
            if story is None:
                story = self.story_features(self.floors(sample, node, frame))
            story_index = sample["spring_story"][index]
        if self.role_split:
            # Raw classes 0/1 are frame/gravity beams, 2/3 are frame/gravity columns.
            # Scatter to positions within the selection so even repeated spring IDs are independent.
            column = sample["spring_class"][index] >= 2
            out = embed.new_empty((embed.shape[0], frame.shape[0], 2))
            for mask, gru, head in ((~column, self.beam_gru, self.beam_head), (column, self.col_gru, self.col_head)):
                positions = mask.nonzero(as_tuple=True)[0]
                if positions.numel():
                    levels = story_index[positions] if self.story_context else None
                    values = self._branch(gru, head, embed[positions], frame, story, levels)
                    out.index_copy_(0, positions, values)
        else:
            out = self._branch(self.hinge, self.head, embed, frame, story, story_index)

        # Decode after reassembly so the gravity anchor always belongs to the requested hinge.
        bound = self.moment_bound
        gravity = (sample["spring_gravity_ratio"][index] / bound).clamp(-0.999, 0.999)
        ratio = bound * torch.tanh(torch.atanh(gravity).unsqueeze(1) + (out[..., 0] - out[:, :1, 0]))
        if self.plastic_head == "gated":
            plastic = gated_plastic(ratio, out[..., 1], self.gate_scale, self.gate_offset, self.gate_fall,
                                    self.gate_gradient)
        else:
            plastic = out[..., 1] - out[:, :1, 1]
        return torch.stack([ratio, plastic], dim=-1)

    def springs(self, sample, node, frame, index=None, story=None):
        """Existing trainer interface, one [T,K] tensor per target."""
        return self.spring_outputs(sample, node, frame, index, story).transpose(0, 1).unbind(-1)

    def _frame_features(self, sample):
        """Compute the shared histories once per record, including for chunked inference."""
        node, frame = self.frame_state(sample)
        floor = self.floors(sample, node, frame)
        return node, frame, floor, self.story_features(floor) if self.story_context else None

    def forward(self, sample, index=None):
        node, frame, floor, story = self._frame_features(sample)
        ratio, plastic = self.springs(sample, node, frame, index, story)
        return {"moment_ratio": ratio, "plastic": plastic, "floor_drift": floor}

    @torch.no_grad()
    def predict(self, sample, chunk=512):
        """All springs of one sample, computed ``chunk`` springs at a time."""
        node, frame, floor, story = self._frame_features(sample)
        count = sample["spring_x"].shape[0]
        parts = [self.spring_outputs(sample, node, frame, slice(start, start + chunk), story)
                 for start in range(0, max(count, 1), chunk)]
        ratio, plastic = torch.cat(parts, dim=0).transpose(0, 1).unbind(-1)
        return {"moment_ratio": ratio, "plastic": plastic, "floor_drift": floor}
