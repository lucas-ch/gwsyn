from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from lightning.pytorch.callbacks import Callback

from shimmer import GWLosses2Domains, LatentsDomainGroupT, LatentsDomainGroupsT, LossOutput, ModelModeT, RawDomainGroupsT, SelectionBase

"""
Generalization of MyAttentionGWLosses to a 2-level tree that can be configured
dynamically (instead of having attr/color/color2 hard-coded).

Tree structure:

    root_domain  (e.g. "v_latents")
        │  encode -> g
        │
        ├── decode(g) -> x_root
        │       │
        │       ├── encode(x_root)["attr"]  -> g_attr      (level 1, leaf -> g_attr
        │       │                                           is included in z)
        │       │
        │       └── encode(x_root)["color"] -> g_color     (level 1, leaf -> g_color
        │                                                   is included in z)
        │
        └── for some level-1 domains (e.g. "attr"):
                decode(g_attr) -> x_attr
                    └── encode(x_attr)["color"] -> g_color2  (level 2, leaf)

Each leaf (whether level 1 or 2) gets a unique score name
("attr", "color", "color2", ...) and is weighted by the attention module,
then summed to form z.
"""

class FixAttentionLR(Callback):
    """
    Après chaque step, écrase le lr du groupe 'attention' pour qu'il
    reste fixe, peu importe ce que fait OneCycleLR sur les autres groupes.
    """
    def __init__(self, attention_lr: float, attention_group_idx: int = 1):
        super().__init__()
        self.attention_lr = attention_lr
        self.attention_group_idx = attention_group_idx

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        optimizer = trainer.optimizers[0]
        optimizer.param_groups[self.attention_group_idx]["lr"] = self.attention_lr


class SimpleWeightSelection(SelectionBase):
    def __init__(
        self,
        domain_names=("attr", "color"),
        grad_multiplier=10000.0,
        init_weights: dict[str, float] | None = None,  # ex: {"attr": 2.0, "color": 0.5, "v_latents": 1.0}
    ):
        super().__init__()
        self.domain_names = list(domain_names)
        
        if init_weights is not None:
            # Initialisation personnalisée par domaine
            proportions = torch.tensor(
                [init_weights.get(name, 0.0) for name in self.domain_names],
                dtype=torch.float32
            )
            init_tensor = torch.log(proportions)
        else:
            # Comportement par défaut : tous à 0 → softmax uniforme
            init_tensor = torch.zeros(len(self.domain_names))
        
        self.raw_weights = nn.Parameter(init_tensor)
        self.raw_weights.register_hook(lambda grad: grad * grad_multiplier)

    def forward(
        self, domains: LatentsDomainGroupT, encodings_pre_fusion: LatentsDomainGroupT
    ) -> dict[str, torch.Tensor]:
        batch_size = next(iter(domains.values())).size(0)
        device = next(iter(domains.values())).device
        weights = torch.softmax(self.raw_weights, dim=0)
        selection = {}
        for i, name in enumerate(self.domain_names):
            selection[name] = weights[i].expand(batch_size).to(device)
        return selection

@dataclass
class Level2Spec:
    from_domain: str
    target_domain: str
    score_name: Optional[str] = None

    def get_score_name(self) -> str:
        return self.score_name or f"{self.target_domain}2"

@dataclass
class AttentionTreeConfig:
    root_input_domain: str = "v_latents"

    level0_domains: List[str] = field(default_factory=list)
    level1_domains: List[str] = field(default_factory=list)
    level2_domains: List[Level2Spec] = field(default_factory=list)

    def all_score_names(self) -> List[str]:
        names = list(self.level0_domains)
        names += list(self.level1_domains)
        names += [spec.get_score_name() for spec in self.level2_domains]
        return names

def compute_leaves(
    gw_mod, domain_latents: "LatentsDomainGroupsT", key: frozenset, cfg: AttentionTreeConfig
) -> Dict[str, torch.Tensor]:
    """Calcule g pour chaque feuille de l'arbre (niveau 0 + niveau 1 + niveau 2).

    Chaque état du GW est tanh(encode(x)) (fusion_activation_fn), comme dans shimmer
    (encode_and_fuse avec un seul domaine) : c'est la distribution sur laquelle les
    décodeurs ont été entraînés. gw_mod.encode seul renvoie la représentation pré-fusion.

    Utilisée à l'entraînement (MyAttentionGWLosses) et à l'évaluation (utils_notebook)."""
    act = gw_mod.fusion_activation_fn

    def states(latents):
        return {d: act(z) for d, z in gw_mod.encode(latents).items()}

    input_states = states(domain_latents[key])
    x = gw_mod.decode(input_states[cfg.root_input_domain])
    x_states = states(x)

    leaves: Dict[str, torch.Tensor] = {}

    for dom in cfg.level0_domains:
        leaves[dom] = input_states[dom]

    for dom in cfg.level1_domains:
        leaves[dom] = x_states[dom]

    for spec in cfg.level2_domains:
        x_target = gw_mod.decode(x_states[spec.from_domain])
        leaves[spec.get_score_name()] = states(x_target)[spec.target_domain]

    return leaves


class MyAttentionGWLosses(GWLosses2Domains):
    def __init__(
        self,
        gw_mod,
        selection_mod,
        domain_mods,
        loss_coefs,
        contrastive_fn,
        tree_config: Optional[AttentionTreeConfig] = None,
        init_weights=None
    ):
        super().__init__(gw_mod, selection_mod, domain_mods, loss_coefs, contrastive_fn)

        self.tree_config = tree_config or AttentionTreeConfig()
        
        score_names = self.tree_config.all_score_names()

        self.attention = SimpleWeightSelection(
            domain_names=tuple(score_names),
            init_weights=init_weights)

    def _compute_leaves(
        self, domain_latents: "LatentsDomainGroupsT", key: frozenset
    ) -> Dict[str, torch.Tensor]:
        return compute_leaves(self.gw_mod, domain_latents, key, self.tree_config)

    def step(
        self,
        raw_data: "RawDomainGroupsT",
        domain_latents: "LatentsDomainGroupsT",
        mode: "ModelModeT",
    ) -> "LossOutput":
        key = next(k for k in domain_latents.keys() if len(k) > 1)
        cats = torch.argmax(raw_data[key]["attr"][0], dim=1)
        target = cats.long()

        leaves = self._compute_leaves(domain_latents, key)

        if len(leaves) == 0:
            return LossOutput(0)
        
        scores = self.attention(leaves, leaves)
        z = sum(scores[name].unsqueeze(-1) * leaves[name] for name in leaves)

        pred = self.gw_mod.decode(z)["action"]
        custom_loss = F.cross_entropy(pred, target, reduction="mean")

        return LossOutput(
            custom_loss,
            {
                "cross_entropy": custom_loss.detach(),
                **{f"weight_{name}": scores[name].mean() for name in leaves},
            },
        )