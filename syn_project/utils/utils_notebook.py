import os
import sys
import warnings
from contextlib import redirect_stdout, redirect_stderr, contextmanager
from typing import Dict, List, NamedTuple, Optional, Sequence, cast

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from simple_shapes_dataset import SimpleShapesDataModule, get_default_domains
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import StandardScaler
from skimage.metrics import structural_similarity as ssim

import torch

from shimmer_ssd.modules.domains.visual import VisualLatentDomainModule
from shimmer_ssd.logging import batch_to_device

root_path = os.path.abspath(os.path.join('..'))
if root_path not in sys.path:
    sys.path.append(root_path)
 
from syn_project.utils.utils_train import *
from syn_project.utils.utils_color_analysis import *


def get_setup_modules(project_name, experiment_name):
    training_params = get_training_params(project_name, experiment_name)
    modules = ['attr', 'v_latents']
    if 'good' in experiment_name:
        modules = ['attr', 'v_latents', 'color']
    if 'modules' in training_params.keys():
        modules = training_params['modules']
    return modules


def get_data_module(project_name,  experiment_name, modules=['attr', 'v_latents']):
    training_params = load_training_params_pickle(project_name,  experiment_name)
    config = training_params["config"]
    exclude_colors = training_params["exclude_colors"]

    domain_classes = get_default_domains(modules)

    root_path = get_project_root()

    if str(root_path) in config.dataset.path:
        data_path = f"{config.dataset.path}"
    else:
        data_path = f"{root_path}/{config.dataset.path}"
       
    data_module = SimpleShapesDataModule(
        data_path,
        domain_classes,
        config.domain_proportions,
        config.training.batch_size,
        seed=config.seed,
        domain_args=config.domain_data_args,
        collate_fn=custom_collate_factory(exclude_colors=exclude_colors),
    )

    return data_module

def get_data_samples(data_module:SimpleShapesDataModule, n_samples:int, split="train", noise = 0.0):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_samples = data_module.get_samples(split, n_samples)
    train_samples = batch_to_device(train_samples, device)

    if noise > 0:
        category = train_samples[frozenset({'attr'})]["attr"][0]
        category = category.float()
        mean = 0.0      # Moyenne du bruit
        std = noise     # Écart-type (plus c'est haut, plus le bruit est fort)

        noise = torch.randn_like(category) * std + mean
        category_noisy =  torch.clamp(category + noise, min=1e-8)

        category_noisy_normalized = category_noisy / (category_noisy.sum(dim=-1, keepdim=True))

        train_samples[frozenset({'attr'})]["attr"][0] = category_noisy_normalized
        train_samples[frozenset({'attr', 'v_latents'})]["attr"][0] = category_noisy_normalized


    return train_samples


@contextmanager
def total_silence():
    # 1. On bloque les Warnings Python
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        
        # 2. On bloque les sorties console (Prints et Warnings système)
        with open(os.devnull, 'w') as fnull:
            with redirect_stdout(fnull), redirect_stderr(fnull):
                
                # 3. On bloque l'affichage Matplotlib
                plt.ioff()
                try:
                    yield
                finally:
                    plt.ion()


def get_indices_per_category(current_attr, n_per_cat=10, seed=None):
    """
    Retourne les indices de n éléments par catégorie définie dans current_attr.

    Args:
        current_attr: Le tenseur de catégories (one-hot, ex: [Batch, 3])
        n_per_cat: Nombre d'éléments à extraire par catégorie
        seed: Si None, on prend les n premiers éléments de chaque catégorie.
              Sinon, on tire n éléments au hasard (reproductible pour une même seed).
    """
    generator = None
    if seed is not None:
        generator = torch.Generator().manual_seed(seed)

    # 1. Convertir le one-hot en indices (0, 1, 2)
    labels = current_attr.argmax(dim=-1)

    # 2. Trouver les indices pour chaque classe
    indices_list = []
    num_classes = current_attr.shape[-1]

    for i in range(num_classes):
        # On récupère les indices où la classe est i
        indices = (labels == i).nonzero(as_tuple=True)[0]

        if len(indices) < n_per_cat:
            print(f"Warning: Seulement {len(indices)} éléments trouvés pour la classe {i}")
            indices_list.append(indices)
        elif generator is None:
            # On ne garde que les n premiers
            indices_list.append(indices[:n_per_cat])
        else:
            # Tirage aléatoire contrôlé par la seed
            perm = torch.randperm(len(indices), generator=generator)[:n_per_cat]
            indices_list.append(indices[perm.to(indices.device)])

    # 3. Concaténer tous les indices sélectionnés
    return torch.cat(indices_list)


def plot_samples_per_seed(
    original_v_latents,
    objects,
    visual_module,
    cat,
    seed=None,
    n_per_cat=5,
    steps=range(1, 5),
):
    """
    Affiche, pour chaque étape vision{i}, la comparaison original / traduit
    sur un sous-ensemble de n_per_cat images par catégorie tiré avec `seed`.
    Seules les images sélectionnées sont décodées, donc changer de seed est rapide.

    Args:
        original_v_latents: Latents visuels originaux (ex: original_data['v_latents'])
        objects: Sortie de get_objects_from_v_latents
        visual_module: Module visuel servant à décoder les latents
        cat: Tenseur de catégories one-hot
        seed: Seed du tirage (None = n premiers éléments de chaque catégorie)
        n_per_cat: Nombre d'images par catégorie
        steps: Étapes vision{i} à afficher
    """
    indices = get_indices_per_category(cat, n_per_cat, seed)
    with torch.no_grad():
        original_images = visual_module.decode_images(original_v_latents[indices])
        for i in steps:
            decoded_images = visual_module.decode_images(objects[f'vision{i}'][indices])
            fig = plot_original_translated_comparison(original_images, decoded_images, nrow=n_per_cat)
            fig.suptitle(f"vision{i} — seed {seed}")
            plt.show()


def gw_states(gw_mod, latents: dict) -> dict:
    """État du GW pour chaque domaine pris seul : tanh(encode(x)).

    C'est ce que shimmer décode à l'entraînement (encode_and_fuse avec un seul domaine, score de
    sélection 1). gw_mod.encode seul renvoie la représentation pré-fusion, hors de la distribution
    d'entrée des décodeurs."""
    return {d: gw_mod.fusion_activation_fn(z) for d, z in gw_mod.encode(latents).items()}


def gw_fuse(gw_mod, pre_fusion: list) -> torch.Tensor:
    """Fusion à poids égaux de représentations pré-fusion : tanh(moyenne), comme GWModule.fuse."""
    return gw_mod.fusion_activation_fn(sum(pre_fusion) / len(pre_fusion))


class ModuleDataOutputs(NamedTuple):
    global_workspace: torch.Tensor
    domain_mods: list
    gw_mod: torch.nn.Module
    visual_module: torch.nn.Module
    original_data: dict
    latent_domains: dict
    modules_name: list
    
def get_modules_data_from_exp(experiment_name, n_samples_test=100, split='test', checkpoint_epoch=0):

    modules = get_setup_modules('syn', experiment_name)
    global_workspace = get_global_workspace("syn", experiment_name, epoch=checkpoint_epoch, modules=modules)
    data_module = get_data_module("syn",  experiment_name, modules=modules)

    test_samples = get_data_samples(data_module, n_samples_test, split=split)
    original_data = test_samples[frozenset(modules)]

    domain_mods = global_workspace.domain_mods
    gw_mod = global_workspace.gw_mod
    latent_domains = global_workspace.encode_domains(test_samples)

    visual_module = cast(VisualLatentDomainModule, global_workspace.domain_mods["v_latents"])

    return ModuleDataOutputs(
        global_workspace=global_workspace,
        domain_mods=domain_mods,
        gw_mod=gw_mod,
        visual_module=visual_module,
        original_data =original_data,
        latent_domains=latent_domains,
        modules_name= modules
    )   


def get_objects_from_v_latents(
        latent_domains,
        gw_mod,
        global_workspace,
        modules_name,
        start_v=True,
        modality_from='attr',
        modality_through='color',
        modality_main=['attr'],
        modality_add='color'):

    latents_source_1 = []
    # g0 : projection de l'image dans le GW (calculée dans les deux cas, utilisée par evaluate_robust_transfer)
    latents_source_v_latents = latent_domains[frozenset({'v_latents'})]
    # États du GW = tanh(encode) (cf. gw_states) ; fusions = tanh(moyenne des pré-fusions) (cf. gw_fuse)
    g0 = gw_states(gw_mod, latents_source_v_latents)['v_latents']
    if start_v == True:
        x1 = gw_mod.decode(g0, domains=modules_name)
        latents_source_1 = x1
    else:
        latents_source_1 = latent_domains[frozenset(modules_name)]

    pre1 = gw_mod.encode(latents_source_1)
    g1 = {d: gw_mod.fusion_activation_fn(z) for d, z in pre1.items()}
    x2 = gw_mod.decode(g1[modality_from])
    pre2 = gw_mod.encode(x2)
    g2 = {d: gw_mod.fusion_activation_fn(z) for d, z in pre2.items()}

    # z_vision1 : fusion des g1[x] pour x dans modality_main
    z_vision1 = gw_fuse(gw_mod, [pre1[m] for m in modality_main])
    vision1 = gw_mod.decode(z_vision1, domains={'v_latents'})['v_latents']

    # z_vision2 : fusion des g1[x] pour x dans modality_main + modality_add
    z_vision2 = gw_fuse(gw_mod, [pre1[m] for m in modality_main] + [pre1[modality_add]])
    vision2 = gw_mod.decode(z_vision2, domains={'v_latents'})['v_latents']

    # vision3 : décodage depuis g2[modality_through]
    x3 = gw_mod.decode(g2[modality_through], domains={'v_latents'})
    vision3 = x3['v_latents']

    # Chemin symétrique : image => modality_through => modality_from => image
    x2_sym = gw_mod.decode(g1[modality_through])
    pre2_sym = gw_mod.encode(x2_sym)
    g2_sym = {d: gw_mod.fusion_activation_fn(z) for d, z in pre2_sym.items()}
    vision3_sym = gw_mod.decode(g2_sym[modality_from], domains={'v_latents'})['v_latents']

    # z_fusion : fusion de (g1[x] pour x dans modality_main) + g2[modality_add]
    z_fusion = gw_fuse(gw_mod, [pre1[m] for m in modality_main] + [pre2[modality_add]])
    vision4 = gw_mod.decode(z_fusion, domains={'v_latents'})['v_latents']

    return {
        'g0': g0,
        'g1': g1,
        'x2': x2,
        'g2': g2,
        'z_vision1': z_vision1,
        'z_vision2': z_vision2,
        'z_fusion': z_fusion,
        'vision1': vision1,
        'vision2': vision2,
        'vision3': vision3,
        'vision4': vision4,
        'x2_sym': x2_sym,
        'g2_sym': g2_sym,
        'vision3_sym': vision3_sym,
    }


def logistic_probe(X: np.ndarray, y: np.ndarray, test_size: float = 0.2, random_state: int = 42) -> dict:
    """
    Régression logistique pour prédire y à partir de X.

    Returns
    -------
    dict {'accuracy': float, 'report': str, 'model': LogisticRegression, 'scaler': StandardScaler}
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)  # transform uniquement, pas fit_transform

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)

    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "report": classification_report(y_test, y_pred),
        "model": model,
        "scaler": scaler,
    }

def compute_reconstruction_quality(original_rgb, decoded_rgb):
    """
    original_rgb, decoded_rgb : tensors ou numpy (N, H, W, 3) ou (N, 3, H, W), valeurs dans [0,1].
    Retourne dict avec mse, ssim_mean.
    """
    # → numpy (N, H, W, 3) dans [0,1]
    def to_nhwc(x):
        if isinstance(x, torch.Tensor):
            x = x.detach().cpu().numpy()
        if x.ndim == 4 and x.shape[1] == 3:   # (N,3,H,W)
            x = x.transpose(0, 2, 3, 1)
        return x.astype(np.float32)

    orig = to_nhwc(original_rgb)
    dec  = to_nhwc(decoded_rgb)

    mse  = float(np.mean((orig - dec) ** 2))
    ssim_scores = [
        ssim(orig[i], dec[i], channel_axis=-1, data_range=1.0)
        for i in range(len(orig))
    ]
    return {"mse": mse, "ssim": float(np.mean(ssim_scores))}


# --------------------------------------------------------------------------------------
# Mesures centrées sur l'objet (forme / couleur), interprétables séparément
# --------------------------------------------------------------------------------------

OBJECT_METRICS = {
    # nom: (libellé, plus haut = meilleur ?)
    "iou": ("IoU forme", True),
    "centroid_px": ("Décalage centre (px)", False),
    "area_ratio": ("Ratio d'aire", None),          # 1 = bonne taille ; ni plus haut ni plus bas
    "delta_e": ("ΔE00 couleur", False),
    "hue_err": ("Erreur teinte (°)", False),
    "dL": ("ΔL* (rec − orig)", None),              # < 0 : reconstruction plus sombre
    "mse_obj": ("MSE objet", False),
}


def _to_nhwc01(x):
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().numpy()
    if x.ndim == 4 and x.shape[1] == 3:
        x = x.transpose(0, 2, 3, 1)
    return np.clip(x.astype(np.float32), 0, 1)


def object_masks(images, rel_threshold=0.5, min_peak=0.05):
    """Masque objet par image : pixels dont le canal max dépasse rel_threshold × (pixel le plus lumineux).

    Seuil relatif (« mi-hauteur ») : une reconstruction plus sombre garde la même forme, sa luminosité
    est comptée dans l'erreur de couleur et non dans l'IoU. Image quasi noire (pic < min_peak) -> masque vide.
    """
    x = _to_nhwc01(images)
    mx = x.max(-1)                                   # (N, H, W)
    peak = mx.reshape(len(mx), -1).max(1)            # (N,)
    masks = mx > (rel_threshold * peak)[:, None, None]
    masks[peak < min_peak] = False
    return masks


def shape_color_metrics(original_rgb, decoded_rgb, rel_threshold=0.5):
    """Erreurs de reconstruction par image, séparées en forme et couleur.

    Images (N, H, W, 3) ou (N, 3, H, W) dans [0, 1], formes colorées sur fond noir.
    Chaque masque est calculé sur sa propre image (cf. object_masks) ; la couleur d'un objet est la
    moyenne RGB sur son propre masque.

    Retourne un dict de tableaux (N,) :
      iou          recouvrement des masques (1 = forme, taille et position parfaites)
      centroid_px  distance entre les centres de gravité des masques, en pixels
      area_ratio   aire reconstruite / aire originale (1 = bonne taille)
      delta_e      CIEDE2000 entre couleurs moyennes (≈1 : à peine perceptible, >10 : autre couleur)
      hue_err      erreur de teinte HSV absolue, en degrés (0-180)
      dL           L*(reconstruction) − L*(original) ; < 0 = plus sombre
      mse_obj      MSE sur l'union des deux masques (le fond hors objets est ignoré)
    Valeurs NaN quand le masque reconstruit est vide (sauf iou = 0, area_ratio = 0).
    """
    from skimage.color import rgb2lab, deltaE_ciede2000

    o, d = _to_nhwc01(original_rgb), _to_nhwc01(decoded_rgb)
    mo, md = object_masks(o, rel_threshold), object_masks(d, rel_threshold)
    n, h, w, _ = o.shape
    yy, xx = np.mgrid[0:h, 0:w]

    out = {k: np.full(n, np.nan) for k in OBJECT_METRICS}
    col_o, col_d = np.full((n, 3), np.nan), np.full((n, 3), np.nan)
    for i in range(n):
        a, b = mo[i], md[i]
        union = a | b
        out["iou"][i] = (a & b).sum() / union.sum() if union.any() else np.nan
        out["area_ratio"][i] = b.sum() / a.sum() if a.any() else np.nan
        if union.any():
            out["mse_obj"][i] = ((o[i][union] - d[i][union]) ** 2).mean()
        if a.any() and b.any():
            ca = np.array([yy[a].mean(), xx[a].mean()])
            cb = np.array([yy[b].mean(), xx[b].mean()])
            out["centroid_px"][i] = np.linalg.norm(ca - cb)
            col_o[i], col_d[i] = o[i][a].mean(0), d[i][b].mean(0)

    ok = ~np.isnan(col_d).any(1) & ~np.isnan(col_o).any(1)
    if ok.any():
        lab_o, lab_d = rgb2lab(col_o[ok][None])[0], rgb2lab(col_d[ok][None])[0]
        out["delta_e"][ok] = deltaE_ciede2000(lab_o, lab_d)
        out["dL"][ok] = lab_d[:, 0] - lab_o[:, 0]
        dh = np.abs(rgb_to_hue(col_o[ok]) - rgb_to_hue(col_d[ok])) % 360
        out["hue_err"][ok] = np.minimum(dh, 360 - dh)
    out["col_orig"], out["col_rec"] = col_o, col_d
    return out


def evaluate_robust_transfer(objects, category, n_per_cat=3, n_iterations=50):
    """
    Exécute l'évaluation n_iterations fois pour obtenir des stats robustes.
    """
    representations = [("z_image", objects["g0"]), ("z_spatial", objects["g1"]['attr']), ("z_couleur", objects["g1"]['color']), ("z_vision_2", objects["z_vision2"]), ("z_syn", objects["g2"]['color']), ("z_syn_fusion", objects["z_fusion"])]
    # Chemin symétrique image => color => attr (si calculé par get_objects_from_v_latents)
    if "g2_sym" in objects:
        representations.append(("z_syn_sym", objects["g2_sym"]['attr']))
    all_results = {name: [] for name, _ in representations}
    y = torch.argmax(category, dim=1).cpu().numpy() if category.dim() > 1 else category.cpu().numpy()

    for i in range(n_iterations):
        for name, data in representations:
            X = data.detach().cpu().numpy()

            train_size = n_per_cat*3/1000
            
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, train_size=train_size, stratify=y
            )

            scaler = StandardScaler()
            X_train = scaler.fit_transform(X_train)   # fit sur train seulement
            X_test  = scaler.transform(X_test)        # transform sur test
            
            clf = LogisticRegression(max_iter=1000, solver='lbfgs')
            clf.fit(X_train, y_train)
            
            all_results[name].append(clf.score(X_test, y_test))

    stats = {}
    for name in all_results:
        scores = np.array(all_results[name])
        stats[name] = {
            "mean": np.mean(scores),
            "std": np.std(scores),
            "ci_95": 1.96 * np.std(scores) / np.sqrt(n_iterations)
        }
        
    return stats


@torch.no_grad()
def compute_classifier_accuracy(
    gw_mod,
    latent_domains: dict,
    key: frozenset,
    tree_config,
    fixed_weights: Dict[str, float],
    target: torch.Tensor,
) -> float:
    """
    Calcule l'accuracy du classifieur d'attention (poids fixes appris) sur un split donné.
    Reproduit step() de MyAttentionGWLosses en remplaçant self.attention par les poids fixes.
    """
    leaves = compute_leaves(gw_mod, latent_domains, key, tree_config)
    if not leaves:
        return float("nan")

    z = sum(fixed_weights[name] * leaves[name] for name in leaves)
    pred_logits = gw_mod.decode(z)["action"]
    pred = torch.argmax(pred_logits, dim=1)

    return (pred == target).float().mean().item()


def _get_category_labels(original_data: dict, modules_name: Sequence[str]) -> torch.Tensor:
    """Récupère les labels de catégorie via 'attr'."""
    if "attr" in modules_name:
        return original_data["attr"][0]
    raise KeyError(f"'attr' absent de modules_name={modules_name}")

def get_checkpoint_path(condition: str, checkpoint_epoch: int = 0) -> str:
    """Chemin du checkpoint d'une condition (last.ckpt si checkpoint_epoch == 0)."""
    ckpt_dir = f"{root_path}/checkpoints/syn/{condition}/checkpoints"
    if checkpoint_epoch > 0:
        return f"{ckpt_dir}/save-epoch={checkpoint_epoch}.ckpt"
    return f"{ckpt_dir}/last.ckpt"


def checkpoint_available(condition: str, checkpoint_epoch: int = 0) -> bool:
    """True si la config d'entraînement (pickle) et le checkpoint existent."""
    exp_dir = f"{root_path}/checkpoints/syn/{condition}"
    has_config = os.path.isdir(exp_dir) and any(
        f.startswith("config_") and f.endswith(".pkl") for f in os.listdir(exp_dir)
    )
    return has_config and os.path.isfile(get_checkpoint_path(condition, checkpoint_epoch))


def load_fixed_weights_from_checkpoint(condition: str, checkpoint_epoch: int, score_names: List[str]) -> Dict[str, float]:
    """Charge les raw_weights depuis le checkpoint et renvoie les poids softmax fixes."""

    checkpoint_path = get_checkpoint_path(condition, checkpoint_epoch)
    if not os.path.isfile(checkpoint_path):
        print(f"[SKIP] {condition} : checkpoint introuvable ({checkpoint_path})")
        return {}

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state_dict = checkpoint["state_dict"]

    raw_weights_key = next((k for k in state_dict if "raw_weights" in k), None)
    if raw_weights_key is None:
        print(f"[SKIP] {condition} : pas de raw_weights")
        return {}

    raw_weights = state_dict[raw_weights_key]

    softmax_weights = torch.softmax(raw_weights, dim=0)
    return {name: softmax_weights[i].item() for i, name in enumerate(score_names)}

def evaluate_condition(
    condition: str,
    start_vision: Sequence[bool],
    n_samples_test: int,
    split: str,
    checkpoint_epoch: int,
    modality_kwargs: dict,
    compute_accuracy: bool = True,
) -> List[dict]:
    """Calcule les métriques (ssim, lda_score, accuracy) pour une condition, pour chaque valeur de start_v."""
    rows: List[dict] = []

    with total_silence():
        (global_workspace, domain_mods, gw_mod,
         visual_module, original_data,
         latent_domains, modules_name) = get_modules_data_from_exp(
            experiment_name=condition,
            n_samples_test=n_samples_test,
            split=split,
            checkpoint_epoch=checkpoint_epoch,
        )

    original_images_rgb = visual_module.decode_images(original_data["v_latents"])
    cat = _get_category_labels(original_data, modules_name)
    cats_np = cat.argmax(dim=1).detach().cpu().numpy()
    target = cat.argmax(dim=1).long()

    # --- accuracy du classifieur d'attention (poids fixes appris), une seule fois par condition ---
    accuracy = float("nan")
    fixed_weights: Dict[str, float] = {}
    if compute_accuracy:
        training_params = get_training_params("syn", condition)
        tree_config = training_params["attention_tree_config"]
        score_names = tree_config.all_score_names()
        fixed_weights = load_fixed_weights_from_checkpoint(condition, checkpoint_epoch, score_names)
        if fixed_weights:
            key = frozenset(modules_name)
            accuracy = compute_classifier_accuracy(
                gw_mod, latent_domains, key, tree_config, fixed_weights, target,
            )

    for start_v in start_vision:
        objects = get_objects_from_v_latents(
            latent_domains, gw_mod, global_workspace, modules_name,
            start_v=start_v, **modality_kwargs,
        )

        decoded_images = visual_module.decode_images(objects["vision2"])
        recon = compute_reconstruction_quality(original_images_rgb, decoded_images)

        colors_np = np.clip(
            (objects["x2"]["color"].detach().cpu().numpy() + 1) / 2, 0, 1
        )
        metrics, _ = hue_analysis(colors_np, cats_np)
        logistic_probe(colors_np, cats_np)  # calculé pour effet de bord / cohérence, non stocké ici

        row = {
            "condition": condition,
            "start_v": start_v,
            "ssim": recon["ssim"],
            "lda_score": metrics["lda_score"],
            "accuracy": accuracy,
        }

        row.update({f"weight_{name}": w for name, w in fixed_weights.items()})
        rows.append(row)

        del decoded_images, objects
        torch.cuda.empty_cache()

    return rows

def compute_metrics_table(
    conditions: Sequence[str],
    start_vision: Sequence[bool],
    n_samples_test: int = 1000,
    split: str = "test",
    checkpoint_epoch: int = 0,
    modality_kwargs: dict | None = None,
    compute_accuracy: bool = True,
) -> pd.DataFrame:
    if modality_kwargs is None:
        modality_kwargs = dict(
            modality_from="attr",
            modality_through="color",
            modality_main=["attr"],
            modality_add="color",
        )

    rows: List[dict] = []
    for condition in conditions:
        if not checkpoint_available(condition, checkpoint_epoch):
            print(f"[SKIP] {condition} : config ou checkpoint introuvable")
            continue
        try:
            rows.extend(
                evaluate_condition(
                    condition=condition,
                    start_vision=start_vision,
                    n_samples_test=n_samples_test,
                    split=split,
                    checkpoint_epoch=checkpoint_epoch,
                    modality_kwargs=modality_kwargs,
                    compute_accuracy=compute_accuracy,
                )
            )
        except Exception as e:  # checkpoint corrompu / en cours d'écriture, etc.
            print(f"[SKIP] {condition} : {type(e).__name__}: {e}")

    if not rows:
        return pd.DataFrame(
            columns=["condition", "start_v", "ssim", "lda_score", "accuracy"]
        ).set_index("condition")
    df = pd.DataFrame(rows).set_index("condition")
    return df


# --------------------------------------------------------------------------- #
# 2. Poids d'attention fixes par condition (+ graphe)
# --------------------------------------------------------------------------- #


def compute_attention_weights(
    conditions: Sequence[str],
    key_dims: Sequence[str],
    checkpoint_epoch: int,
) -> Dict[str, Dict[str, float]]:
    """
    Pour chaque condition : charge le tree_config d'entraînement, extrait les poids
    fixes (softmax des raw_weights) et les renormalise sur `key_dims` uniquement.
    """
    all_weights: Dict[str, Dict[str, float]] = {}

    for condition in conditions:
        if not checkpoint_available(condition, checkpoint_epoch):
            print(f"[SKIP] {condition} : config ou checkpoint introuvable")
            continue
        try:
            training_params = get_training_params("syn", condition)
            tree_config = training_params["attention_tree_config"]
            score_names = tree_config.all_score_names()

            fixed_weights = load_fixed_weights_from_checkpoint(condition, checkpoint_epoch, score_names)
            if not fixed_weights:
                continue

            sub = {k: fixed_weights[k] for k in key_dims}
        except Exception as e:  # checkpoint corrompu / en cours d'écriture, dims manquantes, etc.
            print(f"[SKIP] {condition} : {type(e).__name__}: {e}")
            continue

        total = sum(sub.values())
        all_weights[condition] = {k: v / total for k, v in sub.items()}

    print(f"{len(all_weights)}/{len(conditions)} conditions chargées")
    return all_weights


def _warn_unmatched_conditions(all_weights, seeds, sizes, condition_fmt):
    """Avertit si aucune condition de la grille ne figure dans all_weights (format de nom incohérent)."""
    expected = {condition_fmt.format(seed=seed, size=size) for seed in seeds for size in sizes}
    if all_weights and not expected & set(all_weights):
        print(f"[WARN] aucune condition au format '{condition_fmt}' dans les poids chargés "
              f"(ex. : {next(iter(all_weights))}) -> passer condition_fmt=...")


def compute_selection_stats(
    all_weights: Dict[str, Dict[str, float]],
    key_dims: Sequence[str],
    seeds: Sequence[int],
    sizes: Sequence[int],
    condition_fmt: str = "action_{seed}_{size}",
    confidence: float = 0.95,
) -> pd.DataFrame:
    """
    Par taille de réseau et par représentation : moyenne des poids sur les seeds
    et intervalle de confiance (loi de Student, n-1 ddl), borné à [0, 1].
    Renvoie un DataFrame long : size, dim, n, mean, std, ci_low, ci_high.
    """
    from scipy import stats

    _warn_unmatched_conditions(all_weights, seeds, sizes, condition_fmt)
    rows = []
    for size in sizes:
        for dim in key_dims:
            values = np.array([
                all_weights[c][dim]
                for c in (condition_fmt.format(seed=seed, size=size) for seed in seeds)
                if c in all_weights
            ])
            n = len(values)
            mean = values.mean() if n else np.nan
            std = values.std(ddof=1) if n > 1 else np.nan
            half = stats.t.ppf((1 + confidence) / 2, n - 1) * std / np.sqrt(n) if n > 1 else np.nan
            rows.append({
                "size": size, "dim": dim, "n": n, "mean": mean, "std": std,
                "ci_low": max(mean - half, 0.0), "ci_high": min(mean + half, 1.0),
            })
    return pd.DataFrame(rows)


_SV_FILL_ALPHA = 0.2


def plot_selection_by_size_compact_epochs(
    stats_by_epoch: Dict[int, pd.DataFrame],
    key_dims: Sequence[str],
    x_labels: Optional[Dict[str, str]] = None,
    colors: Optional[Dict[str, str]] = None,
    markers: Optional[Dict[str, str]] = None,
    epoch_labels: Optional[Dict[int, str]] = None,
    sizes: Optional[Sequence[int]] = None,
    width: float = 3.4,
    height: Optional[float] = None,
    fontsize: float = 8,
    log_x: bool = True,
    yticks: Sequence[float] = (0, 0.5, 1),
    ylabel: str = "Selection weights",
    xlabel: str = "Classifier hidden size",
    show_ci: bool = True,
    vertical: bool = False,
):
    """
    Version compacte (toutes les représentations sur un même graphe) côte à côte
    pour chaque epoch de `stats_by_epoch` : un panneau par epoch, axe y partagé,
    une seule légende (représentations) au-dessus de la figure.
    show_ci : affiche la bande d'IC (ci_low/ci_high). " (log scale)" est ajouté à xlabel si log_x.
    vertical : panneaux l'un au-dessus de l'autre (axe x partagé) au lieu de côte à côte.
    height : défaut 1.9 in (côte à côte) ou 1.6 in par panneau + 0.5 in (vertical).

    Figure dessinée à sa taille réelle pour une colonne d'un article double colonne
    (width ≈ 3.3-3.5 in) : l'inclure avec \\includegraphics[width=\\columnwidth]
    pour que `fontsize` (pt) corresponde à la taille imprimée.
    """
    x_labels = x_labels or {}
    colors = colors or {}
    markers = markers or {}
    epoch_labels = epoch_labels or {}
    epochs = list(stats_by_epoch)

    lw = 1.2
    line_kw = dict(linewidth=lw, linestyle="-", markersize=3.5,
                   markerfacecolor="white", markeredgewidth=lw)
    with plt.rc_context({"font.size": fontsize, "axes.linewidth": 0.6,
                         "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                         "xtick.major.size": 2.5, "ytick.major.size": 2.5}):
        if height is None:
            height = 1.6 * len(epochs) + 0.5 if vertical else 1.9
        nrows, ncols = (len(epochs), 1) if vertical else (1, len(epochs))
        fig, axes = plt.subplots(nrows, ncols, figsize=(width, height),
                                 sharex=vertical, sharey=True, squeeze=False)
        axes = axes.ravel()
        for ax, ep in zip(axes, epochs):
            stats_df = stats_by_epoch[ep]
            szs = sorted(stats_df["size"].unique())
            if sizes is not None:
                szs = [s for s in szs if s in set(sizes)]
            x = np.asarray(szs, dtype=float)
            for dim in key_dims:
                color = colors.get(dim, "#888888")
                d = stats_df[stats_df["dim"] == dim].set_index("size").loc[szs]
                if show_ci:
                    ax.fill_between(x, d["ci_low"], d["ci_high"], color=color,
                                    alpha=_SV_FILL_ALPHA, linewidth=0)
                ax.plot(x, d["mean"], color=color, marker=markers.get(dim, "o"),
                        label=x_labels.get(dim, dim), **line_kw)
            if log_x:
                ax.set_xscale("log", base=2)
                ax.xaxis.set_minor_locator(plt.NullLocator())
            ax.set_xticks(x)
            ax.set_xticklabels([str(s) for s in szs])
            ax.set_ylim(-0.03, 1.03)
            ax.set_yticks(list(yticks))
            ax.grid(True, linewidth=0.4, alpha=0.5)
            ax.tick_params(axis="both", labelsize=fontsize - 1, pad=2)
            ax.set_title(epoch_labels.get(ep, f"Epoch {ep}"), fontsize=fontsize, pad=3)
        if vertical:
            fig.supylabel(ylabel, fontsize=fontsize, x=0.0)
        else:
            axes[0].set_ylabel(ylabel, fontsize=fontsize)
        fig.supxlabel(xlabel + (" (log scale)" if log_x else ""), fontsize=fontsize, y=0.0)

        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.0),
                   ncol=len(labels), frameon=False, fontsize=fontsize,
                   handlelength=1.8, handletextpad=0.4, columnspacing=1.2, borderaxespad=0)
        fig.tight_layout(pad=0.2, w_pad=0.6, h_pad=0.4)
    plt.show()
    return fig, axes


 
 
 
 
