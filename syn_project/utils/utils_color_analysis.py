import colorsys

import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import StratifiedKFold, cross_val_score
from torchvision.utils import make_grid


CAT_NAMES = {0:"diamond", 1:"egg", 2:"triangle"}
CAT_NAMES_FR = {0:"diamant", 1:"oeuf", 2:"triangle"}


def get_grid_numpy(samples, nrow=10):
    grid = make_grid(samples, nrow=nrow, pad_value=1).permute(1, 2, 0)
    return grid.detach().cpu().numpy()


def plot_original_translated_comparison(original_images, result_images, max_images=30, nrow=10):
    num_to_show = min(len(original_images), max_images)
    orig_subset = original_images[:num_to_show]
    res_subset  = result_images[:num_to_show]

    grid_train   = get_grid_numpy(orig_subset, nrow=nrow)
    grid_decoded = get_grid_numpy(res_subset,  nrow=nrow)

    # Taille de figure basée sur les dimensions réelles des grilles en pixels
    dpi          = 100
    grid_h, grid_w = grid_train.shape[:2]
    fig_w        = (grid_w * 2) / dpi        # 2 grilles côte à côte
    fig_h        = (grid_h + 30) / dpi       # +30px pour le titre

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(fig_w, fig_h), dpi=dpi)

    ax1.imshow(grid_train, interpolation='nearest')
    ax1.axis('off')

    ax2.imshow(grid_decoded, interpolation='nearest')
    ax2.axis('off')

    fig.subplots_adjust(top=0.92, bottom=0.0, right=1.0, left=0.0, wspace=0.05)
    return fig


def rgb_to_hue(rgb_array: np.ndarray) -> np.ndarray:
    """Array (n, 3) RGB 0-1  →  array (n,) teinte H en degrés 0-360."""
    return np.array([
        colorsys.rgb_to_hsv(r, g, b)[0] * 360
        for r, g, b in rgb_array
    ])

def circular_mean_deg(angles_deg: np.ndarray) -> float:
    """Moyenne circulaire en degrés."""
    rad = np.deg2rad(angles_deg)
    return float(np.rad2deg(np.arctan2(np.sin(rad).mean(), np.cos(rad).mean())) % 360)

def circular_std_deg(angles_deg: np.ndarray) -> float:
    """Écart-type circulaire en degrés (Mardia & Jupp)."""
    rad = np.deg2rad(angles_deg)
    R   = np.sqrt(np.sin(rad).mean() ** 2 + np.cos(rad).mean() ** 2)
    return float(np.rad2deg(np.sqrt(-2 * np.log(R))))

def hue_to_sin_cos(hues_deg: np.ndarray) -> np.ndarray:
    """Encode la teinte en (sin, cos) pour respecter la circularité."""
    rad = np.deg2rad(hues_deg)
    return np.stack([np.sin(rad), np.cos(rad)], axis=1)

def compute_hue_metrics(
    colors_np: np.ndarray,
    labels: np.ndarray,
    cat_names: dict | None = None,
) -> dict:
    """
    Calcule les métriques circulaires sur les teintes.
 
    Returns
    -------
    dict avec les clés :
        kruskal_H, kruskal_p, lda_score,
        per_cat : {cat_id: {'mean_hue', 'std_hue', 'name'}}
    """
    cats  = np.unique(labels)
    hues  = rgb_to_hue(colors_np)
    if cat_names is None:
        cat_names = {c: f'Cat. {c}' for c in cats}
 
    # LDA sur (sin H, cos H), précision en validation croisée stratifiée (5 folds)
    X         = hue_to_sin_cos(hues)
    cv        = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    lda_score = cross_val_score(LinearDiscriminantAnalysis(), X, labels, cv=cv).mean()
 
    # Kruskal-Wallis sur teintes "dépliées" autour de la moyenne globale
    global_mean = circular_mean_deg(hues)
 
    def wrap_around_mean(h: np.ndarray, ref: float) -> np.ndarray:
        return (h - ref + 180) % 360 - 180
 
    groups_wrapped       = [wrap_around_mean(hues[labels == c], global_mean) for c in cats]
    H_stat, p_kruskal    = stats.kruskal(*groups_wrapped)
 
    per_cat = {
        c: {
            'name':     cat_names.get(c, f'Cat. {c}'),
            'mean_hue': circular_mean_deg(hues[labels == c]),
            'std_hue':  circular_std_deg(hues[labels == c]),
        }
        for c in cats
    }
 
    return {
        'kruskal_H': H_stat,
        'kruskal_p': p_kruskal,
        'lda_score': lda_score,
        'per_cat':   per_cat,
        'hues':      hues,          # conservé pour la visualisation
        'labels':    labels,
    }


HUE_ANALYSIS_SATURATION = 0.9
HUE_ANALYSIS_VALUE = 0.9
HUE_ANALYSIS_ALPHA = 0.75


def category_colors(colors_np: np.ndarray, labels: np.ndarray,
                    saturation: float | None = HUE_ANALYSIS_SATURATION,
                    value: float | None = HUE_ANALYSIS_VALUE,
                    hue_shift: dict | None = None) -> dict:
    """Couleur d'affichage de chaque catégorie : sa teinte moyenne (circulaire), avec saturation et value
    fixées pour des couleurs vives. saturation=None ou value=None -> couleur RGB moyenne brute.
    hue_shift : décalage de la teinte d'affichage par catégorie, en degrés, clé = indice ou nom
    (ex. {"diamond": 40}) : à utiliser quand deux catégories sont confondues par un daltonien
    (cf. colorblind_report). Ne change que la couleur des barres, pas les données tracées."""
    hues = rgb_to_hue(colors_np)
    name2idx = {n.lower(): i for i, n in CAT_NAMES.items()}
    shift = {name2idx.get(str(k).lower(), k): v for k, v in (hue_shift or {}).items()}
    if saturation is None or value is None:
        return {c: np.clip(colors_np[labels == c].mean(axis=0), 0, 1) for c in np.unique(labels)}
    return {c: np.array(colorsys.hsv_to_rgb(((circular_mean_deg(hues[labels == c]) + shift.get(c, 0)) % 360) / 360,
                                            saturation, value))
            for c in np.unique(labels)}


def hue_analysis(
    colors_np: np.ndarray,
    labels: np.ndarray,
    lang='en',
    ax=None,
    hue_shift: dict | None = None,
) -> tuple[dict, plt.Figure]:
    cats = np.unique(labels)
    hues = rgb_to_hue(colors_np)

    cat_names = CAT_NAMES
    if lang == 'fr':
        cat_names = CAT_NAMES_FR

    # Couleur de chaque catégorie : sa teinte moyenne, en version vive (cf. category_colors)
    mean_rgb = category_colors(colors_np, labels, hue_shift=hue_shift)

    metrics = compute_hue_metrics(colors_np, labels)

    standalone = ax is None
    if standalone:
        fig, ax = plt.subplots(figsize=(7, 4))

    for cat in cats:
        h = hues[labels == cat]
        color = mean_rgb[cat]
        label = f"{cat_names[cat]}"
        ax.hist(h, bins=36, range=(0, 360), color=color,
                alpha=HUE_ANALYSIS_ALPHA, label=label, edgecolor='none')

    label_x = 'Hue (°)'
    if lang =='fr':
        label_x = 'Teinte (°)'

    label_y = 'Number of examples'
    if lang =='fr':
        label_y = 'Nombre d\'exemples'

    ax.set_xlabel(label_x, fontsize=14)
    ax.set_ylabel(label_y, fontsize=14)
    ax.set_xlim(0, 360)
    ax.set_xticks(range(0, 361, 60))
    ax.tick_params(axis='both', labelsize=13)
    ax.grid(True, linewidth=0.4, alpha=0.4)
    ax.set_axisbelow(True)
    ax.legend(fontsize=14, framealpha=0.6)

    if standalone:
        plt.tight_layout()
        plt.close(fig)  # empêche l'affichage automatique dans Jupyter

    return metrics, fig


def _shape_icon(cat: int, color, s: float = 14):
    """Petite icône vectorielle (diamond / egg / triangle) de taille s points."""
    from matplotlib.offsetbox import DrawingArea
    from matplotlib.patches import Circle, Polygon

    da = DrawingArea(s, s, 0, 0)
    c = s / 2
    if cat == 0:    # diamond : losange (carré tourné de 45°)
        patch = Polygon([[c, 0], [s, c], [c, s], [0, c]], closed=True)
    elif cat == 1:  # egg : rond
        patch = Circle((c, c), s * 0.45)
    else:           # triangle équilatéral, centré verticalement
        h = s * np.sqrt(3) / 2
        y0 = (s - h) / 2
        patch = Polygon([[0, y0], [s, y0], [c, y0 + h]], closed=True)
    patch.set_facecolor(color)
    patch.set_edgecolor('none')
    da.add_artist(patch)
    return da


def _outline_runs(counts: np.ndarray, edges: np.ndarray, threshold: int):
    """Contours en escalier des suites d'intervalles consécutifs avec counts >= threshold.
    Les bords descendent jusqu'à la hauteur de l'intervalle voisin (0 aux extrémités)."""
    runs, n, i = [], len(counts), 0
    while i < n:
        if counts[i] < threshold:
            i += 1
            continue
        j = i
        while j + 1 < n and counts[j + 1] >= threshold:
            j += 1
        left = counts[i - 1] if i > 0 else 0
        right = counts[j + 1] if j + 1 < n else 0
        xs, ys = [edges[i]], [left]
        for k in range(i, j + 1):
            xs += [edges[k], edges[k + 1]]
            ys += [counts[k], counts[k]]
        xs.append(edges[j + 1]); ys.append(right)
        runs.append((xs, ys))
        i = j + 1
    return runs


def hue_silhouette(
    colors_np: np.ndarray,
    labels: np.ndarray,
    size: float = 3,
    bins: int = 36,
    alpha: float = 0.6,
    icon_size: float = 28,
    linewidth: float = 1.5,
    outline_min: int = 10,
    show_primaries: bool = False,
    background: str | None = '#f2f2f2',
    saturation: float | None = 0.75,
    value: float | None = 0.85,
    ax=None,
) -> plt.Figure:
    """Version mini de hue_analysis : histogrammes remplis, figure carrée, sans axes ni légende,
    avec une icône de la forme à côté du pic de chaque catégorie.
    Couleur de chaque catégorie : sa teinte moyenne (circulaire), avec saturation et value fixées
    pour la lisibilité. saturation=None ou value=None -> couleur RGB moyenne brute."""
    from matplotlib.offsetbox import AnnotationBbox

    cats = np.unique(labels)
    hues = rgb_to_hue(colors_np)

    standalone = ax is None
    if standalone:
        fig, ax = plt.subplots(figsize=(size, size))
    else:
        fig = ax.figure

    hists = {}
    for cat in cats:
        h = hues[labels == cat]
        if saturation is None or value is None:
            color = np.clip(colors_np[labels == cat].mean(axis=0), 0, 1)
        else:
            color = colorsys.hsv_to_rgb(circular_mean_deg(h) / 360, saturation, value)
        ax.hist(h, bins=bins, range=(0, 360), color=color, alpha=alpha, edgecolor='none')
        # contour opaque, tracé seulement sur les intervalles d'au moins outline_min exemples
        counts, edges = np.histogram(h, bins=bins, range=(0, 360))
        for xs, ys in _outline_runs(counts, edges, outline_min):
            ax.plot(xs, ys, color=color, linewidth=linewidth, solid_joinstyle='miter')
        hists[cat] = (counts, color)
    y_max = max(c.max() for c, _ in hists.values())

    if show_primaries:
        # teintes des couleurs pures : rouge (255,0,0) = 0° = 360°, vert (0,255,0) = 120°, bleu (0,0,255) = 240°.
        # Le rouge est tracé du côté (1° ou 359°, pour rester visible) du pic de catégorie le plus proche
        peaks = np.array([(edges[c.argmax()] + edges[c.argmax() + 1]) / 2 for c, _ in hists.values()])
        x_red = 359 if (360 - peaks).min() < peaks.min() else 1
        for x, c in [(x_red, (1, 0, 0)), (120, (0, 1, 0)), (240, (0, 0, 1))]:
            ax.axvline(x, color=c, linestyle=':', linewidth=3, zorder=0, clip_on=False)

    # icône à côté du pic, du côté où elle chevauche le moins de barres (toutes catégories) à sa hauteur
    ax_w_pt = (ax.get_window_extent().width if not standalone else size * fig.dpi) * 72 / fig.dpi
    ax_h_pt = ax_w_pt   # axe carré (set_box_aspect(1))
    icon_deg = icon_size * 360 / ax_w_pt                      # largeur de l'icône en degrés
    icon_cnt = icon_size * y_max * 1.1 / ax_h_pt              # hauteur de l'icône en nombre d'exemples
    total = np.sum([c for c, _ in hists.values()], axis=0)
    centers = (edges[:-1] + edges[1:]) / 2
    for cat, (counts, color) in hists.items():
        i = counts.argmax()
        x_peak, y_peak = centers[i], counts[i]

        def overlap(sign):
            x_icon = x_peak + sign * icon_deg
            if not (icon_deg / 2 <= x_icon <= 360 - icon_deg / 2):
                return np.inf
            near = np.abs(centers - x_icon) < (icon_deg + 360 / bins) / 2
            return np.clip(total[near] - (y_peak - icon_cnt / 2), 0, None).sum()

        sign = 1 if overlap(1) <= overlap(-1) else -1
        ax.add_artist(AnnotationBbox(
            _shape_icon(cat, color, icon_size), (x_peak, y_peak),
            xybox=(sign * icon_size, 0), boxcoords='offset points', frameon=False, annotation_clip=False,
        ))

    ax.set_xlim(0, 360)
    ax.set_ylim(0, y_max * 1.1)
    ax.set_box_aspect(1)
    # pas d'axes, mais on garde le fond de l'axe pour pouvoir le griser
    ax.set_xticks([]); ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    if background is not None:
        ax.set_facecolor(background)
        if standalone:
            fig.set_facecolor(background)
    else:
        ax.patch.set_visible(False)

    if standalone:
        plt.tight_layout(pad=0.1)
        plt.close(fig)  # empêche l'affichage automatique dans Jupyter
    return fig

