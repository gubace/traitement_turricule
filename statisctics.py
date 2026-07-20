import CZIImage as czi_img
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import glob
import os
from pathlib import Path
import pandas as pd
from tqdm import tqdm
import random
import seaborn as sns
import cv2
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

from scipy import stats
import matplotlib.patheffects as pe
from itertools import combinations

import scipy.stats
import seaborn as sns

from soil_analysis import SoilZoneAnalyzer

from soil_analysis import LocalZoneAnalyzer






# ============================================================================
# ANALYSE EN BATCH AVEC MÉTRIQUES LOCALES
# ============================================================================
def compute_folder_global_thresholds(
    folder_path,
    recursive=True,
    extensions=("*.tif", "*.tiff", "*.czi"),
    preprocess_dust=False,
    dust_thresholds={ "Blue": 11000, "Magenta": 1400 },
    verbose=True,
    max_images = 20,
    **threshold_kwargs,
):
    """
    Calcule des seuils globaux pour un dossier en prenant la médiane
    des seuils locaux calculés sur chaque image.

    Paramètres
    ----------
    folder_path : str
        Dossier contenant les images.
    recursive : bool
        Si True, parcourt aussi les sous-dossiers.
    extensions : tuple[str]
        Extensions des images à inclure.
    preprocess_dust : bool
        Si True, applique une suppression simple des poussières avant
        le calcul des seuils locaux.
    dust_thresholds : dict | None
        Seuils utilisés pour detect_dust_regions. Si None, valeurs par défaut.
    verbose : bool
        Affiche la progression.
    **threshold_kwargs : dict
        Paramètres transmis à SoilZoneAnalyzer.compute_channel_thresholds().

    Retour
    ------
    global_thresholds : dict
        Seuils globaux (médiane des seuils locaux).
    per_image_thresholds : list[dict]
        Résultats locaux par image.
    failed_images : list[dict]
        Images non traitées avec message d'erreur.
    """
    import os
    import glob
    import numpy as np

    if dust_thresholds is None:
        dust_thresholds = {"Blue": 10000, "Magenta": 1000}

    if not os.path.isdir(folder_path):
        raise FileNotFoundError(f"Dossier introuvable: {folder_path}")

    # 1) Collecte de toutes les images
    image_paths = []
    for ext in extensions:
        pattern = os.path.join(folder_path, "**", ext) if recursive else os.path.join(folder_path, ext)
        image_paths.extend(glob.glob(pattern, recursive=recursive))

    image_paths = list(set(image_paths)) # supprime les doublons
    random.shuffle(image_paths) # melange la liste
    if not image_paths:
        raise FileNotFoundError(f"Aucune image trouvée dans {folder_path} pour {extensions}.")

    # 2) Calcul des seuils locaux image par image
    per_image_thresholds = []
    failed_images = []

    for idx, image_path in enumerate(image_paths, start = 0):
        if idx > max_images - 1:
            print(f"Limite de {max_images} images atteinte, arrêt du traitement.")
            break
        try:
            print(f"[{idx}/{len(image_paths)}] Analyse: {os.path.basename(image_path)}")

            img = czi_img.CZIImage(image_path)

            if preprocess_dust:
                img.detect_dust_regions(thresholds=dust_thresholds)
                img.suppress_dust_artifacts()

            analyzer = SoilZoneAnalyzer(img)
            local_thresholds = analyzer.compute_channel_thresholds(**threshold_kwargs)

            local_result = {"image_path": image_path}
            for key, value in local_thresholds.items(): # on ne recupère que les seuils numériques, pas les infos de debug
                if key == 'blue_threshold' and value is not None:
                    local_result['blue_threshold'] = value
                
                elif key == 'magenta_threshold' and value is not None:
                    local_result['magenta_threshold'] = value
                
                elif key == 'green_threshold' and value is not None:
                    local_result['green_threshold'] = value

            if verbose:
                print(f"pour image : {image_path} seuils locaux calculés:{local_result}")
            per_image_thresholds.append(local_result)

        except Exception as e:
            failed_images.append({"image_path": image_path, "error": str(e)})
            if verbose:
                print(f"  -> Erreur: {e}")

    if not per_image_thresholds:
        raise RuntimeError("Impossible de calculer des seuils: toutes les images ont échoué.")

    # 3) Agrégation globale par médiane
    numeric_keys = sorted(
        set().union(*[set(d.keys()) for d in per_image_thresholds]) - {"image_path"} # on ne garde que les clés numériques, pas les chemins d'images
    )

    global_thresholds = {}
    for key in numeric_keys:
        values = [ # on recupere tous les seuils valides pour cette clé
            d[key]
            for d in per_image_thresholds
            if key in d and d[key] is not None and np.isfinite(d[key])
        ]
        if values:
            global_thresholds[key] = float(np.median(values))

    global_thresholds["threshold_source"] = "folder_median_local_thresholds"
    global_thresholds["n_images_used"] = len(per_image_thresholds)
    global_thresholds["n_images_total"] = len(image_paths)
    global_thresholds["n_failed"] = len(failed_images)

    if verbose:
        print("\nSeuils globaux (médiane des seuils locaux):")
        for key in sorted(global_thresholds.keys()):
            if key.startswith("n_") or key == "threshold_source":
                continue
            print(f"- {key}: {global_thresholds[key]:.3f}")
        print(
            f"Images utilisées: {global_thresholds['n_images_used']}/"
            f"{global_thresholds['n_images_total']}"
        )

    return global_thresholds, per_image_thresholds, failed_images



def analyze_batch_local_zones(
    folder_path,
    tile_size_um=50,
    max_images_per_folder=500,
    deconvolve_blue=True,
    min_valid_ratio=0.33,
    verbose=True,
    image_extensions=("*.czi", "*.tif", "*.tiff"),
    recursive=True,
    randomize_images=True,
    clip_green_max=600,
    clip_magenta_max=350,
    segmentation_kwargs=None,
    precomputed_thresholds=None,
    output_csv_path=None,
):
    """
    Analyse locale de plusieurs dossiers d'images.

    Paramètres:
    -----------
    folder_path : str
        chemin vers un dossier d'images
    tile_size_um : float
        Taille des tuiles en micromètres
    max_images_per_folder : int
        Nombre maximum d'images à traiter par dossier
    deconvolve_blue : bool
        Paramètre transmis à SoilZoneAnalyzer.segment_functional_zones()
    min_valid_ratio : float
        Ratio minimal de pixels valides par tuile
    verbose : bool
        Afficher la progression
    image_extensions : tuple[str]
        Extensions d'images à inclure (ex: ('*.czi', '*.tif', '*.tiff')).
    recursive : bool
        Parcours récursif des sous-dossiers.
    randomize_images : bool
        Mélange la liste des images avant sélection.
    clip_green_max : float | None
        Seuillage haut appliqué au canal vert avant segmentation (None pour désactiver).
    clip_magenta_max : float | None
        Seuillage haut appliqué au canal magenta avant segmentation (None pour désactiver).
    segmentation_kwargs : dict | None
        Paramètres supplémentaires pour segment_functional_zones().
    precomputed_thresholds : dict | None
        Seuils globaux optionnels passés à segment_functional_zones(precomputed_thresholds=...).
    output_csv_path : str | None
        Si fourni, exporte le DataFrame final au format CSV.

    Returns:
    --------
    pandas.DataFrame : Tableau avec toutes les métriques par tuile et par image
    """


    all_results = []
    segmentation_kwargs = dict(segmentation_kwargs or {})

    # S'assurer que folder_path est bien une chaîne de caractères et non une liste
    if isinstance(folder_path, (list, tuple)):
        if len(folder_path) == 1:
            folder_path = folder_path[0]
        else:
            raise ValueError(f"folder_path doit être un chemin unique (str), pas une liste de {len(folder_path)} dossiers.")

    folder_path = str(folder_path)
    path_parts = Path(folder_path).parts
    timepoint = path_parts[-2] if len(path_parts) >= 2 else Path(folder_path).name

    # Collecter les images multi-format
    image_files = []
    for ext in image_extensions:
        pattern = os.path.join(folder_path, "**", ext) if recursive else os.path.join(folder_path, ext)
        image_files.extend(glob.glob(pattern, recursive=recursive))

    image_files = sorted(set(image_files))
    if randomize_images:
        random.shuffle(image_files)

    nb_images = min(len(image_files), max_images_per_folder)

    if verbose:
        print(f"\n{'='*70}")
        print(f"Traitement du dossier : {folder_path}")
        print(f"Timepoint : {timepoint}")
        print(f"Images trouvées : {len(image_files)}, à traiter : {nb_images}")
        print(f"Formats pris en charge : {', '.join(image_extensions)}")
        print(f"{'='*70}\n")

    for filepath in tqdm( # barre de progression
        image_files[:nb_images],
        desc=f"{timepoint} - Images",
        disable=not verbose,
    ):
        try:
            # 1. Charger l'image (CZIImage gère CZI + TIFF)
            img = czi_img.CZIImage(filepath)

            # Prétraitement optionnel: écrêtage des valeurs aberrantes
            if clip_green_max is not None:
                img.seuiller(canal=1, seuil_value=float(clip_green_max), superior=False)
            if clip_magenta_max is not None:
                img.seuiller(canal=2, seuil_value=float(clip_magenta_max), superior=False)

            img.detect_dark_zones()
            img.detect_blur_regions()

            # 2. Segmenter les zones fonctionnelles
            analyzer = SoilZoneAnalyzer(img)
            segment_params = {
                'verbose': False,
                'deconvolve_blue': deconvolve_blue,
            }
            if precomputed_thresholds is not None:
                segment_params['precomputed_thresholds'] = precomputed_thresholds
            segment_params.update(segmentation_kwargs)
            analyzer.segment_functional_zones(**segment_params)

            # 3. Analyse locale par tuiles
            local_analyzer = LocalZoneAnalyzer(analyzer, tile_size_um=tile_size_um)
            tile_metrics = local_analyzer.compute_tile_metrics(
                min_valid_ratio=min_valid_ratio,
                verbose=False,
            )

            # 4. Ajouter les métadonnées à chaque tuile
            for tile in tile_metrics:
                tile['filename'] = os.path.basename(filepath)
                tile['timepoint'] = timepoint
                tile['magnification'] = img.metadata['magnification']
                tile['has_vegetal'] = img.metadata.get('has_vegetal', 'non_classifie')
                tile['position'] = img.metadata.get('position', 'non_classifie')
                tile['tile_size_um'] = tile_size_um
                tile['image_format'] = Path(filepath).suffix.lower()
                tile['folder_path'] = folder_path
                all_results.append(tile)

        except Exception as e:
            if verbose:
                print(f"❌ Erreur {os.path.basename(filepath)}: {e}")
            continue

    # Convertir en DataFrame
    df = pd.DataFrame(all_results)

    # Export CSV optionnel
    if output_csv_path is not None:
        output_dir = os.path.dirname(output_csv_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)

        cols_to_round = [
                        'valid_ratio', 'vegetal_pct', 'bacteria_pct', 'mo_pct',
                        'blue_mean', 'green_mean', 'magenta_mean', 'blue_median', 'green_median',
                        'magenta_median','vegetal_fragment_mean_size',
                        'bacteria_fragment_mean_size', 'bacteria_area_um2',
                        'mo_fragment_mean_size', 'mo_area_um2',
                        'pores_mean_size', 'bacteria_near_pore_pct', 'mo_near_pore_pct',
                        'vegetal_near_pore_pct', 'blue_mean_near_pore', 'green_mean_near_pore',
                        'magenta_mean_near_pore', 'blue_cv', 'green_cv', 'magenta_cv',
                        'pearson_green_magenta', 'pearson_green_blue', 'pearson_magenta_blue',
                        'bacteria_mo_manders_m1', 'bacteria_mo_manders_m2',
                        'bacteria_vegetal_manders_m1', 'bacteria_vegetal_manders_m2',
                        'mo_vegetal_manders_m1', 'mo_vegetal_manders_m2', 'green_magenta_ratio',
                        'green_blue_ratio', 'magenta_blue_ratio', 'haralick_homogeneity_green',
                        'haralick_contrast_green', 'haralick_energy_green',
                        'haralick_homogeneity_magenta', 'haralick_contrast_magenta',
                        'haralick_energy_magenta', 'zone_mo_bacteria_vegetal_pct',
                        'zone_mo_bacteria_vegetal_area_um2', 'zone_mo_vegetal_no_bacteria_pct',
                        'zone_mo_vegetal_no_bacteria_area_um2',
                        'zone_mo_bacteria_no_vegetal_pct',
                        'zone_mo_bacteria_no_vegetal_area_um2',
                        'zone_vegetal_bacteria_no_mo_pct',
                        'zone_vegetal_bacteria_no_mo_area_um2', 'zone_vegetal_only_pct',
                        'zone_vegetal_only_area_um2', 'zone_mo_only_pct',
                        'zone_mo_only_area_um2', 'zone_bacteria_only_pct',
                        'zone_bacteria_only_area_um2',
                        'zone_pores_pct', 'zone_pores_area_um2',
                        'total_bacteria_on_vegetal_pct', 'total_bacteria_on_vegetal_area_um2',
                        'total_bacteria_on_mo_pct', 'total_bacteria_on_mo_area_um2',
                        'vegetal_non_colonized_pct', 'vegetal_non_colonized_area_um2',
                        'mo_non_colonized_pct', 'mo_non_colonized_area_um2', 'valid_area_um2',
                        'vegetal_area_um2']
        for col in cols_to_round:
            if col in df.columns:
                df[col] = df[col].round(3)
        

        df.to_csv(output_csv_path, index=False, sep = ';')
        if verbose:
            print(f"CSV exporté: {output_csv_path}")

    if verbose:
        print(f"\n{'='*70}")
        print("✓ Analyse terminée")
        print(f"  Total de tuiles analysées : {len(df)}")
        if len(df) > 0 and 'timepoint' in df.columns:
            print("  Répartition par timepoint :")
            print(df['timepoint'].value_counts())
        else:
            print("  Aucune tuile valide produite.")
        print(f"{'='*70}\n")

    return df




def plot_batch_correlation_matrix(df, metrics = ['blue_mean','green_mean','magenta_mean'], timepoint=None, figsize=(12, 10)):
    """
    Affiche une matrice de corrélation entre les métriques
    
    Paramètres:
    -----------
    df : pandas.DataFrame
        Résultats de analyze_batch_local_zones()
    timepoint : str, optional
        Si spécifié, analyse uniquement ce timepoint (ex: 'T0')
        Si None, analyse toutes les données
    figsize : tuple
        Taille de la figure
    """
    
    
    # Filtrer par timepoint si spécifié
    if timepoint:
        df_filtered = df[df['timepoint'] == timepoint]
        title = f'Corrélations entre métriques - {timepoint}'
    else:
        df_filtered = df
        title = 'Corrélations entre métriques - Tous timepoints'
    
    # Sélectionner les colonnes numériques pertinentes
    numeric_cols = metrics
    
    # Garder uniquement les colonnes présentes
    available_cols = [col for col in numeric_cols if col in df_filtered.columns]
    
    # Calculer la matrice de corrélation
    corr_matrix = df_filtered[available_cols].corr()
    
    # Créer un masque pour cacher la moitié supérieure (le triangle supérieur)
    #mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    
    # Afficher
    fig, ax = plt.subplots(figsize=figsize)
    
    sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='RdBu_r',
               center=0, vmin=-1, vmax=1, square=True,
               linewidths=0.5, cbar_kws={"shrink": 0.8}, ax=ax)
    
    ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.show()


def filter_df_zone_vegetal(df, pct_low = 50, pct_high = 100, verbose = True):
    filtered_df = df[(df['vegetal_pct']>= pct_low) 
                     & (df['vegetal_pct'] <= pct_high)]

    if verbose:
        #print(f"  zone_vegetal: seuil à {pct_low} %")
        #print(f"  zone_vegetal: seuil à {pct_high} %")
        print(f"{len(filtered_df)}/{len(df)} lignes conservées")

    return filtered_df


def filter_df_zone_bacteria(df, pct_low = 50, pct_high = 100, verbose = True):
    filtered_df = df[(df['bacteria_pct']>= pct_low) 
                     & (df['bacteria_pct'] <= pct_high)]

    if verbose:
        #print(f"  zone_bacteria: seuil à {pct_low} %")
        #print(f"  zone_bacteria: seuil à {pct_high} %")
        print(f"{len(filtered_df)}/{len(df)} lignes conservées")

    return filtered_df

def filter_df_zone_pct(df, metric = None , pct_low = 50, pct_high = 100, verbose = True):
    if metric is None:
        print("⚠️ Aucun métrique spécifiée pour le filtrage")
        return df
    
    if metric not in df.columns:
        print(f"⚠️ La métrique '{metric}' n'existe pas dans le DataFrame")
        return df


    filtered_df = df[(df[metric] >= pct_low) & (df[metric] <= pct_high)]

    if verbose:
        #print(f"  {metric}: seuil à {pct_low} %")
        #print(f"  {metric}: seuil à {pct_high} %")
        print(f"{len(filtered_df)}/{len(df)} lignes conservées")

    return filtered_df

def filter_df_position(df, position = 'bord', verbose = True):
    if position not in ['bord', 'centre', 'non_classifie']:
        print(f"⚠️ Position '{position}' invalide. Choisissez parmi 'bord', 'centre', 'non_classifie'.")
        return df
    
    filtered_df = df[df['position'] == position]

    if verbose:

        print(f"{len(filtered_df)}/{len(df)} lignes conservées")

    return filtered_df

def filter_df_vegetal_label(df, vegetal_only = True, verbose = True):
    if vegetal_only:
        filtered_df = df[df['has_vegetal'] == 'True']
    else:
        filtered_df = df[df['has_vegetal'] != 'True']

    if verbose:
        print(f"{len(filtered_df)}/{len(df)} lignes conservées")

    return filtered_df

def filter_df_block(df, block_label, verbose = True):
    if block_label not in df['bloc'].unique():
        print(f"⚠️ Block label '{block_label}' non trouvé dans la colonne 'bloc'.")
        return df
    
    filtered_df = df[df['bloc'] == block_label]

    if verbose:
        print(f"{len(filtered_df)}/{len(df)} lignes conservées")

    return filtered_df

def test_aberant_values(df, metric = None):
    if metric not in df.columns:
        print("metrique invalide.")
        return None
    else :
        res_df = df[df[metric] == 0]
    return res_df

def plot_metrics_evolution_comparison(df_dict_groups, metrics, group_labels=None, 
                                     figsize=(20, 12),
                                    ignore_aberant_values=True, 
                                     ignore_null_values=False, 
                                     show_confidence_interval=True,
                                     show_percentage_evolution=False,
                                     show_kruskal_pvalue=False,
                                     show_posthoc_pvalues=False,
                                     n_cols=3,
                                     colors_spe = None,
                                     graphic_name = '',
                                     ):
    """
    Compare l'évolution temporelle de métriques entre plusieurs groupes de DataFrames.
    
    Parameters:
    -----------
    df_dict_groups : dict of dict
        Dictionnaire de dictionnaires avec les groupes et leurs DataFrames
        Ex: {
            'Groupe1': {'T0': df_T0_g1, 'T1': df_T1_g1, 'T2': df_T2_g1},
            'Groupe2': {'T0': df_T0_g2, 'T1': df_T1_g2, 'T2': df_T2_g2}
        }
    metrics : list of str
        Liste des métriques à afficher
    group_labels : dict, optional
        Labels personnalisés pour chaque groupe
        Ex: {'Groupe1': 'Centre', 'Groupe2': 'Bord'}
    figsize : tuple
        Taille de la figure (largeur, hauteur)
    ignore_aberant_values : bool
        Si True, filtre les valeurs aberrantes (±3σ)
    ignore_null_values : bool
        Si True, ignore les valeurs nulles
    show_confidence_interval : bool
        Si True, affiche l'intervalle de confiance (±1 écart-type)
    show_percentage_evolution : bool
        Si True, affiche un texte avec le pourcentage d'évolution entre chaque pas de temps
    show_kruskal_pvalue : bool
        Si True, affiche le résultat du test de Kruskal-Wallis global sur chaque sous-graphique
    show_posthoc_pvalues : bool
        Si True, affiche des étoiles de significativité suite à un test U de Mann-Whitney (avec correction de Bonferroni) entre temps successifs
    
    Returns:
    --------
    pandas.DataFrame : Tableau récapitulatif des statistiques par groupe et timepoint
    """

    if graphic_name == "":
        graphic_name = 'Comparaison de l\'évolution temporelle entre groupes'
    # Calculer la disposition des sous-graphiques
    n_metrics = len(metrics)
    n_rows = (n_metrics + n_cols - 1) // n_cols

    if len(colors_spe) != n_metrics :
        print("⚠️ La liste 'colors_spe' doit avoir la même longueur que le nombre de métriques. Les couleurs par défaut.")
        colors_spe = None
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    axes = axes.flatten() if n_metrics > 1 else [axes]
    
    # Définir les couleurs et styles pour chaque groupe
    colors = ['steelblue', 'crimson', 'forestgreen', 'darkorange', 'purple', 'brown']
    markers = ['o', 's', '^', 'D', 'v', 'p']
    linestyles = ['--']#, '--', '-.', ':', '-', '--']
    
    # Labels par défaut
    if group_labels is None:
        group_labels = {group: group for group in df_dict_groups.keys()}
    
    # Préparer le tableau récapitulatif
    summary_data = []
    
    
    for idx, metric in enumerate(metrics):
        ax = axes[idx]
        kruskal_arrays = []
        
        # Pour chaque groupe
        for group_idx, (group_name, df_dict) in enumerate(df_dict_groups.items()):
            # Extraire les timepoints et les trier
            timepoints = sorted(df_dict.keys())
            
            means = []
            stds = []
            medians = []
            n_samples = []
            raw_data_per_tp = []
            
            for tp in timepoints:
                df = df_dict[tp]
                
                # Vérifier que la métrique existe
                if metric not in df.columns:
                    print(f"⚠️ Métrique '{metric}' introuvable dans {group_name} - {tp}")
                    means.append(np.nan)
                    stds.append(np.nan)
                    medians.append(np.nan)
                    n_samples.append(0)
                    continue
                
                # Extraire les données
                data = df[metric].dropna()
                
                # Filtrer les valeurs nulles
                if ignore_null_values:
                    data = data[data != 0.0]
                
                # Filtrer les valeurs aberrantes
                if ignore_aberant_values and len(data) > 0:
                    mean_val = np.mean(data)
                    std_val = np.std(data)
                    data = data[(data >= mean_val - 3*std_val) & (data <= mean_val + 3*std_val)]
                
                if len(data) == 0:
                    means.append(np.nan)
                    stds.append(np.nan)
                    medians.append(np.nan)
                    n_samples.append(0)
                    raw_data_per_tp.append(np.array([]))
                    continue
                
                # Sauvegarder les données brutes pour le test de Kruskal-Wallis et Post-Hocs
                kruskal_arrays.append(data.values)
                raw_data_per_tp.append(data.values)
                
                # Calculer statistiques
                means.append(np.mean(data))
                stds.append(np.std(data))
                medians.append(np.median(data))
                n_samples.append(len(data))
                
                # Ajouter au récapitulatif
                summary_data.append({
                    'metric': metric,
                    'group': group_labels[group_name],
                    'timepoint': tp,
                    'mean': means[-1],
                    'std': stds[-1],
                    'median': medians[-1],
                    'n': n_samples[-1]
                })
            
            means = np.array(means)
            stds = np.array(stds)
            medians = np.array(medians)
            
            # Sélectionner la couleur et le style
            if colors_spe is None :
                color = colors[group_idx % len(colors)]
            else :
                color = colors_spe[idx]
            
            marker = markers[group_idx % len(markers)]
            linestyle = linestyles[group_idx % len(linestyles)]
            
            # Tracer la courbe de la moyenne
            ax.plot(timepoints, means, marker=marker, linewidth=2.5, 
                   label=f'{group_labels[group_name]} (moyenne)', 
                   color=color, markersize=10, zorder=3, linestyle=linestyle)

            ax.margins(x=0.08)
            
            # Intervalle de confiance (±1 écart-type)
            if show_confidence_interval:
                # On s'assure de ne pas afficher de limites inférieures impossibles (< 0)
                lower_bound = np.maximum(0, means - stds)
                ax.fill_between(timepoints, lower_bound, means + stds, 
                               alpha=0.15, color=color)
            
            # Annoter les valeurs sur les points
            for i, (tp, mean) in enumerate(zip(timepoints, means)):
                if not np.isnan(mean):
                    # Décaler verticalement selon le groupe (en points, indépendant de la valeur)
                    # Centrage sur (n-1)/2 pour que les offsets soient symétriques autour de 0,
                    # avec un écart minimum de ±12 pts pour ne jamais coller au point
                    raw_offset = (group_idx - (len(df_dict_groups) - 1) / 2) * 20
                    offset_pts = np.sign(raw_offset) * max(abs(raw_offset), 12) if raw_offset != 0 else 12
                    ax.annotate(f'{mean:.2f}',
                               xy=(tp, mean),
                               xytext=(0, offset_pts),
                               textcoords='offset points',
                               ha='center', va='bottom' if offset_pts >= 0 else 'top',
                               fontsize=11, color=color, fontweight='bold')
                    
                    # Annoter l'évolution en pourcentage
                    if (show_percentage_evolution or show_posthoc_pvalues) and i > 0:
                        prev_mean = means[i-1]
                        if not np.isnan(prev_mean) and prev_mean != 0:
                            pct_change = ((mean - prev_mean) / prev_mean) * 100
                            sign = "+" if pct_change > 0 else ""
                            
                            annot_text = ""
                            if show_percentage_evolution:
                                annot_text = f'{sign}{pct_change:.1f}%'
                            
                            # Ajout de la p-value Post-Hoc
                            if show_posthoc_pvalues and len(raw_data_per_tp[i-1]) > 0 and len(raw_data_per_tp[i]) > 0:
                                num_comparisons = max(1, len(timepoints) - 1)
                                try:
                                    stat, p_val = scipy.stats.mannwhitneyu(raw_data_per_tp[i-1], raw_data_per_tp[i], alternative='two-sided')
                                    # Correction de Bonferroni
                                    p_val = min(p_val * num_comparisons, 1.0)
                                    
                                    if p_val < 0.001:
                                        stars = "***"
                                    elif p_val < 0.01:
                                        stars = "**"
                                    elif p_val < 0.05:
                                        stars = "*"
                                    else:
                                        stars = "ns"
                                        
                                    if annot_text:
                                        annot_text += f"\n{stars}"
                                    else:
                                        annot_text = stars
                                except ValueError:
                                    pass
                            
                            if annot_text:
                                # Position : milieu entre les deux poins
                                mid_x = (i - 1 + i) / 2
                                mid_y = (prev_mean + mean) / 2
                                
                                ax.text(mid_x, mid_y, annot_text,
                                        ha='center', va='center', fontsize=11,
                                        color=color, style='italic', fontweight='bold',
                                        bbox=dict(facecolor='white', alpha=0.8, edgecolor=color, boxstyle='round,pad=0.2', linewidth=0.5))
        
        # Affichage de la p-value Kruskal-Wallis globale pour le sous-graphique
        if show_kruskal_pvalue and len(kruskal_arrays) >= 2:
            try:
                stat, p_val = scipy.stats.kruskal(*kruskal_arrays)
                p_text = "p < 0.0001" if p_val < 0.0001 else f"p = {p_val:.3f}"
                ax.annotate(f"Kruskal-Wallis : {p_text}", 
                            xy=(0.02, 0.96), xycoords='axes fraction',
                            ha='left', va='top', fontsize=11, color='black', alpha=0.8,
                            bbox=dict(boxstyle='round,pad=0.2', facecolor='white', edgecolor='gray', alpha=0.8, linewidth=0.5))
            except ValueError:
                # E.g. tous les arrays sont identiques
                pass
        
        # Personnalisation
        ax.set_title(f'{metric}', fontsize=11, fontweight='bold')
        ax.set_xlabel('Timepoint', fontsize=12)
        ax.set_ylabel('Valeur', fontsize=12)
        ax.grid(True, alpha=0.3)
    
    # Cacher les axes non utilisés
    for idx in range(n_metrics, len(axes)):
        axes[idx].axis('off')
    
    # Légende unique pour toute la figure (récupérée depuis le premier sous-graphique)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=len(df_dict_groups),
               fontsize=12, framealpha=0.9, bbox_to_anchor=(0.5, -0.02))
    
    # Titre général
    title = f'{graphic_name}'
    if ignore_aberant_values:
        title += '\n(valeurs aberrantes filtrées: ±3σ)'
    if ignore_null_values:
        title += ' | (valeurs nulles exclues)'
    
    plt.suptitle(title, fontsize=14, fontweight='bold', y=0.995)
    plt.tight_layout(rect=[0, 0.06, 1, 0.98])
    plt.show()
    
    # Créer le DataFrame récapitulatif
    summary_df = pd.DataFrame(summary_data)
    
    return summary_df

def plot_metrics_same_graph(
    df_dict,
    metrics,
    figsize=(12, 8),
    ignore_aberant_values=True,
    ignore_null_values=False,
    show_confidence_interval=True,
    show_percentage_evolution=False,
    show_posthoc_pvalues=False,
    colors=None,
):
    """
    Affiche plusieurs métriques sur un même graphique.

    Parameters
    ----------
    df_dict : dict
        Exemple :
        {
            'T0': df_T0,
            'T1': df_T1,
            'T2': df_T2
        }

    metrics : list[str]
        Liste des métriques à afficher.

    show_confidence_interval : bool
        Affiche moyenne ± std.

    Returns
    -------
    pd.DataFrame
        Tableau récapitulatif des statistiques.
    """

    timepoints = sorted(df_dict.keys())

    timepoint_positions = {
        "T0": 0,
        "T1": 15,
        "T2": 23,
    }

    x = [timepoint_positions[tp] for tp in timepoints]

    if colors is None:
        colors = plt.cm.tab10(np.linspace(0, 1, len(metrics)))

    fig, ax = plt.subplots(figsize=figsize)

    summary_data = []

    for metric_idx, metric in enumerate(metrics):

        means = []
        stds = []
        raw_data_per_tp = []

        for tp in timepoints:

            

            df = df_dict[tp]

            if metric not in df.columns:
                means.append(np.nan)
                stds.append(np.nan)
                continue

            data = df[metric].dropna()

            if ignore_null_values:
                data = data[data != 0]

            if ignore_aberant_values and len(data) > 0:
                mean_val = np.mean(data)
                std_val = np.std(data)

                data = data[
                    (data >= mean_val - 3 * std_val)
                    & (data <= mean_val + 3 * std_val)
                ]

            if len(data) == 0:
                means.append(np.nan)
                stds.append(np.nan)
                continue

            mean = np.mean(data)
            std = np.std(data)

            means.append(mean)
            stds.append(std)

            raw_data_per_tp.append(data.values)

            summary_data.append({
                "metric": metric,
                "timepoint": tp,
                "mean": mean,
                "std": std,
                "n": len(data)
            })

        means = np.array(means)
        stds = np.array(stds)

        color = colors[metric_idx]

        # Courbe principale
        ax.plot(
            x,
            means,
            marker="o",
            linestyle = "--",
            linewidth=2.5,
            markersize=8,
            label=metric,
            color=color,
            zorder=3
        )

        for i, mean in enumerate(means): # valeurs sur les points
            if np.isnan(mean):
                continue
            offset_pts = 12 + metric_idx * 2.5
            ax.annotate(
                f"{mean:.3f}",
                xy=(x[i], mean),
                xytext=(0, offset_pts),
                textcoords="offset points",
                ha="center",
                fontsize=12,
                color=color,
                fontweight="bold"
            )

        for i in range(1, len(means)):

            if np.isnan(means[i]) or np.isnan(means[i-1]):
                continue

            annot_text = ""

            # -----------------------------
            # Evolution %
            # -----------------------------
            if show_percentage_evolution and means[i-1] != 0:

                pct_change = (
                    (means[i] - means[i-1])
                    / means[i-1]
                    * 100
                )

                sign = "+" if pct_change > 0 else ""

                annot_text += f"{sign}{pct_change:.1f}%"

            # -----------------------------
            # Test statistique
            # -----------------------------
            if (
                show_posthoc_pvalues
                and len(raw_data_per_tp[i-1]) > 0
                and len(raw_data_per_tp[i]) > 0
            ):

                try:

                    stat, p_val = scipy.stats.mannwhitneyu(
                        raw_data_per_tp[i-1],
                        raw_data_per_tp[i],
                        alternative="two-sided"
                    )

                    n_comparisons = max(1, len(timepoints) - 1)
                    p_val = min(p_val * n_comparisons, 1.0)

                    if p_val < 0.001:
                        stars = "***"
                    elif p_val < 0.01:
                        stars = "**"
                    elif p_val < 0.05:
                        stars = "*"
                    else:
                        stars = "ns"

                    if annot_text:
                        annot_text += "\n"

                    annot_text += stars

                except ValueError:
                    pass

            if annot_text:

                mid_y = (means[i] + means[i-1]) / 2

                # décale les annotations selon la métrique
                y_offset = metric_idx * np.nanstd(means) * 0.05

                mid_x = (x[i] + x[i-1]) / 2

                ax.text(
                    mid_x,
                    mid_y + y_offset,
                    annot_text,
                    fontsize=8,
                    color=color,
                    ha="center",
                    va="center",
                    fontweight="bold",
                    bbox=dict(
                        facecolor="white",
                        alpha=0.7,
                        edgecolor=color,
                        boxstyle="round,pad=0.2"
                    )
                )

        # Intervalle de confiance
        if show_confidence_interval:

            lower = np.maximum(0, means - stds)

            ax.fill_between(
                x,
                lower,
                means + stds,
                color=color,
                alpha=0.1
            )

    ax.set_title(
        "Évolution temporelle des métriques",
        fontsize=14,
        fontweight="bold"
    )

    ax.set_xlabel("Timepoint")
    ax.set_ylabel("Valeur")

    ax.grid(True, alpha=0.3)
    ax.legend()

    ax.set_xticks(x)
    ax.set_xticklabels(timepoints)

    plt.tight_layout()
    plt.show()

    return pd.DataFrame(summary_data)


# ============================================================================
# FONCTIONS DE VISUALISATION (VIOLIN, BIVARIATE, CLUSTERING)
# ============================================================================

def _flatten_df_dict_groups(df_dict_groups, group_labels=None):
    """Aplatit le dictionnaire de sous-dataframes en un seul DataFrame avec les colonnes Timepoint et Group."""
    all_data = []
    if group_labels is None:
        group_labels = {g: g for g in df_dict_groups.keys()}
    for grp, t_dict in df_dict_groups.items():
        grp_label = group_labels.get(grp, grp)
        for tp, df in t_dict.items():
            df_temp = df.copy()
            df_temp['Group'] = grp_label
            df_temp['Timepoint'] = tp
            all_data.append(df_temp)
    return pd.concat(all_data, ignore_index=True) if all_data else pd.DataFrame()

def plot_violin_distributions(df_dict_groups, metrics, group_labels=None, figsize=None, ignore_aberant_values=True, n_cols=3):
    """
    Affiche la distribution (Violin Plot) de plusieurs métriques au cours du temps,
    séparée par Groupes et Timepoints.
    """
    df = _flatten_df_dict_groups(df_dict_groups, group_labels)
    if df.empty:
        return
        
    n_metrics = len(metrics)
    n_cols = min(n_cols, n_metrics)
    n_rows = (n_metrics + n_cols - 1) // n_cols
    
    if figsize is None:
        figsize = (18, max(5, 5 * n_rows))
        
    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    axes = axes.flatten() if n_metrics > 1 else [axes]
    
    unique_times = sorted(df['Timepoint'].dropna().unique())
    global_handles, global_labels = None, None
    
    for idx, metric in enumerate(metrics):
        ax = axes[idx]
        
        if metric not in df.columns:
            print(f"⚠️ Métrique '{metric}' introuvable.")
            ax.axis('off')
            continue
            
        data = df.copy()
        
        if ignore_aberant_values:
            mean_val = data[metric].mean()
            std_val = data[metric].std()
            data = data[(data[metric] >= mean_val - 3*std_val) & (data[metric] <= mean_val + 3*std_val)]
            
        groups = data['Group'].unique()
        is_split = len(groups) == 2
        
        sns.violinplot(data=data, x='Timepoint', y=metric, hue='Group', ax=ax,
                       inner="quartile", order=unique_times, density_norm="area", 
                       split=is_split,
                       linewidth=1.2, palette="muted", cut=0, alpha=0.6)
                       
        if global_handles is None and ax.get_legend() is not None:
            global_handles, global_labels = ax.get_legend_handles_labels()
            
        if ax.get_legend() is not None:
            ax.get_legend().remove()
                       
        # Ajout d'un point pour la moyenne
        for i, tp in enumerate(unique_times):
            for j, grp in enumerate(groups):
                grp_data = data[(data['Timepoint'] == tp) & (data['Group'] == grp)]
                if not grp_data.empty:
                    grp_mean = grp_data[metric].mean()
                    if is_split:
                        offset = -0.08 if j == 0 else 0.08
                    elif len(groups) > 1:
                        offset = (j - (len(groups) - 1) / 2) * (0.8 / len(groups))
                    else:
                        offset = 0
                    ax.scatter(i + offset, grp_mean, color='white', edgecolor='black', zorder=10, s=40)
                       
        ax.set_title(f'Distribution: {metric}', fontsize=12, fontweight='bold', pad=10)
        ax.set_xlabel('')
        ax.set_ylabel('Valeur')
        ax.tick_params(axis='x', labelsize=10)
        ax.grid(axis='y', linestyle='--', alpha=0.5)
        sns.despine(ax=ax, left=True)
        
    for idx in range(n_metrics, len(axes)):
        axes[idx].axis('off')
        
    if global_handles:
        fig.legend(global_handles, global_labels, loc='lower center', bbox_to_anchor=(1.12, 0.5), title='Groupe', title_fontsize='11')
        
    plt.suptitle("Distribution des métriques par tuile au cours du temps", fontsize=16, fontweight='bold', y=1.02)
    
    if global_handles:
        plt.tight_layout(rect=[0, 0, 0.95, 1])
    else:
        plt.tight_layout()
        
    plt.show()

def plot_bivariate_scatter(df_dict_groups, x_metric, y_metric, group_labels=None, alpha=0.3, ignore_aberant_values=True, max_points_per_group=5000, plot_type="scatter"):
    """
    Affiche un nuage de points (ou densité) pour voir la relation entre deux métriques.
    On crée un graphique par Groupe pour garder une bonne lisibilité, en colorant par Timepoint.
    
    Paramètres:
    - max_points_per_group: Limite le nombre de points affichés (sous-échantillonnage).
    - plot_type: "scatter" pour un nuage de points classique, "kde" pour un tracé de densité de contours, "hist" pour une carte de chaleur 2D.
    """
    df = _flatten_df_dict_groups(df_dict_groups, group_labels)
    if df.empty or x_metric not in df.columns or y_metric not in df.columns:
        print(f"⚠️ Données manquantes.")
        return
        
    groups = df['Group'].unique()
    
    for grp in groups:
        data = df[df['Group'] == grp].copy()
        if ignore_aberant_values:
            for col in [x_metric, y_metric]:
                mean_val = data[col].mean()
                std_val = data[col].std()
                data = data[(data[col] >= mean_val - 3*std_val) & (data[col] <= mean_val + 3*std_val)]
                
        # Sous-échantillonnage si on a trop de points
        if max_points_per_group is not None and len(data) > max_points_per_group:
            data = data.sample(n=max_points_per_group, random_state=42)
                
        g = sns.JointGrid(data=data, x=x_metric, y=y_metric, hue='Timepoint', 
                          palette="viridis", height=8, ratio=5)
                          
        if plot_type == "scatter":
            # Tailles des points et opacité réduites pour mieux gérer le nombre de tuiles
            g.plot_joint(sns.scatterplot, alpha=alpha, s=10, linewidth=0)
        elif plot_type == "kde":
            # Lignes de niveaux de densité
            g.plot_joint(sns.kdeplot, fill=False, alpha=0.7, levels=5, linewidths=1.5)
        elif plot_type == "hist":
            # Carte de chaleur (histogramme 2D par densité)
            g.plot_joint(sns.histplot, bins=60, alpha=0.6)
            
        g.plot_marginals(sns.kdeplot, fill=True, common_norm=False, alpha=0.3)
        
        g.fig.suptitle(f'Dynamique Bivariée: {x_metric} vs {y_metric} (Groupe: {grp})', fontweight='bold', fontsize=14, y=1.02)
        plt.show()

def plot_tile_clusters(df_dict_groups, features, n_clusters=3, group_labels=None, figsize=(18, 6)):
    """
    Identifie des "États" de tuiles à l'aide d'un clustering (K-Means) sur tous les groupes,
    et trace l'évolution de ces états pour chaque groupe.
    """
    df = _flatten_df_dict_groups(df_dict_groups, group_labels)
    if df.empty:
        return df
        
    missing_features = [f for f in features if f not in df.columns]
    if missing_features:
        print(f"⚠️ Caractéristiques manquantes : {missing_features}")
        return df

    valid_data = df.dropna(subset=features + ['Timepoint', 'Group']).copy()
    if len(valid_data) == 0:
        return valid_data
        
    X = valid_data[features].values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    valid_data['Cluster'] = kmeans.fit_predict(X_scaled)
    
    cluster_labels_map = {i: f'Cluster {chr(65+i)}' for i in range(n_clusters)}
    valid_data['Cluster_Name'] = valid_data['Cluster'].map(cluster_labels_map)
    
    # Définir une palette de couleurs fixe pour garantir la cohérence
    cluster_names = sorted(cluster_labels_map.values())
    palette = sns.color_palette("Set2", n_clusters)
    color_map = {name: palette[i] for i, name in enumerate(cluster_names)}
    
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)
    valid_data['PCA_1'] = X_pca[:, 0]
    valid_data['PCA_2'] = X_pca[:, 1]
    variance_expl = sum(pca.explained_variance_ratio_) * 100
    
    groups = valid_data['Group'].unique()
    fig, axes = plt.subplots(1, len(groups) + 1, figsize=figsize)
    
    # 1. Scatterplot de la PCA
    sns.scatterplot(data=valid_data, x='PCA_1', y='PCA_2', hue='Cluster_Name', 
                    palette=color_map, alpha=0.6, s=20, edgecolor=None, ax=axes[0])
    axes[0].set_title(f'États (PCA - Var: {variance_expl:.1f}%)')
    
    # 2. Bar charts pour chaque groupe
    for i, grp in enumerate(groups):
        ax = axes[i+1]
        grp_data = valid_data[valid_data['Group'] == grp]
        counts = grp_data.groupby(['Timepoint', 'Cluster_Name']).size().unstack(fill_value=0)
        
        # S'assurer que chaque cluster est présent même si sa valeur est 0 (pour garder les couleurs)
        for c in cluster_names:
            if c not in counts.columns:
                counts[c] = 0
        counts = counts[cluster_names]
        
        proportions = counts.div(counts.sum(axis=1), axis=0) * 100
        
        bar_colors = [color_map[c] for c in proportions.columns]
        proportions.plot(kind='bar', stacked=True, color=bar_colors, ax=ax, edgecolor='black', width=0.8, legend=False)
        
        # Annoter les pourcentages au milieu de chaque segment
        for c in ax.containers:
            # Ne pas afficher le texte si le pourcentage est trop petit (ex: < 4%) pour la lisibilité
            labels = [f"{v.get_height():.1f}%" if v.get_height() > 4 else "" for v in c]
            ax.bar_label(c, labels=labels, label_type='center', fontsize=9, fontweight='bold', color='black')
            
        ax.set_title(f'Évolution: {grp}')
        ax.set_ylabel('Proportion (%)' if i == 0 else '')
    
    handles, labels = axes[-1].get_legend_handles_labels()
    fig.legend(handles, labels, title='État de la tuile', bbox_to_anchor=(1.05, 0.9), loc='upper left')
    
    print("\n" + "="*50)
    print("PROFIL INTERPRÉTATIF DES CLUSTERS (Moyennes brutes)")
    print("="*50)
    centers_raw = scaler.inverse_transform(kmeans.cluster_centers_)
    centers_df = pd.DataFrame(centers_raw, columns=features, index=cluster_labels_map.values())
    print(centers_df.T.round(3))
    
    plt.tight_layout()
    plt.show()
    
    return valid_data

def plot_composition_bars(df_dict_groups, mode='macro', group_labels=None, figsize=(15, 6), normalize=False):
    """
    Affiche des histogrammes de la composition moyenne des tuiles au cours du temps,
    séparés par groupes. En absolu (µm²) ou en relatif (%).
    
    Paramètres:
    -----------
    df_dict_groups : dict
        Dictionnaire de dictionnaires avec les groupes et leurs DataFrames (e.g. {'Bord': {'T0': df, ...}})
    mode : str
        'macro' : barres groupées pour les grandes classes en chevauchement (végétal, bactéries, MO, pores).
        'micro' : barres empilées pour les classes fines détaillées (exclusives).
    group_labels : dict, optional
        Pour renommer l'affichage des groupes.
    figsize : tuple
        Taille globale de la figure.
    normalize : bool
        Si True, normalise et affiche la répartition à 100%. Si False, laisse en aires absolues (µm²).
    """
    import matplotlib.patheffects as pe
    
    if mode == 'macro':
        metrics = ['vegetal_area_um2', 'bacteria_area_um2', 'mo_area_um2', 'zone_pores_area_um2']
        is_stacked = False
        # Couleurs spécifiques pour le mode macro
        color_map = {
            'vegetal_area_um2': 'blue',
            'bacteria_area_um2': "#27C027",
            'mo_area_um2': 'magenta',
            'zone_pores_area_um2': 'saddlebrown'
        }
    elif mode == 'micro':
        metrics = [
            'zone_pores_area_um2', 'zone_vegetal_mo_pure_area_um2','zone_vegetal_pure_area_um2', 
            'zone_vegetal_colonised_area_um2','zone_bacteria_free_area_um2', 'zone_mo_colonized_vegetal_area_um2',
            'zone_mo_colonized_area_um2', 'zone_mo_pure_area_um2', 
        ]
        is_stacked = True
        # Couleurs qui correspondent à plot_zones_combined
        color_map = {
            'zone_pores_area_um2': '#8B0000',
            'zone_vegetal_mo_pure_area_um2': '#FF8C00',
            'zone_vegetal_pure_area_um2': '#0000FF',
            'zone_vegetal_colonised_area_um2': '#00CED1',
            'zone_bacteria_free_area_um2': '#00FF00',
            'zone_mo_colonized_vegetal_area_um2': '#9370DB',
            'zone_mo_colonized_area_um2': '#FFD700',
            'zone_mo_pure_area_um2': '#FF1493',
        }
    else:
        raise ValueError("Le mode doit être 'macro' ou 'micro'.")
        
    if group_labels is None:
        group_labels = {g: g for g in df_dict_groups.keys()}
        
    groups = list(df_dict_groups.keys())
    fig, axes = plt.subplots(1, len(groups), figsize=figsize, sharey=True)
    if len(groups) == 1:
        axes = [axes]

    
    for i, grp in enumerate(groups):
        ax = axes[i]
        t_dict = df_dict_groups[grp]
        timepoints = sorted(t_dict.keys())
        
        # Agréger les moyennes pour ce groupe
        means_data = []
        for tp in timepoints:
            df = t_dict[tp]
            
            # Récupérer les moyennes des métriques présentes
            available_metrics = [m for m in metrics if m in df.columns]
            if not available_metrics:
                print(f"⚠️ Aucune métrique '{mode}' trouvée pour {grp} à {tp}")
                means_data.append({m: 0 for m in metrics})
                continue
                
            means = df[available_metrics].mean().to_dict()
            
            # Remplir les manquantes par 0
            for m in metrics:
                if m not in means:
                    means[m] = 0
            
            # Normalisation à 100% si demandée
            if normalize:
                total = sum(means.values())
                if total > 0:
                    means = {k: (v / total) * 100 for k, v in means.items()}
                
            means['Timepoint'] = tp
            means_data.append(means)
            
        df_means = pd.DataFrame(means_data).set_index('Timepoint')
        df_means = df_means[metrics] # Forcer l'ordre
        
        # Tracer
        df_means.plot(kind='bar', stacked=is_stacked, color=[color_map[m] for m in metrics], 
                      ax=ax, width=0.8, edgecolor='black', legend=False)
        
        # Annotations textuelles
        for c in ax.containers:
            max_val = df_means.values.max() if not df_means.empty else 1
            if normalize:
                labels = [f"{v.get_height():.1f}%" if v.get_height() > 4 else "" for v in c]
            else:
                # On ajuste le seuil d'affichage : ne montrer que si la barre fait plus de 4% de la valeur max
                labels = [f"{v.get_height():.0f}" if v.get_height() > (max_val * 0.04) else "" for v in c]
                
            l_type = 'center' if is_stacked else 'edge'
            text_color = 'white' if is_stacked else 'black'
            stroke_color = 'black' if is_stacked else 'white'
            
            ax.bar_label(c, labels=labels, label_type=l_type, fontsize=9, fontweight='bold', color=text_color,
                         path_effects=[pe.withStroke(linewidth=2, foreground=stroke_color)])
            
        # Esthétique de l'axe
        ax.set_title(f'Groupe: {group_labels.get(grp, grp)}')
        ax.set_xlabel('Temps', fontsize=11)
        ax.tick_params(axis='x', rotation=0)
        
        if i == 0:
            ax.set_ylabel('Proportion Moyenne (%)' if normalize else 'Surface Moyenne (µm²)', fontsize=11)
            
    # Traitement des labels pour la légende
    handles, labels = axes[0].get_legend_handles_labels()
    clean_labels = [l.replace('zone_', '').replace('_area_um2', '').replace('_pct', '').replace('_', ' ').capitalize() for l in labels]
    
    # Légende en dehors des graphiques
    fig.legend(handles, clean_labels, loc='center right', bbox_to_anchor=(1.12, 0.5), title='Classes / Zones', title_fontsize='11')
    
    plt.suptitle(f"Composition moyenne des tuiles ({mode.title()})", y=1.05, fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 0.95, 1]) # Laisser de la place à droite pour la légende
    plt.show()

def plot_global_composition_pie(df, tile_size_um=50, figsize=(12, 10)):
    """
    Affiche la composition globale moyenne d'une tuile (tous timepoints confondus).
    Utilise un camembert pour les zones micro (mutuellement exclusives) et trace des 
    anneaux externes pour visualiser les chevauchements des groupes macro (Végétal, MO, Bactéries).
    Inclut également la proportion d'aire invalide (hors-analyse).
    """
    
    tile_area = tile_size_um ** 2
    
    # Ordre stratégique pour garder un maximum de contiguïté sur le cercle
    metrics_order = [
        'zone_vegetal_pure_area_um2',           # Végétal
        'zone_vegetal_mo_pure_area_um2',        # Végétal + MO
        'zone_mo_pure_area_um2',                # MO
        'zone_mo_colonized_area_um2',           # MO + Bactéries
        'zone_mo_colonized_vegetal_area_um2',   # Végétal + MO + Bactéries
        'zone_vegetal_colonised_area_um2',      # Végétal + Bactéries
        'zone_bacteria_free_area_um2',          # Bactéries (libres)
        'zone_pores_area_um2',                  # Pores
        #'zone_background_area_um2',             # Fond
    ]
    
    # Couleurs du camembert intérieur (doit correspondre à plot_zones_combined)
    colors_micro = {
        'zone_vegetal_pure_area_um2': '#0000FF',
        'zone_vegetal_mo_pure_area_um2': '#FF8C00',
        'zone_mo_pure_area_um2': '#FF1493',
        'zone_mo_colonized_area_um2': '#FFD700',
        'zone_mo_colonized_vegetal_area_um2': '#9370DB',
        'zone_vegetal_colonised_area_um2': '#00CED1',
        'zone_bacteria_free_area_um2': '#00FF00',
        'zone_pores_area_um2': '#8B0000',
        #'zone_background_area_um2': '#404040'
    }
    
    # 1. Calcul des moyennes
    means = {m: df[m].mean() for m in metrics_order if m in df.columns}
    
    # Calcul de la zone non-analysée (flou/bordure)
    valid_mean = df['valid_area_um2'].mean()
    invalid_area = tile_area - valid_mean
    if invalid_area < 0: 
        invalid_area = 0
        
    means['invalid_area_um2'] = invalid_area
    colors_micro['invalid_area_um2'] = '#CCCCCC' # Gris clair
    metrics_order.append('invalid_area_um2')
    
    # Création des listes pour matplotlib
    labels_micro_clean = [m.replace('zone_', '').replace('_area_um2', '').replace('_', ' ').capitalize() for m in metrics_order]
    values_micro = [means.get(m, 0) for m in metrics_order]
    colors_list = [colors_micro[m] for m in metrics_order]
    
    # 2. Préparation de la figure
    fig, ax = plt.subplots(figsize=figsize)
    
    # Tracer le camembert (radius de 1.0)
    wedges, texts, autotexts = ax.pie(values_micro, labels=None, autopct='', 
                                      colors=colors_list, startangle=76, 
                                      wedgeprops=dict(width=0.7, edgecolor='w'))
    
    # Ajouter les pourcentages uniquement pour les grandes pars (>2%)
    for i, p in enumerate(autotexts):
        pct = (values_micro[i] / tile_area) * 100
        if pct > 2:
            p.set_text(f"{pct:.1f}%")
            p.set_color('white')
            p.set_fontweight('bold')
            # Contour noir pour lisibilité
            p.set_path_effects([pe.withStroke(linewidth=2, foreground='black')])
            
    # 3. Anneaux Macro (Extérieurs)
    # Définition des groupes Macro
    macro_configs = [
        {'name': 'Végétal', 'color': 'blue', 'radius': 1.05, 'width': 0.05, 
         'contains': ['zone_vegetal_pure_area_um2', 'zone_vegetal_mo_pure_area_um2', 
                      'zone_mo_colonized_vegetal_area_um2', 'zone_vegetal_colonised_area_um2'],
         'anchor': 'zone_vegetal_pure_area_um2'},
        {'name': 'MO', 'color': 'magenta', 'radius': 1.12, 'width': 0.05,
         'contains': ['zone_vegetal_mo_pure_area_um2', 'zone_mo_pure_area_um2', 
                      'zone_mo_colonized_area_um2', 'zone_mo_colonized_vegetal_area_um2'],
         'anchor': 'zone_mo_pure_area_um2'},
        {'name': 'Bactéries', 'color': 'green', 'radius': 1.19, 'width': 0.05,
         'contains': ['zone_mo_colonized_area_um2', 'zone_mo_colonized_vegetal_area_um2', 
                      'zone_vegetal_colonised_area_um2', 'zone_bacteria_free_area_um2'],
         'anchor': 'zone_bacteria_free_area_um2'}
    ]
    
    for macro in macro_configs:
        macro_wedges = []
        anchor_angle = None
        # Trouver les angles pour chaque tranche appartenant au groupe Macro
        for idx, metric in enumerate(metrics_order):
            if metric in macro['contains']:
                theta1, theta2 = wedges[idx].theta1, wedges[idx].theta2
                
                # Tracer l'anneau (Arc de cercle avec épaisseur)
                w = patches.Wedge((0,0), macro['radius'], theta1, theta2, 
                                  width=macro['width'], facecolor=macro['color'], 
                                  edgecolor='white', alpha=0.8)
                ax.add_patch(w)
                
                if metric == macro['anchor']:
                    anchor_angle = np.mean([theta1, theta2])
                
                # Sauvegarder pour ajouter un label centralisé par anneau
                macro_wedges.append((theta1, theta2))
                
        # Calcul du pourcentage total du masque
        macro_area = sum(means.get(m, 0) for m in macro['contains'])
        macro_pct = (macro_area / tile_area) * 100
        
        # Afficher la légende textuelle du Macro au niveau de sa composante pure
        if macro_wedges:
            if anchor_angle is None:
                # Fallback au premier bloc de l'arc (si la zone "pure" a une aire nulle)
                anchor_angle = np.mean([macro_wedges[0][0], macro_wedges[0][1]])
                
            x = (macro['radius'] + 0.17) * np.cos(np.radians(anchor_angle))
            y = (macro['radius'] + 0.17) * np.sin(np.radians(anchor_angle))
            ax.text(x, y, f"{macro['name']}\n{macro_pct:.1f}%", color=macro['color'], fontweight='bold', 
                    ha='center', va='center', fontsize=11)

    # 4. Légendes
    ax.legend(wedges, labels_micro_clean, title="Détail des zones (Micro)",
              loc="center left", bbox_to_anchor=(1.11, 0.5))

    plt.title(f"Composition globale d'une tuile moyenne ({tile_area} µm²)", fontsize=16, fontweight='bold', pad=40)
    plt.axis('equal')  # Pour que le camembert soit bien rond
    ax.margins(0.0) # Réduit l'espace blanc autour du camembert
    plt.tight_layout()
    plt.show()

def plot_channel_composition_pie(df, channel='bacteries', figsize=(8, 8)):
    """
    Affiche un camembert simplifié représentant la composition d'une zone macro spécifique
    (Végétal, MO, ou Bactéries) en ses différentes sous-zones (micro).
    
    Paramètres:
    -----------
    df : pandas.DataFrame
        Le DataFrame contenant les métriques de zones calculées.
    channel : str
        Le canal macro à analyser. Choix: 'vegetal', 'mo', ou 'bacteries'.
    figsize : tuple
        Taille de la figure.
    """
    
    # Standardisation de l'entrée
    channel = channel.lower()
    if channel in ['bactéries', 'bacteria', 'bacterien']:
        channel = 'bacteries'
    elif channel in ['matiere organique', 'matière organique']:
        channel = 'mo'
        
    # Définition des groupes Macro et de leurs sous-composantes
    macro_configs = {
        'vegetal': {
            'name': 'Végétal',
            'contains': [
                'zone_vegetal_pure_area_um2', 
                'zone_vegetal_mo_pure_area_um2', 
                'zone_vegetal_colonised_area_um2', 
                'zone_mo_colonized_vegetal_area_um2'
            ]
        },
        'mo': {
            'name': 'Matière Organique (MO)',
            'contains': [
                'zone_mo_pure_area_um2', 
                'zone_vegetal_mo_pure_area_um2', 
                'zone_mo_colonized_area_um2', 
                'zone_mo_colonized_vegetal_area_um2'
            ]
        },
        'bacteries': {
            'name': 'Bactéries',
            'contains': [
                'zone_bacteria_free_area_um2', 
                'zone_mo_colonized_area_um2',
                'zone_vegetal_colonised_area_um2',  
                'zone_mo_colonized_vegetal_area_um2'
            ]
        }
    }
        
    if channel not in macro_configs:
        print(f"⚠️ Canal '{channel}' invalide. Choisissez parmi : 'vegetal', 'mo', 'bacteries'.")
        return
        
    config = macro_configs[channel]
    metrics = config['contains']
    
    # Couleurs consistantes avec plot_global_composition_pie
    colors_micro = {
        'zone_vegetal_pure_area_um2': '#0000FF',
        'zone_vegetal_mo_pure_area_um2': '#FF8C00',
        'zone_mo_pure_area_um2': '#FF1493',
        'zone_mo_colonized_area_um2': '#FFD700',
        'zone_mo_colonized_vegetal_area_um2': '#9370DB',
        'zone_vegetal_colonised_area_um2': '#00CED1',
        'zone_bacteria_free_area_um2': '#00FF00',
    }
    
    # Calcul des moyennes
    means = {m: df[m].mean() for m in metrics if m in df.columns}
    
    total_area = sum(means.values())
    if total_area == 0:
        print(f"⚠️ La surface totale analysée pour '{config['name']}' est nulle ou absente des données.")
        return
        
    # Préparation des données pour matplotlib
    labels_micro_clean = [m.replace('zone_', '').replace('_area_um2', '').replace('_', ' ').capitalize() for m in metrics]
    values_micro = [means.get(m, 0) for m in metrics]
    colors_list = [colors_micro[m] for m in metrics]
    
    # Création du plot
    fig, ax = plt.subplots(figsize=figsize)
    
    wedges, texts, autotexts = ax.pie(
        values_micro, labels=None, autopct='%1.1f%%', 
        colors=colors_list, startangle=74, 
        wedgeprops=dict(width=0.7, edgecolor='w', linewidth=1.5)
    )
    
    # Style des pourcentages
    for p in autotexts:
        try:
            val = float(p.get_text().strip('%'))
        except ValueError:
            val = 0
            
        if val > 0:  # Ne pas afficher si c'est nul
            p.set_color('white')
            p.set_fontweight('bold')
            p.set_path_effects([pe.withStroke(linewidth=2, foreground='black')])
        else:
            p.set_text('')
        
    ax.legend(wedges, labels_micro_clean, title=f"Sous-zones ({config['name']})",
              loc="center left", bbox_to_anchor=(1, 0, 0.5, 1))

    plt.title(f"Composition de la famille : {config['name']}", fontsize=14, fontweight='bold', pad=20)
    plt.axis('equal')
    plt.tight_layout()
    plt.show()

def plot_composition_bars(df_dict_groups, mode='macro', group_labels=None, figsize=(15, 6), normalize=False):
    """
    Affiche des histogrammes de la composition moyenne des tuiles au cours du temps,
    séparés par groupes. En absolu (µm²) ou en relatif (%).
    
    Paramètres:
    -----------
    df_dict_groups : dict
        Dictionnaire de dictionnaires avec les groupes et leurs DataFrames (e.g. {'Bord': {'T0': df, ...}})
    mode : str
        'macro' : barres groupées pour les grandes classes en chevauchement (végétal, bactéries, MO, pores).
        'micro' : barres empilées pour les classes fines détaillées (exclusives).
    group_labels : dict, optional
        Pour renommer l'affichage des groupes.
    figsize : tuple
        Taille globale de la figure.
    normalize : bool
        Si True, normalise et affiche la répartition à 100%. Si False, laisse en aires absolues (µm²).
    """
    import matplotlib.patheffects as pe
    
    if mode == 'macro':
        metrics = ['vegetal_area_um2', 'bacteria_area_um2', 'mo_area_um2', 'zone_pores_area_um2']
        is_stacked = False
        # Couleurs spécifiques pour le mode macro
        color_map = {
            'vegetal_area_um2': "#2525BD",
            'bacteria_area_um2': "#27C027",
            'mo_area_um2': "#C02276",
            'zone_pores_area_um2': "#5C0202"
        }
    elif mode == 'micro':
        metrics = [
            'zone_pores_area_um2', 'zone_vegetal_mo_pure_area_um2','zone_vegetal_pure_area_um2', 
            'zone_vegetal_colonised_area_um2','zone_bacteria_free_area_um2', 'zone_mo_colonized_vegetal_area_um2',
            'zone_mo_colonized_area_um2', 'zone_mo_pure_area_um2', 
        ]
        is_stacked = True
        # Couleurs qui correspondent à plot_zones_combined
        color_map = {
            'zone_pores_area_um2': "#8B0000",
            'zone_vegetal_mo_pure_area_um2': "#FF8C00",
            'zone_vegetal_pure_area_um2': "#0000FF",
            'zone_vegetal_colonised_area_um2': "#00CED1",
            'zone_bacteria_free_area_um2': "#00FF00",
            'zone_mo_colonized_vegetal_area_um2': "#9370DB",
            'zone_mo_colonized_area_um2': "#FFD700",
            'zone_mo_pure_area_um2': "#FF1493",
        }
    else:
        raise ValueError("Le mode doit être 'macro' ou 'micro'.")
        
    if group_labels is None:
        group_labels = {g: g for g in df_dict_groups.keys()}
        
    groups = list(df_dict_groups.keys())
    fig, axes = plt.subplots(1, len(groups), figsize=figsize, sharey=True)
    if len(groups) == 1:
        axes = [axes]

    
    for i, grp in enumerate(groups):
        ax = axes[i]
        t_dict = df_dict_groups[grp]
        timepoints = sorted(t_dict.keys())
        
        # Agréger les moyennes pour ce groupe
        means_data = []
        for tp in timepoints:
            df = t_dict[tp]
            
            # Récupérer les moyennes des métriques présentes
            available_metrics = [m for m in metrics if m in df.columns]
            if not available_metrics:
                print(f"⚠️ Aucune métrique '{mode}' trouvée pour {grp} à {tp}")
                means_data.append({m: 0 for m in metrics})
                continue
                
            means = df[available_metrics].mean().to_dict()
            
            # Remplir les manquantes par 0
            for m in metrics:
                if m not in means:
                    means[m] = 0
            
            # Normalisation à 100% si demandée
            if normalize:
                total = sum(means.values())
                if total > 0:
                    means = {k: (v / total) * 100 for k, v in means.items()}
                
            means['Timepoint'] = tp
            means_data.append(means)
            
        df_means = pd.DataFrame(means_data).set_index('Timepoint')
        df_means = df_means[metrics] # Forcer l'ordre
        
        # Tracer
        df_means.plot(kind='bar', stacked=is_stacked, color=[color_map[m] for m in metrics], 
                      ax=ax, width=0.8, edgecolor='black', legend=False, alpha = 0.95)
        
        # Annotations textuelles
        for c in ax.containers:
            max_val = df_means.values.max() if not df_means.empty else 1
            if normalize:
                labels = [f"{v.get_height():.1f}%" if v.get_height() > 4 else "" for v in c]
            else:
                # On ajuste le seuil d'affichage : ne montrer que si la barre fait plus de 4% de la valeur max
                labels = [f"{v.get_height():.0f}" if v.get_height() > (max_val * 0.04) else "" for v in c]
                
            l_type = 'center' if is_stacked else 'edge'
            text_color = 'white' if is_stacked else 'black'
            stroke_color = 'black' if is_stacked else 'white'
            
            ax.bar_label(c, labels=labels, label_type=l_type, fontsize=9, fontweight='bold', color=text_color,
                         path_effects=[pe.withStroke(linewidth=2, foreground=stroke_color)])
            
        # Esthétique de l'axe
        ax.set_title(f'Groupe: {group_labels.get(grp, grp)}')
        ax.set_xlabel('Temps', fontsize=11)
        ax.tick_params(axis='x', rotation=0)
        
        if i == 0:
            ax.set_ylabel('Proportion Moyenne (%)' if normalize else 'Surface Moyenne (µm²)', fontsize=11)
            
    # Traitement des labels pour la légende
    handles, labels = axes[0].get_legend_handles_labels()
    clean_labels = [l.replace('zone_', '').replace('_area_um2', '').replace('_pct', '').replace('_', ' ').capitalize() for l in labels]
    
    # Légende en dehors des graphiques
    fig.legend(handles, clean_labels, loc='center right', bbox_to_anchor=(1.12, 0.5), title='Classes / Zones', title_fontsize='11')
    
    plt.suptitle(f"Composition moyenne des tuiles ({mode.title()})", y=1.05, fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 0.95, 1]) # Laisser de la place à droite pour la légende
    plt.show()

def plot_metrics_boxplots(
    df,
    metrics,
    figsize=None,
    n_cols=3,
    max_points=1000,
    same_scale=False,
    margin_ratio=0.05,
):
    """
    Affiche un boxplot pour chaque métrique spécifiée, sans découpage temporel,
    avec les points sous-jacents visibles en transparence.

    Paramètres:
    -----------
    df : pandas.DataFrame
        Le DataFrame contenant les données.
    metrics : list of str
        Liste des métriques à afficher.
    figsize : tuple, optionnel
        Dimensions de la figure globale.
    n_cols : int
        Nombre de colonnes pour les sous-graphes.
    max_points : int, optionnel
        Nombre maximum de points à afficher.
    same_scale : bool, optionnel
        Si True, tous les graphiques utilisent la même échelle Y.
    margin_ratio : float, optionnel
        Marge ajoutée aux bornes Y lorsque same_scale=True.
    """
    valid_metrics = [m for m in metrics if m in df.columns]

    if not valid_metrics:
        print("⚠️ Aucune des métriques spécifiées n'a été trouvée dans le DataFrame.")
        return

    n_metrics = len(valid_metrics)
    n_cols = min(n_cols, n_metrics)
    n_rows = (n_metrics + n_cols - 1) // n_cols

    if figsize is None:
        figsize = (5 * n_cols, 6 * n_rows)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    axes = np.atleast_1d(axes).flatten()

    # Sous-échantillonnage pour les points
    if max_points is not None and len(df) > max_points:
        df_points = df.sample(n=max_points, random_state=42)
    else:
        df_points = df

    # Calcul des bornes globales si demandé
    if same_scale:
        global_min = min(df[m].min() for m in valid_metrics)
        global_max = max(df[m].max() for m in valid_metrics)

        span = global_max - global_min
        margin = span * margin_ratio if span > 0 else 1

        y_limits = (global_min - margin, global_max + margin)

    for i, metric in enumerate(valid_metrics):
        ax = axes[i]

        median_value = df[metric].median()

        sns.boxplot(
            data=df,
            y=metric,
            ax=ax,
            width=0.4,
            fill = True,
            color="black",
            #linecolor = "#4276B6",
            showfliers=False,
            boxprops=dict(alpha=0.6),
        )

        

        sns.stripplot(
            data=df_points,
            y=metric,
            ax=ax,
            color="black",
            alpha=0.4,
            jitter=0.15,
            size=4,
            zorder=0,
        )


        ax.text(
            0.15,
            median_value,
            f"{median_value:.2f}",
            transform=ax.get_yaxis_transform(),
            va="center"
        )

        

        

        if same_scale:
            ax.set_ylim(y_limits)

        ax.set_title(metric, fontsize=12, fontweight="bold")
        ax.set_ylabel("")

    # Masquer les axes inutilisés
    for j in range(i + 1, len(axes)):
        axes[j].axis("off")

    plt.tight_layout()
    plt.show()

def _compact_letter_display(group_names, pairwise_results, alpha=0.05):
    """
    Génère le Compact Letter Display (CLD) :
    deux groupes qui partagent une lettre ne sont PAS significativement différents.
    Algorithme sweep simple (sweep algorithm).
    """
    n = len(group_names)
    idx = {g: i for i, g in enumerate(group_names)}

    # Matrice de différences significatives
    diff_matrix = np.zeros((n, n), dtype=bool)
    for pair_key, result in pairwise_results.items():
        g1, g2 = pair_key.split(" vs ")
        if result["p_value"] < alpha:
            i, j = idx[g1], idx[g2]
            diff_matrix[i, j] = True
            diff_matrix[j, i] = True

    # Initialisation : une lettre par groupe
    letters = {g: set() for g in group_names}
    letter_id = 0

    def next_letter(n):
        """Retourne 'a', 'b', ..., 'z', 'aa', 'ab', ..."""
        alphabet = "abcdefghijklmnopqrstuvwxyz"
        if n < 26:
            return alphabet[n]
        return alphabet[n // 26 - 1] + alphabet[n % 26]

    # Groupes homogènes : paires non-significatives
    assigned = [False] * n
    letter_id = 0
    for i in range(n):
        for j in range(i + 1, n):
            if not diff_matrix[i, j]:
                # i et j sont dans le même groupe homogène → même lettre
                letter = next_letter(letter_id)
                # Vérifier qu'aucun membre du groupe ne diffère de i ou j
                # (approche simplifiée : on groupe seulement les paires directes)
                letters[group_names[i]].add(letter)
                letters[group_names[j]].add(letter)
                letter_id += 1

    # Groupes sans aucune lettre → lettre unique (tous différents)
    for g in group_names:
        if not letters[g]:
            letters[g].add(next_letter(letter_id))
            letter_id += 1

    # Compresser les lettres : trier et joindre
    result = {g: "".join(sorted(letters[g])) for g in group_names}
    return result


def plot_metric_boxplots_evolution(
    df_dict,
    metric,
    figsize=None,
    same_scale=False,
    margin_ratio=0.05,
    test_type="kruskal",
    pairwise=True,
    alpha=0.05,
    box_color="black",
):
    """
    Affiche l'évolution d'une métrique à travers plusieurs groupes (timesteps, conditions, etc.)
    avec boxplots uniquement (sans points).
    Affiche le test global et le Compact Letter Display (CLD) directement sur le graphe.

    Paramètres:
    -----------
    df_dict : dict
        Dictionnaire {'T0': df_T0, 'T1': df_T1, ...}.
    metric : str
        Nom de la colonne à afficher.
    figsize : tuple, optionnel
        Dimensions de la figure.
    same_scale : bool
        Si True, échelle Y commune.
    margin_ratio : float
        Marge Y quand same_scale=True.
    test_type : str
        "kruskal" (Kruskal-Wallis + Mann-Whitney) ou "anova" (ANOVA + Tukey).
    pairwise : bool
        Si True, effectue et affiche les tests pairwise.
    alpha : float
        Seuil de significativité (défaut 0.05).
    box_color : str
        Couleur des boxplots.

    Retour:
    -------
    dict : Résultats statistiques
    """
    if not df_dict:
        print("⚠️ Le dictionnaire de DataFrames est vide.")
        return None

    valid_groups = {}
    for group_name, df in df_dict.items():
        if metric in df.columns:
            valid_groups[group_name] = df
        else:
            print(f"⚠️ Métrique '{metric}' non trouvée dans le groupe '{group_name}'")

    if not valid_groups:
        print(f"⚠️ Métrique '{metric}' absente de tous les DataFrames.")
        return None

    group_names = sorted(valid_groups.keys())
    n_groups = len(group_names)

    if figsize is None:
        figsize = (3 + 2 * n_groups, 7)

    fig, ax = plt.subplots(figsize=figsize)

    # Construire le DataFrame long pour seaborn
    plot_data = []
    for group_name in group_names:
        for value in valid_groups[group_name][metric].dropna():
            plot_data.append({"Groupe": group_name, metric: value})
    plot_df = pd.DataFrame(plot_data)

    # Bornes Y
    if same_scale:
        global_min = min(df[metric].min() for df in valid_groups.values())
        global_max = max(df[metric].max() for df in valid_groups.values())
        span = global_max - global_min
        margin = span * margin_ratio if span > 0 else 1
        y_limits = (global_min - margin, global_max + margin)
    else:
        y_limits = None

    # Boxplots
    sns.boxplot(
        data=plot_df,
        whis = 1.3,
        x="Groupe",
        y=metric,
        order=group_names,
        ax=ax,
        width=0.5,
        fill=True,
        color=box_color,
        showfliers=True,
        boxprops=dict(alpha=0.6),
    )

    # Médiane sur chaque boîte
    for i, group_name in enumerate(group_names):
        median_value = valid_groups[group_name][metric].median()
        ax.text(
            i,
            median_value,
            f"{median_value:.2f}",
            ha="center",
            va="bottom",
            fontweight="bold",
            fontsize=13,
            color="black",
        )

    if y_limits is not None:
        ax.set_ylim(y_limits)

    ax.set_xlabel("Groupe", fontsize=15, fontweight="bold")
    ax.set_ylabel(metric, fontsize=15, fontweight="bold")
    ax.set_title(f"Évolution de la métrique : {metric}", fontsize=14, fontweight="bold")

    # ========== TESTS STATISTIQUES ==========
    stats_results = {}

    if len(group_names) >= 2:
        # --- Test global ---
        groups_data = [valid_groups[g][metric].dropna().values for g in group_names]

        if test_type.lower() == "kruskal":
            statistic, p_value = stats.kruskal(*groups_data)
            test_name = "Kruskal-Wallis"
        elif test_type.lower() == "anova":
            statistic, p_value = stats.f_oneway(*groups_data)
            test_name = "ANOVA"
        else:
            print(f"⚠️ test_type='{test_type}' non reconnu. Kruskal-Wallis utilisé.")
            statistic, p_value = stats.kruskal(*groups_data)
            test_name = "Kruskal-Wallis"

        sig_star = (
            "***" if p_value < 0.001
            else "**" if p_value < 0.01
            else "*" if p_value < alpha
            else "ns"
        )

        stats_results["global"] = {
            "test": test_name,
            "statistic": statistic,
            "p_value": p_value,
            "significant": p_value < alpha,
        }

        # Bandeau test global (coin supérieur droit)
        #ax.text(
        #    0.98, 0.98,
        #    f"{test_name}  p={p_value:.4f} {sig_star}",
        #    transform=ax.transAxes,
        #    ha="right", va="top",
        #    fontsize=10,
        #    bbox=dict(boxstyle="round,pad=0.4", facecolor="wheat", alpha=0.6),
        #)

        # --- Tests pairwise + CLD ---
        if pairwise:
            pairwise_results = {}

            for g1, g2 in combinations(group_names, 2):
                d1 = valid_groups[g1][metric].dropna().values
                d2 = valid_groups[g2][metric].dropna().values
                stat_pw, p_pw = stats.mannwhitneyu(d1, d2, alternative="two-sided")
                pair_key = f"{g1} vs {g2}"
                pairwise_results[pair_key] = {
                    "statistic": stat_pw,
                    "p_value": p_pw,
                    "significant": p_pw < alpha,
                }

            stats_results["pairwise"] = pairwise_results

            # Compact Letter Display
            cld = _compact_letter_display(group_names, pairwise_results, alpha=alpha)

            # Calculer la position Y des lettres : au-dessus du whisker supérieur
            y_max_data = max(
                valid_groups[g][metric].dropna().quantile(0.75)
                + 1.5 * (
                    valid_groups[g][metric].dropna().quantile(0.75)
                    - valid_groups[g][metric].dropna().quantile(0.25)
                )
                for g in group_names
            )
            current_ylim = ax.get_ylim()
            letter_y = y_max_data + (current_ylim[1] - current_ylim[0]) * 0.04

            # Étendre l'axe Y si besoin
            if letter_y > current_ylim[1] * 0.95:
                ax.set_ylim(current_ylim[0], letter_y + (current_ylim[1] - current_ylim[0]) * 0.08)

            for i, group_name in enumerate(group_names):
                ax.text(
                    i,
                    letter_y,
                    cld[group_name],
                    ha="center",
                    va="bottom",
                    fontsize=15,
                    fontweight="bold",
                    color="#C0392B",
                )

    plt.tight_layout()
    plt.show()


    return stats_results


def plot_channel_composition_bars(
    df_dict_groups,
    channel="MO",
    group_labels=None,
    figsize=(15, 6),
    normalize=False,
    show_percentage_evolution=True,
    show_posthoc_pvalues=True
):
    """
    Affiche la composition détaillée d'un canal (MO, Vegetal ou bacteries)
    sous forme de barres empilées avec les deltas d'évolution et la 
    significativité statistique (Mann-Whitney U-test avec correction de Bonferroni).

    Parameters
    ----------
    df_dict_groups : dict
        Dictionnaire de groupes contenant des sous-dictionnaires par timepoint.
    channel : str
        'MO', 'Vegetal' ou 'bacteries'
    group_labels : dict, optional
        Labels personnalisés pour les groupes.
    figsize : tuple, optional
        Dimensions de la figure.
    normalize : bool, optional
        Si True, normalise les barres à 100%.
    show_percentage_evolution : bool, optional
        Afficher le % de variation entre deux timepoints consécutifs.
    show_posthoc_pvalues : bool, optional
        Afficher les étoiles de significativité (Mann-Whitney).
    """

    import matplotlib.pyplot as plt
    import pandas as pd
    import matplotlib.patheffects as pe
    import scipy.stats as stats  # Ajouté pour le test de Mann-Whitney

    channel = channel.lower()

    zone_configs = {
        "vegetal": {
            "metrics": [
                "zone_vegetal_pure_area_um2",
                "zone_vegetal_colonised_area_um2",
                "zone_vegetal_mo_pure_area_um2",
                "zone_mo_colonized_vegetal_area_um2",
            ],
            "colors": {
                "zone_vegetal_pure_area_um2": "#0000FF",
                "zone_vegetal_colonised_area_um2": "#00CED1",
                "zone_vegetal_mo_pure_area_um2": "#FF8C00",
                "zone_mo_colonized_vegetal_area_um2": "#9370DB",
            },
            "title": "Zones végétales"
        },

        "bacteries": {
            "metrics": [
                "zone_vegetal_colonised_area_um2",
                "zone_mo_colonized_area_um2",
                "zone_bacteria_free_area_um2",
                "zone_mo_colonized_vegetal_area_um2",
            ],
            "colors": {
                "zone_bacteria_free_area_um2": "#04BB04",
                "zone_mo_colonized_vegetal_area_um2": "#9370DB",
                "zone_vegetal_colonised_area_um2": "#00CED1",
                "zone_mo_colonized_area_um2": "#DDBF16",
            },
            "title": "Zones bactériennes"
        },

        "mo": {
            "metrics": [
                "zone_mo_pure_area_um2",
                "zone_mo_colonized_area_um2",
                "zone_vegetal_mo_pure_area_um2",
                "zone_mo_colonized_vegetal_area_um2",
            ],
            "colors": {
                "zone_mo_pure_area_um2": "#FF1493",
                "zone_mo_colonized_area_um2": "#FFD700",
                "zone_vegetal_mo_pure_area_um2": "#FF8C00",
                "zone_mo_colonized_vegetal_area_um2": "#9370DB",
            },
            "title": "Zones MO"
        }
    }

    if channel not in zone_configs:
        raise ValueError("channel doit être 'MO', 'Vegetal' ou 'bacteries'")

    config = zone_configs[channel]
    metrics = config["metrics"]
    color_map = config["colors"]

    if group_labels is None:
        group_labels = {g: g for g in df_dict_groups.keys()}

    groups = list(df_dict_groups.keys())

    fig, axes = plt.subplots(
        1,
        len(groups),
        figsize=figsize,
        sharey=True
    )

    if len(groups) == 1:
        axes = [axes]

    for i, grp in enumerate(groups):

        ax = axes[i]
        t_dict = df_dict_groups[grp]
        timepoints = sorted(t_dict.keys())

        means_data = []

        for tp in timepoints:

            df = t_dict[tp]
            means = {}

            for m in metrics:
                means[m] = df[m].mean() if m in df.columns else 0

            if normalize:
                total = sum(means.values())
                if total > 0:
                    means = {
                        k: v / total * 100
                        for k, v in means.items()
                    }

            means["Timepoint"] = tp
            means_data.append(means)

        df_means = pd.DataFrame(means_data).set_index("Timepoint")
        df_means = df_means[metrics]

        # Tracé des barres empilées
        df_means.plot(
            kind="bar",
            stacked=True,
            ax=ax,
            width=0.6,
            edgecolor="black",
            legend=False,
            color=[color_map[m] for m in metrics],
            alpha=0.9
        )

        max_val = df_means.values.max()

        # 1. ÉTIQUETTES DES VALEURS AU CENTRE DES SECTIONS
        for c in ax.containers:
            if normalize:
                labels = [
                    f"{v.get_height():.1f}%"
                    if v.get_height() > 4 else ""
                    for v in c
                ]
            else:
                labels = [
                    f"{v.get_height():.0f}"
                    if v.get_height() > max_val * 0.04 else ""
                    for v in c
                ]

            ax.bar_label(
                c,
                labels=labels,
                label_type="center",
                fontsize=9,
                color="white",
                fontweight="bold",
                path_effects=[
                    pe.withStroke(linewidth=2, foreground="black")
                ]
            )

        # 2. CALCUL ET AFFICHAGE DES EVOLUTIONS & TESTS STATISTIQUES (ENTRE LES BARRES)
        if (show_percentage_evolution or show_posthoc_pvalues) and len(timepoints) > 1:
            
            # On boucle sur chaque transition de temps (de t-1 à t)
            for t_idx in range(1, len(timepoints)):
                tp_prev = timepoints[t_idx - 1]
                tp_curr = timepoints[t_idx]

                df_prev_raw = t_dict[tp_prev]
                df_curr_raw = t_dict[tp_curr]

                # Position X au milieu des deux barres (les barres pandas sont à x = 0, 1, 2...)
                mid_x = t_idx - 0.5

                # On calcule l'évolution section par section (métrique par métrique)
                for m_idx, m in enumerate(metrics):
                    val_prev = df_means.loc[tp_prev, m]
                    val_curr = df_means.loc[tp_curr, m]

                    # Pour un barplot empilé, on doit trouver la hauteur cumulative (base + moitié de la section)
                    cum_bottom_prev = df_means.loc[tp_prev, metrics[:m_idx]].sum()
                    center_y_prev = cum_bottom_prev + (val_prev / 2)

                    cum_bottom_curr = df_means.loc[tp_curr, metrics[:m_idx]].sum()
                    center_y_curr = cum_bottom_curr + (val_curr / 2)

                    # Position Y moyenne entre les deux centres de sections correspondantes
                    mid_y = (center_y_prev + center_y_curr) / 2

                    annot_text = ""

                    # --- Calcul du pourcentage de variation ---
                    if show_percentage_evolution and val_prev > 0:
                        pct_change = ((val_curr - val_prev) / val_prev) * 100
                        sign = "+" if pct_change > 0 else ""
                        annot_text += f"{sign}{pct_change:.1f}%"

                    # --- Calcul du Test Statistique (Mann-Whitney U) ---
                    if show_posthoc_pvalues and m in df_prev_raw.columns and m in df_curr_raw.columns:
                        raw_data_prev = df_prev_raw[m].dropna()
                        raw_data_curr = df_curr_raw[m].dropna()

                        if len(raw_data_prev) > 0 and len(raw_data_curr) > 0:
                            try:
                                stat, p_val = stats.mannwhitneyu(
                                    raw_data_prev,
                                    raw_data_curr,
                                    alternative="two-sided"
                                )

                                # Correction de Bonferroni (nombre de transitions temporelles)
                                n_comparisons = max(1, len(timepoints) - 1)
                                p_val = min(p_val * n_comparisons, 1.0)

                                if p_val < 0.001:
                                    stars = "***"
                                elif p_val < 0.01:
                                    stars = "**"
                                elif p_val < 0.05:
                                    stars = "*"
                                else:
                                    stars = "ns"

                                if annot_text:
                                    annot_text += "\n"
                                annot_text += stars

                            except ValueError:
                                pass

                    # --- Affichage de l'annotation ---
                    # On n'affiche l'étiquette que s'il y a du texte et que la section existe un minimum
                    if annot_text and (val_prev > 0 or val_curr > 0):
                        ax.text(
                            mid_x,
                            mid_y,
                            annot_text,
                            fontsize=8,
                            color=color_map[m],  # Assorti à la couleur de la section
                            ha="center",
                            va="center",
                            fontweight="bold",
                            bbox=dict(
                                facecolor="white",
                                alpha=0.85,
                                edgecolor=color_map[m],
                                boxstyle="round,pad=0.2"
                            )
                        )

        ax.set_title(group_labels.get(grp, grp))
        ax.set_xlabel("Temps")
        ax.tick_params(axis="x", rotation=0)

        if i == 0:
            ax.set_ylabel(
                "Proportion (%)"
                if normalize
                else "Surface moyenne (µm²)"
            )

    # Gestion de la légende globale
    handles, labels = ax.get_legend_handles_labels()
    clean_labels = [
        l.replace("zone_", "")
         .replace("_area_um2", "")
         .replace("_", " ")
         .capitalize()
        for l in metrics
    ]

    fig.legend(
        handles,
        clean_labels,
        bbox_to_anchor=(1.15, 0.5),
        loc="center right",
        title="Zones"
    )

    plt.suptitle(config["title"], fontsize=14, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 0.92, 1])

    plt.show()
