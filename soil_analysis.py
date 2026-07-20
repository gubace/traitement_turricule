# soil_analysis.py
"""
Module d'analyse fonctionnelle pour images de sols en microscopie à fluorescence
Analyse par zones : végétal, MO pure, MO colonisée, minéral/pores
"""

import numpy as np
import cv2
from CZIImage import CZIImage
import time

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from skimage import measure
from skimage.morphology import remove_small_objects, remove_small_holes
from scipy.ndimage import gaussian_filter
from skimage.measure import shannon_entropy
from skimage.feature import graycomatrix, graycoprops
from skimage.filters import threshold_triangle, threshold_otsu
from scipy import stats

import glob
import os
import re
from tqdm import tqdm
from scipy.ndimage import labeled_comprehension, binary_dilation
from skimage.segmentation import clear_border


class SoilZoneAnalyzer:
    """
    Classe pour analyser les zones fonctionnelles dans une image de sol
    """
    
    def __init__(self, czi_image):
        """
        Paramètres:
        -----------
        czi_image : CZIImage
            Instance de CZIImage déjà chargée
        """
        self.img = czi_image
        self.zones = {}  # Stockera les masques de zones

        self.vegetal_mask = None
        self.bacteria_mask = None
        self.mo_mask = None

        self.blue_processed = None
        self.green_processed = None
        self.magenta_processed = None


        if self.img.blur_mask is None:
            self.img.detect_blur_regions()

    def _prepare_segmentation_data(self, deconvolve_blue=False, tophat_blue_radius=50, tophat_green_radius=100, tophat_magenta_radius=0, verbose=False):
        """
        Deconvolve le canal bleu si besoin
        applique tophat
        calcule les mask dark, blur, dust
        renvoie les canaux netoyés
        """
        
        self.img = self.img.deconvolve_one_canal(verbose=verbose) if deconvolve_blue else self.img

        if self.img.blur_mask is None:
            self.img.detect_blur_regions()
        if self.img.dust_mask is None:
            self.img.detect_dust_regions()

        # canaux bruts
        blue = self.img.get_channel('Blue')
        green = self.img.get_channel('Green')
        magenta = self.img.get_channel('Magenta')

        valid_pixels = ~( self.img.blur_mask | self.img.dust_mask)
        n_valid = int(np.sum(valid_pixels))


        # on applique le top-hat
        img_processed = self.img.apply_tophat(
            blue_radius=tophat_blue_radius, 
            green_radius=tophat_green_radius, 
            magenta_radius=tophat_magenta_radius,
            verbose=verbose
        )

        blue_processed = img_processed.get_channel('Blue')
        green_processed = img_processed.get_channel('Green')
        magenta_processed = img_processed.get_channel('Magenta')

        if verbose:
            print(f"  White top-hat appliqué : Bleu (r={tophat_blue_radius}), Vert (r={tophat_green_radius}), Magenta (r={tophat_magenta_radius})")

        self.blue_processed = blue_processed
        self.green_processed = green_processed
        self.magenta_processed = magenta_processed

        return {
            'blue': blue,
            'green': green,
            'magenta': magenta,
            'valid_pixels': valid_pixels,
            'n_valid': n_valid,
            'blue_processed': blue_processed,
            'green_processed': green_processed,
            'magenta_processed': magenta_processed,
        }

    def _compute_local_thresholds(
        self,
        blue_processed,
        green_processed,
        magenta_processed,
        valid_pixels,
        magenta_otsu_factor=1.0,
        blue_drop_fraction=0.625,
        green_simple_threshold=100.0,
        verbose=True,
    ):
        """Calcule les seuils numériques locaux pour les 3 canaux."""
        thresholds = {
            'blue_threshold': None,
            'green_threshold': None,
            'magenta_threshold': None,
        }

        if int(np.sum(valid_pixels)) == 0:
            return thresholds

        # Bleu: pic principal puis chute d'une fraction donnée (comme pour le vert)
        blue_valid = blue_processed[valid_pixels]
        blue_nonzero = blue_valid[blue_valid > 0]
        
        if len(blue_nonzero) > 0:
            bmin, bmax = blue_nonzero.min(), blue_nonzero.max()
            brange = bmax - bmin
            if brange > 0:
                hist_counts, bin_edges = np.histogram(blue_nonzero, bins=256, range=(bmin, bmax))
                hist_smooth = gaussian_filter(hist_counts.astype(np.float32), sigma=2)
                peak_idx = int(np.argmax(hist_smooth))
                peak_count = float(hist_smooth[peak_idx])

                blue_drop_fraction = float(np.clip(blue_drop_fraction, 0.0, 0.99))
                target_count = peak_count * (1.0 - blue_drop_fraction)

                threshold_idx = None
                for idx in range(peak_idx + 1, len(hist_smooth)):
                    if hist_smooth[idx] <= target_count:
                        threshold_idx = idx
                        break

                if threshold_idx is None:
                    right_hist = hist_smooth[peak_idx + 1:]
                    if len(right_hist) > 0:
                        threshold_idx = peak_idx + 1 + int(np.argmin(right_hist))
                    else:
                        threshold_idx = peak_idx

                threshold_blue = bin_edges[threshold_idx]
                thresholds['blue_threshold'] = float(threshold_blue)

                if verbose:
                    peak_value = bin_edges[peak_idx]
                    drop_pct = blue_drop_fraction * 100.0
                    print(f"  Pic principal bleu (sans zeros): {peak_value:.4f}")
                    print(f"  Seuil bleu (chute {drop_pct:.1f}%): {threshold_blue:.4f}")
        elif verbose:
            print("  Aucune valeur bleue > 0 après prétraitement: seuil bleu non défini")

        
        # Vert: seuillage simple à partir d'un paramètre
        thresholds['green_threshold'] = float(green_simple_threshold)
        if verbose:
            print(f"  Seuil vert (manuel): {thresholds['green_threshold']:.4f}")

        

        # Magenta: otsu adaptatif
        magenta_valid = magenta_processed[valid_pixels]
        if len(magenta_valid) > 0:
            if len(np.unique(magenta_valid)) > 1:
                threshold_magenta = threshold_otsu(magenta_valid) * magenta_otsu_factor
            else:
                threshold_magenta = magenta_valid[0] * magenta_otsu_factor
            thresholds['magenta_threshold'] = float(threshold_magenta)

        return thresholds

    def compute_channel_thresholds(
        self,
        magenta_otsu_factor=1.0,
        blue_drop_fraction=0.625,
        green_simple_threshold=100.0,
        tophat_blue_radius=25,
        tophat_green_radius=25,
        tophat_magenta_radius=0,
        deconvolve_blue=True,
        verbose=False,
    ):
        """Calcule et renvoie des seuils numériques réutilisables entre images/chunks."""

        if verbose:
            print("Calcul des seuils numériques pour les canaux Bleu, Vert, et Magenta...")
        

        prepared = self._prepare_segmentation_data(
            deconvolve_blue = deconvolve_blue,
            tophat_blue_radius=tophat_blue_radius,
            tophat_green_radius=tophat_green_radius,
            tophat_magenta_radius=tophat_magenta_radius,
            verbose=verbose,
        )

        # calcule les thresholds
        thresholds = self._compute_local_thresholds(
            blue_processed=prepared['blue_processed'],
            green_processed=prepared['green_processed'],
            magenta_processed=prepared['magenta_processed'],
            valid_pixels=prepared['valid_pixels'],
            magenta_otsu_factor=magenta_otsu_factor,
            blue_drop_fraction=blue_drop_fraction,
            green_simple_threshold=green_simple_threshold,
            verbose=verbose,
        )

        # cast au cas ou        
        thresholds['magenta_otsu_factor'] = float(magenta_otsu_factor)
        thresholds['blue_drop_fraction'] = float(blue_drop_fraction)
        thresholds['green_simple_threshold'] = float(green_simple_threshold)
        thresholds['tophat_blue_radius'] = int(tophat_blue_radius)
        thresholds['tophat_green_radius'] = int(tophat_green_radius)
        thresholds['tophat_magenta_radius'] = int(tophat_magenta_radius)
        thresholds['deconvolve_blue'] = bool(deconvolve_blue)
        thresholds['valid_pixel_count'] = int(prepared['n_valid'])

        return thresholds
    
    def segment_functional_zones(self,
                                magenta_otsu_factor=1.0,
                                blue_drop_fraction=0.625,
                                green_simple_threshold=100.0,
                                tophat_blue_radius=25,
                                tophat_green_radius=25,
                                tophat_magenta_radius=0,
                                deconvolve_blue=True,
                                min_object_size=20,
                                min_hole_size=5,
                                verbose=True,
                                benchmark = False,
                                precomputed_thresholds=None):
        """
        Segmente l'image en 10 zones fonctionnelles
        
        Paramètres:
        -----------
        magenta_otsu_factor : float
            Facteur d'ajustement pour le seuillage d'Otsu de la MO (défaut: 1.0)
        blue_drop_fraction : float
            Fraction de chute pour le seuil du canal bleu après top-hat (ex: 0.625 = 62.5% de chute à partir du pic principal).
        green_simple_threshold : float
            Seuil direct (manuel) pour le canal vert après top-hat.
            Défaut: 100.0
        tophat_blue_radius : int
            Rayon (en pixels) du disque structurant pour la transformée white top-hat canal bleu.
        tophat_green_radius : int
            Rayon (en pixels) du disque structurant pour la transformée white top-hat canal vert.
        tophat_magenta_radius : int
            Rayon (en pixels) du disque structurant pour la transformée white top-hat canal magenta.
        deconvolve_blue : bool
            Appliquer la déconvolution sur le canal bleu (défaut: True)
        min_object_size : int
            Taille minimale (en pixels) des objets à conserver dans les masques.
            Les objets plus petits sont considérés comme du bruit et filtrés.
            Défaut: 20 px
        verbose : bool
            Afficher les informations de traitement (défaut: True)
        precomputed_thresholds : dict ou None
            Dictionnaire de seuils pré-calculés pour les canaux bleu/vert/magenta.
            Si None, les seuils sont calculés localement (comportement historique).
        
        Returns:
        --------
        dict : Masques pour chaque type de zone
        """

        if precomputed_thresholds is not None:
            tophat_blue_radius = int(precomputed_thresholds.get('tophat_blue_radius', precomputed_thresholds.get('tophat_radius', tophat_blue_radius)))
            tophat_green_radius = int(precomputed_thresholds.get('tophat_green_radius', precomputed_thresholds.get('tophat_radius', tophat_green_radius)))
            tophat_magenta_radius = int(precomputed_thresholds.get('tophat_magenta_radius', tophat_magenta_radius))
            deconvolve_blue = bool(precomputed_thresholds.get('deconvolve_blue', deconvolve_blue))

        if benchmark:
            t0 = time.perf_counter()

        prepared = self._prepare_segmentation_data(
            deconvolve_blue=deconvolve_blue,
            tophat_blue_radius=tophat_blue_radius,
            tophat_green_radius=tophat_green_radius,
            tophat_magenta_radius=tophat_magenta_radius,
            verbose=verbose,
        )

        if benchmark:
            t1 = time.perf_counter()
            print(f"\t Préparation des données pour segmentation: {t1 - t0:.3f} s")

        blue = prepared['blue']
        green = prepared['green']
        magenta = prepared['magenta']
        valid_pixels = prepared['valid_pixels']
        blue_processed = prepared['blue_processed']
        green_processed = prepared['green_processed']
        magenta_processed = prepared['magenta_processed']

        #================================================
        # recuperer / calculer les seuils
        #================================================

        if precomputed_thresholds is None:

            if benchmark:
                t0 = time.perf_counter()


            thresholds = self._compute_local_thresholds(
                blue_processed=blue_processed,
                green_processed=green_processed,
                magenta_processed=magenta_processed,
                valid_pixels=valid_pixels,
                magenta_otsu_factor=magenta_otsu_factor,
                blue_drop_fraction=blue_drop_fraction,
                green_simple_threshold=green_simple_threshold,
                verbose=verbose,
            )
            if verbose :
                print(f" Seuils calculés localement pour la segmentation")
                print(f"    Bleu   : {thresholds['blue_threshold']}")
                print(f"    Vert   : {thresholds['green_threshold']}")
                print(f"    Magenta: {thresholds['magenta_threshold']}")

            if benchmark:
                t1 = time.perf_counter()
                print(f"\t _compute_local_thresholds: {t1 - t0:.3f} s")
        else:
            thresholds = {
                'blue_threshold': precomputed_thresholds.get('blue_threshold'),
                'green_threshold': precomputed_thresholds.get('green_threshold'),
                'magenta_threshold': precomputed_thresholds.get('magenta_threshold'),
            }


            missing_keys = [k for k, v in thresholds.items() if v is None]
            if missing_keys:
                raise Exception("Seuils pré-calculés manquants pour: " + ", ".join(missing_keys))

            if verbose:
                print("  Seuils pré-calculés utilisés pour la segmentation")
                print(f"    Bleu   : {thresholds['blue_threshold']}")
                print(f"    Vert   : {thresholds['green_threshold']}")
                print(f"    Magenta: {thresholds['magenta_threshold']}")


        #================================================
        # calculer les 3 masques principaux
        #================================================
        if benchmark:
            t0 = time.perf_counter() 

        # VÉGÉTAL (Bleu)
        threshold_blue = thresholds.get('blue_threshold')
        if threshold_blue is not None:
            vegetal_mask = (blue_processed > float(threshold_blue)) & valid_pixels
            if min_object_size > 0 and np.sum(vegetal_mask) > 0:
                vegetal_mask = remove_small_objects(vegetal_mask, max_size=min_object_size)
                vegetal_mask = remove_small_holes(vegetal_mask, max_size=min_hole_size)
                if verbose:
                    print(f"  Filtrage des objets et trous < {min_object_size} pixels (Végétal)")
            self.vegetal_mask = vegetal_mask
        else:
            self.vegetal_mask = np.zeros_like(blue, dtype=bool)

        # VERT (Bactéries)
        threshold_green = thresholds.get('green_threshold')
        if threshold_green is not None:
            bacteria_mask = (green_processed > float(threshold_green)) & valid_pixels
            if min_object_size > 0 and np.sum(bacteria_mask) > 0:
                bacteria_mask = remove_small_objects(bacteria_mask, max_size=min_object_size)
                bacteria_mask = remove_small_holes(bacteria_mask, max_size=min_hole_size)
                if verbose:
                    print(f"  Filtrage des objets et trous < {min_object_size} pixels (Bactéries)")
            self.bacteria_mask = bacteria_mask
        else:
            bacteria_mask = np.zeros_like(green, dtype=bool)
            self.bacteria_mask = bacteria_mask

        # ROSE (Matière Organique)
        threshold_magenta = thresholds.get('magenta_threshold')
        if threshold_magenta is not None:
            mo_mask = (magenta_processed > float(threshold_magenta)) & valid_pixels
            if min_object_size > 0 and np.sum(mo_mask) > 0:
                mo_mask = remove_small_objects(mo_mask, max_size=min_object_size)
                mo_mask = remove_small_holes(mo_mask, max_size=min_hole_size)
            if verbose:
                print(f"  Filtrage des objets et trous < {min_object_size} pixels (Mo)")
            self.mo_mask = mo_mask
        else:
            mo_mask = np.zeros_like(magenta, dtype=bool)
            self.mo_mask = mo_mask
        
        if benchmark:
            t1 = time.perf_counter()
            print(f"\t calculer les 3 masques principaux: {t1 - t0:.3f} s")

        #================================================
        #combiner les masques pour les zones plus fines
        #================================================


        # Utiliser des variables locales pour éviter les accès répétés
        vegetal_mask = self.vegetal_mask
        bacteria_mask = self.bacteria_mask
        
        # Pré-calculer les masques inversés pour réutilisation
        not_bacteria = ~bacteria_mask
        not_vegetal = ~vegetal_mask
        not_mo = ~mo_mask

        empty_space = not_bacteria & not_vegetal & not_mo & valid_pixels
        
        # si image "centre" on considère que les zones vides sont des pores
        if self.img.metadata['position'] == 'centre':

            seuil_taille_max_pore = int(0.08 * blue.size)
            
            vrai_fond = remove_small_objects(empty_space, max_size=seuil_taille_max_pore)
            

            mask_pores = empty_space & ~vrai_fond
            
        
        # si image "bord" ou "non classifié" on sépare le fond des pores avec les bords de l'image
        else :
            pores_internes = clear_border(empty_space)
            zones_bords = empty_space & ~pores_internes
            
            seuil_taille_max_pore = int(0.08 * blue.size)
            vrai_fond = remove_small_objects(zones_bords, max_size=seuil_taille_max_pore)
            
            pores_ouverts = zones_bords & ~vrai_fond
            mask_pores = pores_internes | pores_ouverts
            


        # Calculer toutes les zones en une seule passe
        zones = {
            # Zone 1 : MO colonisée avec végétal (Rose + Vert + Bleu)
            'mo_bacteria_vegetal': mo_mask & bacteria_mask & vegetal_mask,

            # Zone 2 : Végétal + MO sans bactéries (Bleu + Rose, sans Vert)
            'mo_vegetal_no_bacteria': vegetal_mask & mo_mask & not_bacteria,

            # Zone 3 : MO colonisée (Rose + Vert, sans végétal)
            'mo_bacteria_no_vegetal': mo_mask & bacteria_mask & not_vegetal,

            # Zone 4 : Végétal colonisé (Bleu + Vert, sans MO)
            'vegetal_bacteria_no_mo': vegetal_mask & bacteria_mask & not_mo,
            
            # Zone 5 : Végétal pur (Bleu seul, sans MO ni bactéries)
            'vegetal_only': vegetal_mask & not_bacteria & not_mo,
            
            # Zone 6 : MO pure (Rose seul, sans vert ni végétal)
            'mo_only': mo_mask & not_bacteria & not_vegetal,
            
            # Zone 7 : Bactéries "libres" (Vert sans MO ni végétal - rare)
            'bacteria_only': bacteria_mask & not_mo & not_vegetal,
            
            # Zone 8 : Fond (grandes zones vides/sombres sans signal - img.dark_mask)
            'background': vrai_fond,

            # Zone 9 : Zones flou
            'blur': self.img.blur_mask | self.img.dust_mask,
            
            # Zone 10 : Pores (petites micro-structures sombres - img.pores_mask)
            'pores': mask_pores,
        }

        #================================================
        #================================================
        
        if verbose:
            self._print_zone_statistics()

        self.zones = zones
        
        return zones
    
    def _print_zone_statistics(self):
        total_pixels = self.img.data.size / 3
        """Affiche les statistiques des zones"""
        print("\n" + "="*60)
        print("STATISTIQUES DES ZONES FONCTIONNELLES")
        print("="*60)

        print(f"Total pixels (3 canaux): {total_pixels:.0f}")
        mo_area = self.mo_mask.sum() / total_pixels * 100
        print(f"  MO totale (Rose): {mo_area:.2f}%")
        vegetal_area = self.vegetal_mask.sum() / total_pixels * 100
        print(f"  Végétal total (Bleu): {vegetal_area:.2f}%")
        bacteria_area = self.bacteria_mask.sum() / total_pixels * 100
        print(f"  Bactéries totales (Vert): {bacteria_area:.2f}%")

        print(" = = = = ")
        
        for zone_name, mask in self.zones.items():
            area_pct = (np.sum(mask) / total_pixels) * 100
            print(f"  {zone_name:20s}: {area_pct:6.2f}%")
    

    def plot_zones(self, mode='comparison', figsize=None, show_contours=True):
        """
        Méthode de visualisation intégrée à la classe
        
        Paramètres:
        -----------
        mode : str
            'separate' : Chaque zone sur un subplot
            'color_coded' : Toutes les zones sur une image avec code couleur
            'overlay' : Superposition sur l'image RGB originale
            'comparison' : Vue d'ensemble avec 4 panneaux
        figsize : tuple, optional
            Taille de la figure
        show_contours : bool
            Afficher les contours des zones (pour mode 'color_coded')
        """
        if not self.zones:
            print("Aucune zone détectée. Lancer segment_functional_zones() d'abord.")
            return
        
        if figsize is None:
            figsize = {
                'separate': (18, 12),
                'color_coded': (16, 12),
                'overlay': (16, 12),
                'comparison': (20, 6)
            }.get(mode, (16, 12))
        
        if mode == 'separate':
            plot_zones_separate(self, figsize=figsize)
        elif mode == 'color_coded':
            plot_zones_combined(self, mode='color_coded', show_contours=show_contours, figsize=figsize)
        elif mode == 'overlay':
            plot_zones_combined(self, mode='overlay', show_contours=show_contours, figsize=figsize)
        elif mode == 'comparison':
            plot_zones_comparison(self, figsize=figsize)
        else:
            print(f"Mode '{mode}' inconnu. Utiliser: 'separate', 'color_coded', 'overlay', ou 'comparison'")

# ===================================
# classe Analyse locale
# ===================================

class LocalZoneAnalyzer:
    """
    Analyse locale par fenêtres glissantes avec gestion du dark_mask
    """
    
    def __init__(self, soil_analyzer, tile_size_um=50):
        """
        Paramètres:
        -----------
        soil_analyzer : SoilZoneAnalyzer
            Analyseur avec zones déjà segmentées
        tile_size_um : float
            Taille des tuiles en micromètres (ex: 50 µm)
        """
        self.soil_analyzer = soil_analyzer
        self.img = soil_analyzer.img
        
        # Convertir la taille en pixels
        pixel_size = self.img.metadata.get('pixel_size', 0.512)  # µm/pixel
        self.tile_size_px = int(tile_size_um / pixel_size)
        
        # Dictionnaire pour stocker les résultats par tuile
        self.tile_metrics = []
        
        #print(f"Taille des tuiles : {tile_size_um} µm = {self.tile_size_px} pixels")
    
    def compute_tile_metrics(self, min_valid_ratio=0.33, max_pores_zones = 0.85, verbose=True):
        """
        Calcule les métriques pour chaque tuile valide
        """
        pores_border_size_um = 2  # µm, distance de dilatation pour les pores

        h, w = self.img.data.shape[1:]
        
        pixel_size = self.img.metadata.get('pixel_size', 0.512) # µm/pixel

        # binary_dilation requiert impérativement un entier pour 'iterations'
        iterations_pores_dilatation = int(np.round(pores_border_size_um / pixel_size))

        # canaux bruts :
        # blue = self.img.get_channel('Blue')
        # green = self.img.get_channel('Green')
        # magenta = self.img.get_channel('Magenta')
        
        # canaux pré-traités stockés dans l'analyzer global:
        blue = self.soil_analyzer.blue_processed
        green = self.soil_analyzer.green_processed
        magenta = self.soil_analyzer.magenta_processed
        
        blur_mask = self.img.blur_mask
        background_mask = self.soil_analyzer.zones['background']
        
        if self.soil_analyzer.vegetal_mask is None or self.soil_analyzer.bacteria_mask is None or self.soil_analyzer.mo_mask is None:
            #erreur si les masques ne sont pas calculés
            raise ValueError("Les masques de zones fonctionnelles ne sont pas calculés. Lancer segment_functional_zones() d'abord.")

        vegetal_mask_global = self.soil_analyzer.vegetal_mask
        bacteria_mask_global = self.soil_analyzer.bacteria_mask
        mo_mask_global = self.soil_analyzer.mo_mask
        pores_mask_global = self.soil_analyzer.zones['pores']
        
        if verbose:
            print("Pré-calcul de la dilatation des pores sur toute l'image...")
        pores_dilated_global = binary_dilation(pores_mask_global, iterations=iterations_pores_dilatation)

        tile_metrics = []
        n_tiles_x = w // self.tile_size_px
        n_tiles_y = h // self.tile_size_px
        total_tiles = n_tiles_x * n_tiles_y

        default_coloc_keys = (
            'pearson_green_magenta', 'pearson_green_blue', 'pearson_magenta_blue',
            'bacteria_mo_manders_m1', 'bacteria_mo_manders_m2',
            'bacteria_vegetal_manders_m1', 'bacteria_vegetal_manders_m2',
            'mo_vegetal_manders_m1', 'mo_vegetal_manders_m2',
            'green_magenta_ratio', 'green_blue_ratio', 'magenta_blue_ratio'
        )

        y_bounds = [
            (i * self.tile_size_px, min((i + 1) * self.tile_size_px, h))
            for i in range(n_tiles_y)
        ]
        x_bounds = [
            (j * self.tile_size_px, min((j + 1) * self.tile_size_px, w))
            for j in range(n_tiles_x)
        ]
        
        if verbose:
            print(f"Analyse de {n_tiles_x}×{n_tiles_y} = {total_tiles} tuiles potentielles...")
            
        # Extraction des informations du nom du fichier pour les métadonnées de sortie
        filename = self.img.filepath.name if self.img.filepath else "Unknown"
        
        # Exemple de nom commun: turricule_Eudri_T0_A2_16ST_PCR lame C20_photo1_ROI5VC-02_20x.czi
        # Extraction du timepoint (T0, T1, T2)
        timepoint = "Unknown"
        timepoint_match = re.search(r'_(T\d+)_', filename)
        if timepoint_match:
            timepoint = timepoint_match.group(1)
            
        # Extraction du bloc (A1, A2, etc.)
        bloc = "Unknown"
        bloc_match = re.search(r'_(A\d+|B\d+|C\d+)_', filename)
        if bloc_match:
            bloc = bloc_match.group(1)
            
        # Extraction de la lame (ex: "lame C20")
        lame = "Unknown"
        lame_match = re.search(r'(lame\s*[A-Za-z0-9_]+)', filename, re.IGNORECASE)
        if lame_match:
            lame = lame_match.group(1).strip()
            
        
        valid_tiles_count = 0
        
        for i in tqdm(range(n_tiles_y), desc="Lignes", disable=not verbose):
            y_start, y_end = y_bounds[i]
            for j in range(n_tiles_x):
                # Coordonnées de la tuile
                x_start, x_end = x_bounds[j]
                
                # Extraire la tuile
                tile_blue = blue[y_start:y_end, x_start:x_end]
                tile_green = green[y_start:y_end, x_start:x_end]
                tile_magenta = magenta[y_start:y_end, x_start:x_end]
                tile_blur = blur_mask[y_start:y_end, x_start:x_end]
                tile_background = background_mask[y_start:y_end, x_start:x_end]
                
                # Masque des pixels valides
                valid_mask = ~(tile_background | tile_blur)
                n_valid = np.count_nonzero(valid_mask)
                valid_ratio = (n_valid / valid_mask.size)

                tile_vegetal_mask = vegetal_mask_global[y_start:y_end, x_start:x_end]
                tile_bacteria_mask = bacteria_mask_global[y_start:y_end, x_start:x_end]
                tile_mo_mask = mo_mask_global[y_start:y_end, x_start:x_end]
                tile_pores_mask = pores_mask_global[y_start:y_end, x_start:x_end]
                
                # Filtrer les tuiles avec trop peu de pixels valides
                if valid_ratio < min_valid_ratio:
                    continue
                
                # Filtrer les tuiles composées majoritairement de pores
                if n_valid > 0:
                    pores_ratio = np.count_nonzero(tile_pores_mask & valid_mask) / n_valid
                    if pores_ratio > max_pores_zones:
                        continue

                valid_tiles_count += 1
                
                # Si pas de pixels valides, skip
                if n_valid == 0:
                    continue
                
                # === MÉTRIQUES D'INTENSITÉ ===
                metrics = {
                    'filename': filename,
                    'timepoint': timepoint,
                    'bloc': bloc,
                    'lame': lame,
                    'tile_id': f"{i}_{j}",
                    'x_center': (x_start + x_end) // 2,
                    'y_center': (y_start + y_end) // 2,
                    'valid_ratio': valid_ratio, # on garde 3 chiffres
                }

                blue_valid, green_valid, magenta_valid = self._compute_intensity_metrics(
                    metrics, valid_mask, n_valid, tile_blue, tile_green, tile_magenta,
                    tile_vegetal_mask, tile_bacteria_mask, tile_mo_mask
                )

                # === METRIQUES DE FRAGMENTATION ===
                self._compute_fragmentation_metrics(
                    metrics, tile_vegetal_mask, tile_bacteria_mask, tile_mo_mask,
                    tile_pores_mask, pixel_size
                )

                # === Interactions Pores - Signal ===
                self._compute_pores_interactions_metrics(
                    metrics, y_start, y_end, x_start, x_end, valid_mask,
                    pores_dilated_global, tile_pores_mask, tile_bacteria_mask,
                    tile_mo_mask, tile_vegetal_mask, tile_blue, tile_green, tile_magenta
                )

                # === HÉTÉROGÉNÉITÉ (Coefficient de Variation) ===
                self._compute_heterogeneity_metrics(
                    metrics, blue_valid, green_valid, magenta_valid
                )
                
                # === COLOCALISATION LOCALE ===
                self._compute_colocalization_metrics(
                    metrics, default_coloc_keys, green_valid, magenta_valid, blue_valid,
                    tile_bacteria_mask, tile_mo_mask, tile_vegetal_mask
                )

                # === METRIQUES DE TEXTURE ===
                self._compute_texture_metrics(
                    metrics, n_valid, tile_green, tile_magenta
                )

                # === COMPOSITION EN ZONES FONCTIONNELLES ===
                self._compute_composition_metrics(
                    metrics, valid_mask, n_valid, y_start, y_end, x_start, x_end, pixel_size
                )

                tile_metrics.append(metrics)
        
        self.tile_metrics = tile_metrics
        
        if verbose:
            print(f"✓ {valid_tiles_count} / {total_tiles} tuiles valides analysées")
            print(f"  ({valid_tiles_count/total_tiles*100:.1f}% de l'image couverte)")
        
        return tile_metrics

    def _compute_intensity_metrics(self, metrics, valid_mask, n_valid, tile_blue, tile_green, tile_magenta, tile_vegetal_mask, tile_bacteria_mask, tile_mo_mask):
        vegetal_valid_count = np.count_nonzero(tile_vegetal_mask & valid_mask)
        bacteria_valid_count = np.count_nonzero(tile_bacteria_mask & valid_mask)
        mo_valid_count = np.count_nonzero(tile_mo_mask & valid_mask)

        metrics['vegetal_pct'] = ((vegetal_valid_count / n_valid) * 100)
        metrics['bacteria_pct'] = ((bacteria_valid_count / n_valid) * 100)
        metrics['mo_pct'] = ((mo_valid_count / n_valid) * 100)

        metrics['vegetal_nbpx'] = vegetal_valid_count
        metrics['bacteria_nbpx'] = bacteria_valid_count
        metrics['mo_nbpx'] = mo_valid_count

        blue_valid = tile_blue[valid_mask]
        green_valid = tile_green[valid_mask]
        magenta_valid = tile_magenta[valid_mask]

        metrics['blue_total_intensity'] = int(np.sum(blue_valid))
        metrics['green_total_intensity'] = int(np.sum(green_valid))
        metrics['magenta_total_intensity'] = int(np.sum(magenta_valid))
        
        metrics['blue_mean'] = (np.mean(blue_valid))
        metrics['green_mean'] = (np.mean(green_valid))
        metrics['magenta_mean'] = (np.mean(magenta_valid))
        
        metrics['blue_median'] = np.median(blue_valid)
        metrics['green_median'] = np.median(green_valid)
        metrics['magenta_median'] = np.median(magenta_valid)

        return blue_valid, green_valid, magenta_valid

    def _compute_fragmentation_metrics(self, metrics, tile_vegetal_mask, tile_bacteria_mask, tile_mo_mask, tile_pores_mask, pixel_size):
        for component_name, tile_mask, n_pixels in [
            ('vegetal', tile_vegetal_mask, metrics['vegetal_nbpx']),
            ('bacteria', tile_bacteria_mask, metrics['bacteria_nbpx']),
            ('mo', tile_mo_mask, metrics['mo_nbpx'])
        ]:
            if n_pixels > 0:
                _, n_fragments = measure.label(tile_mask, connectivity=1, return_num=True)
                metrics[f'{component_name}_area_um2'] = n_pixels * pixel_size**2
                metrics[f'{component_name}_fragment_count'] = n_fragments
                metrics[f'{component_name}_fragment_mean_size'] = ((n_pixels / n_fragments) * pixel_size**2)
                
            else:
                metrics[f'{component_name}_area_um2'] = 0
                metrics[f'{component_name}_fragment_count'] = 0
                metrics[f'{component_name}_fragment_mean_size'] = 0

        pores_valid_count = np.count_nonzero(tile_pores_mask)
        if pores_valid_count > 0:
            _, n_pores = measure.label(tile_pores_mask, connectivity=1, return_num=True)
            metrics['pores_count'] = n_pores
            metrics['pores_mean_size'] = (pores_valid_count / n_pores) * pixel_size**2
        else:
            metrics['pores_count'] = 0
            metrics['pores_mean_size'] = 0

    def _compute_pores_interactions_metrics(self, metrics, y_start, y_end, x_start, x_end, valid_mask, pores_dilated_global, tile_pores_mask, tile_bacteria_mask, tile_mo_mask, tile_vegetal_mask, tile_blue, tile_green, tile_magenta):
        pores_dilated = pores_dilated_global[y_start:y_end, x_start:x_end]
        pore_border_mask = pores_dilated & (~tile_pores_mask) & valid_mask
        pore_border_pixels = np.count_nonzero(pore_border_mask)
        
        metrics['bacteria_near_pore_pct'] = (np.count_nonzero(pore_border_mask & tile_bacteria_mask) / pore_border_pixels * 100) if pore_border_pixels > 0 else 0
        metrics['mo_near_pore_pct'] = (np.count_nonzero(pore_border_mask & tile_mo_mask) / pore_border_pixels * 100) if pore_border_pixels > 0 else 0
        metrics['vegetal_near_pore_pct'] = (np.count_nonzero(pore_border_mask & tile_vegetal_mask) / pore_border_pixels * 100) if pore_border_pixels > 0 else 0

        if pore_border_pixels > 0:
            metrics['blue_mean_near_pore'] = np.mean(tile_blue[pore_border_mask])
            metrics['green_mean_near_pore'] = np.mean(tile_green[pore_border_mask])
            metrics['magenta_mean_near_pore'] = np.mean(tile_magenta[pore_border_mask])
        else:
            metrics['blue_mean_near_pore'] = 0
            metrics['green_mean_near_pore'] = 0
            metrics['magenta_mean_near_pore'] = 0

    def _compute_heterogeneity_metrics(self, metrics, blue_valid, green_valid, magenta_valid):
        for channel_name, valid_values, mean_val in [
            ('blue', blue_valid, metrics['blue_mean']), 
            ('green', green_valid, metrics['green_mean']), 
            ('magenta', magenta_valid, metrics['magenta_mean'])
        ]:
            if len(valid_values) > 1 and mean_val > 0:
                metrics[f'{channel_name}_cv'] = np.std(valid_values) / mean_val
            else:
                metrics[f'{channel_name}_cv'] = 0

    def _compute_colocalization_metrics(self, metrics, default_coloc_keys, green_valid, magenta_valid, blue_valid, tile_bacteria_mask, tile_mo_mask, tile_vegetal_mask):
        if len(green_valid) > 10:
            metrics['pearson_green_magenta'] = self._calculate_pearson(green_valid, magenta_valid)
            metrics['pearson_green_blue'] = self._calculate_pearson(green_valid, blue_valid)
            metrics['pearson_magenta_blue'] = self._calculate_pearson(magenta_valid, blue_valid)
            
            bacteria_count = np.count_nonzero(tile_bacteria_mask)
            mo_count = np.count_nonzero(tile_mo_mask)
            vegetal_count = np.count_nonzero(tile_vegetal_mask)
            
            bacteria_mo_overlap = np.count_nonzero(tile_bacteria_mask & tile_mo_mask)
            metrics['bacteria_mo_manders_m1'] = bacteria_mo_overlap / bacteria_count if bacteria_count > 0 else 0
            metrics['bacteria_mo_manders_m2'] = bacteria_mo_overlap / mo_count if mo_count > 0 else 0

            bacteria_vegetal_overlap = np.count_nonzero(tile_bacteria_mask & tile_vegetal_mask)
            metrics['bacteria_vegetal_manders_m1'] = bacteria_vegetal_overlap / bacteria_count if bacteria_count > 0 else 0
            metrics['bacteria_vegetal_manders_m2'] = bacteria_vegetal_overlap / vegetal_count if vegetal_count > 0 else 0

            mo_vegetal_overlap = np.count_nonzero(tile_mo_mask & tile_vegetal_mask)
            metrics['mo_vegetal_manders_m1'] = mo_vegetal_overlap / mo_count if mo_count > 0 else 0
            metrics['mo_vegetal_manders_m2'] = mo_vegetal_overlap / vegetal_count if vegetal_count > 0 else 0
            
            magenta_sum = np.sum(magenta_valid)
            green_sum = np.sum(green_valid)
            blue_sum = np.sum(blue_valid)
            metrics['green_magenta_ratio'] = green_sum / magenta_sum if magenta_sum > 0 else 0
            metrics['green_blue_ratio'] = green_sum / blue_sum if blue_sum > 0 else 0
            metrics['magenta_blue_ratio'] = magenta_sum / blue_sum if blue_sum > 0 else 0
        else:
            for key in default_coloc_keys:
                metrics[key] = 0

    def _compute_texture_metrics(self, metrics, n_valid, tile_green, tile_magenta):
        if n_valid > 100:
            green_norm = cv2.normalize(tile_green, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            magenta_norm = cv2.normalize(tile_magenta, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            
            glcm_green = graycomatrix(green_norm, distances=[1], angles=[0], levels=256, symmetric=True, normed=True)
            metrics['haralick_homogeneity_green'] = graycoprops(glcm_green, prop='homogeneity')[0, 0]
            metrics['haralick_contrast_green'] = graycoprops(glcm_green, prop='contrast')[0, 0]
            metrics['haralick_energy_green'] = graycoprops(glcm_green, prop='energy')[0, 0]
            
            glcm_magenta = graycomatrix(magenta_norm, distances=[1], angles=[0], levels=256, symmetric=True, normed=True)
            metrics['haralick_homogeneity_magenta'] = graycoprops(glcm_magenta, prop='homogeneity')[0, 0]
            metrics['haralick_contrast_magenta'] = graycoprops(glcm_magenta, prop='contrast')[0, 0]
            metrics['haralick_energy_magenta'] = graycoprops(glcm_magenta, prop='energy')[0, 0]
        else:
            metrics['haralick_homogeneity_green'] = 0
            metrics['haralick_contrast_green'] = 0
            metrics['haralick_energy_green'] = 0
            metrics['haralick_homogeneity_magenta'] = 0
            metrics['haralick_contrast_magenta'] = 0
            metrics['haralick_energy_magenta'] = 0

    def _compute_composition_metrics(self, metrics, valid_mask, n_valid, y_start, y_end, x_start, x_end, pixel_size):
        pixel_area_um2 = pixel_size * pixel_size
        for zone_name, zone_mask in self.soil_analyzer.zones.items():
            if zone_name in ['background','blur']:
                continue
            tile_zone = zone_mask[y_start:y_end, x_start:x_end]
            zone_count = np.count_nonzero(tile_zone & valid_mask)
            metrics[f'zone_{zone_name}_pct'] = (zone_count / n_valid) * 100
            metrics[f'zone_{zone_name}_area_um2'] = zone_count * pixel_area_um2

        metrics['total_bacteria_on_vegetal_pct'] = metrics.get('zone_mo_bacteria_vegetal_pct', 0) + metrics.get('zone_vegetal_bacteria_no_mo_pct', 0)
        metrics['total_bacteria_on_vegetal_area_um2'] = metrics.get('zone_mo_bacteria_vegetal_area_um2', 0) + metrics.get('zone_vegetal_bacteria_no_mo_area_um2', 0)

        metrics['total_bacteria_on_mo_pct'] = metrics.get('zone_mo_bacteria_vegetal_pct', 0) + metrics.get('zone_mo_bacteria_no_vegetal_pct', 0)
        metrics['total_bacteria_on_mo_area_um2'] = metrics.get('zone_mo_bacteria_vegetal_area_um2', 0) + metrics.get('zone_mo_bacteria_no_vegetal_area_um2', 0)

        metrics['vegetal_non_colonized_pct'] = metrics.get('zone_vegetal_only_pct', 0) + metrics.get('zone_mo_vegetal_no_bacteria_pct', 0)
        metrics['vegetal_non_colonized_area_um2'] = metrics.get('zone_vegetal_only_area_um2', 0) + metrics.get('zone_mo_vegetal_no_bacteria_area_um2', 0)

        metrics['mo_non_colonized_pct'] = metrics.get('zone_mo_only_pct', 0) + metrics.get('zone_mo_vegetal_no_bacteria_pct', 0)
        metrics['mo_non_colonized_area_um2'] = metrics.get('zone_mo_only_area_um2', 0) + metrics.get('zone_mo_vegetal_no_bacteria_area_um2', 0)

        metrics['valid_area_um2'] = n_valid * pixel_area_um2 #surface de la tuile valide

    def _calculate_pearson(self, channel1, channel2):
        """Calcule le coefficient de Pearson entre deux canaux"""
        if len(channel1) < 2 or len(channel2) < 2:
            return 0

        try:
            c1 = np.asarray(channel1, dtype=np.float64)
            c2 = np.asarray(channel2, dtype=np.float64)

            if c1.shape != c2.shape:
                n = min(c1.size, c2.size)
                if n < 2:
                    return 0
                c1 = c1[:n]
                c2 = c2[:n]

            # Eviter les warnings numpy: corrcoef est indefini si ecart-type nul.
            eps = 1e-12
            std1 = float(np.std(c1))
            std2 = float(np.std(c2))
            if (not np.isfinite(std1)) or (not np.isfinite(std2)):
                return 0
            if std1 <= eps or std2 <= eps:
                return 0

            corr = float(np.corrcoef(c1, c2)[0, 1])
            if not np.isfinite(corr):
                return 0

            return float(np.clip(corr, -1.0, 1.0))
        except Exception:
            return 0
    
    def calculate_entropy_from_pixels(self, pixels, bins=256):
        if len(pixels) == 0:
            return 0
        hist, _ = np.histogram(pixels, bins=bins, range=(pixels.min(), pixels.max()))
        hist = hist[hist > 0] / hist.sum()
        return -np.sum(hist * np.log2(hist))

    
    def export_to_dataframe(self):
        """Exporte les résultats en DataFrame pandas"""
        import pandas as pd
        return pd.DataFrame(self.tile_metrics)
    
    def plot_heatmap(self, metric='green_mean', cmap='viridis', figsize=(14, 10)):
        """
        Affiche une carte de chaleur d'une métrique
        
        Paramètres:
        -----------
        metric : str
            Nom de la métrique à afficher (ex: 'green_mean', 'pearson_green_magenta')
        cmap : str
            Colormap matplotlib
        """
        if not self.tile_metrics:
            print("Aucune métrique calculée. Lancer compute_tile_metrics() d'abord.")
            return
        
        h, w = self.img.data.shape[1:]
        n_tiles_x = w // self.tile_size_px
        n_tiles_y = h // self.tile_size_px
        
        # Créer une grille 2D avec NaN pour les tuiles invalides
        heatmap = np.full((n_tiles_y, n_tiles_x), np.nan)
        
        for tile in self.tile_metrics:
            i, j = map(int, tile['tile_id'].split('_'))
            heatmap[i, j] = tile[metric]
        
        # Affichage
        fig, ax = plt.subplots(figsize=figsize)
        
        im = ax.imshow(heatmap, cmap=cmap, interpolation='nearest', aspect='auto')
        
        # Colorbar
        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label(metric, rotation=270, labelpad=20, fontsize=12)
        
        # Titre
        ax.set_title(f'Carte de chaleur : {metric}', fontsize=14, fontweight='bold')
        ax.set_xlabel('Position X (tuiles)', fontsize=11)
        ax.set_ylabel('Position Y (tuiles)', fontsize=11)
        
        plt.tight_layout()
        plt.show()
    
    def plot_multiple_heatmaps(self, metrics=None, figsize=(20, 12)):
        """
        Affiche plusieurs cartes de chaleur côte à côte
        
        Paramètres:
        -----------
        metrics : list of str
            Liste des métriques à afficher
            Par défaut : ['green_mean', 'magenta_mean', 'pearson_green_magenta', 'green_cv']
        """
        if metrics is None:
            metrics = ['green_mean', 'magenta_mean', 'pearson_green_magenta', 'green_cv']
        
        if not self.tile_metrics:
            print("Aucune métrique calculée. Lancer compute_tile_metrics() d'abord.")
            return
        
        h, w = self.img.data.shape[1:]
        n_tiles_x = w // self.tile_size_px
        n_tiles_y = h // self.tile_size_px
        
        n_metrics = len(metrics)
        fig, axes = plt.subplots(2, (n_metrics + 1) // 2, figsize=figsize)
        axes = axes.flatten()
        
        for idx, metric in enumerate(metrics):
            # Créer la heatmap
            heatmap = np.full((n_tiles_y, n_tiles_x), np.nan)
            
            for tile in self.tile_metrics:
                i, j = map(int, tile['tile_id'].split('_'))
                heatmap[i, j] = tile.get(metric, np.nan)
            
            # Afficher
            im = axes[idx].imshow(heatmap, cmap='viridis', interpolation='nearest', aspect='auto')
            axes[idx].set_title(metric, fontsize=11, fontweight='bold')
            axes[idx].axis('off')
            
            # Colorbar
            plt.colorbar(im, ax=axes[idx], fraction=0.046, pad=0.04)
        
        # Cacher les axes non utilisés
        for idx in range(n_metrics, len(axes)):
            axes[idx].axis('off')
        
        plt.suptitle('Analyse locale par tuiles', fontsize=16, fontweight='bold', y=0.98)
        plt.tight_layout()
        plt.show()

# ============================================================================
# FONCTIONS DE VISUALISATION DES ZONES
# ============================================================================

def plot_zones_separate(analyzer, figsize=(18, 12)):
    """
    Affiche chaque zone sur un subplot séparé
    
    Paramètres:
    -----------
    analyzer : SoilZoneAnalyzer
        Instance avec les zones déjà calculées
    figsize : tuple
        Taille de la figure
    """
    if not analyzer.zones:
        print("Aucune zone détectée. Lancer segment_functional_zones() d'abord.")
        return
    
    # Configuration des couleurs et noms (10 zones)
    zone_config = {
        'mo_bacteria_vegetal': ('Violet', 'Purples', 'MO colonisée avec végétal (MO+Bact+Vég)'),
        'mo_vegetal_no_bacteria': ('Orange', 'Oranges', 'Végétal + MO (sans bactéries)'),
        'mo_bacteria_no_vegetal': ('Jaune', 'YlOrRd', 'MO colonisée (MO + Bactéries)'),
        'vegetal_bacteria_no_mo': ('Cyan', 'BuGn', 'Végétal colonisé (Vég + Bactéries)'),
        'vegetal_only': ('Bleu', 'Blues', 'Végétal pur (sans colonisation)'),
        'mo_only': ('Rose', 'RdPu', 'MO pure (sans bactéries)'),
        'bacteria_only': ('Vert', 'Greens', 'Bactéries libres'),
        'background': ('Noir', 'gray', 'Fond (zones vides)'),
        'blur': ('Gris', 'Greys', 'Zones floues'),
        'pores': ('Rouge', 'Reds', 'Pores (micro-structures)')
    }
    
    # Créer la grille de subplots (4x3 pour 10 zones)
    fig, axes = plt.subplots(4, 3, figsize=figsize)
    axes = axes.flatten()
    
    total_pixels = list(analyzer.zones.values())[0].size
    
    for idx, (zone_name, (color_name, cmap, description)) in enumerate(zone_config.items()):
        if zone_name not in analyzer.zones:
            continue
            
        mask = analyzer.zones[zone_name]
        coverage = (np.sum(mask) / total_pixels) * 100
        
        # Afficher le masque
        axes[idx].imshow(mask, cmap=cmap, interpolation='nearest')
        axes[idx].set_title(f'{description}\n({coverage:.2f}% de l\'image)', 
                           fontsize=11, fontweight='bold')
        axes[idx].axis('off')
    
    plt.suptitle('Segmentation en zones fonctionnelles', 
                fontsize=16, fontweight='bold', y=0.98)
    plt.tight_layout()
    plt.show()


def plot_zones_combined(analyzer, mode='color_coded', show_contours=True, figsize=(16, 12)):
    """
    Affiche toutes les zones sur une seule image
    
    Paramètres:
    -----------
    analyzer : SoilZoneAnalyzer
        Instance avec les zones déjà calculées
    mode : str
        'color_coded' : Chaque zone a une couleur différente (carte catégorielle)
        'overlay' : Superposition semi-transparente sur l'image RGB originale
    show_contours : bool
        Si True, affiche les contours des zones
    figsize : tuple
        Taille de la figure
    """
    if not analyzer.zones:
        print("Aucune zone détectée. Lancer segment_functional_zones() d'abord.")
        return
    
    h, w = list(analyzer.zones.values())[0].shape
    
    if mode == 'color_coded':
        # Créer une image avec un code couleur par zone
        zone_map = np.zeros((h, w), dtype=np.uint8)
        
        # Attribution des valeurs (ordre de priorité - du moins au plus spécifique)
        zone_map[analyzer.zones['background']] = 1     # Fond (zones vides)
        zone_map[analyzer.zones['blur']] = 2           # Zones floues (gris)
        zone_map[analyzer.zones['pores']] = 3          # Pores (micro-structures)
        zone_map[analyzer.zones['bacteria_only']] = 4  # Bactéries libres (vert)
        zone_map[analyzer.zones['mo_only']] = 5        # MO pure (rose)
        zone_map[analyzer.zones['vegetal_only']] = 6   # Végétal pur (bleu)
        zone_map[analyzer.zones['mo_bacteria_no_vegetal']] = 7   # MO colonisée (jaune)
        zone_map[analyzer.zones['vegetal_bacteria_no_mo']] = 8  # Végétal colonisé (cyan/turquoise)
        zone_map[analyzer.zones['mo_vegetal_no_bacteria']] = 9  # Végétal + MO (orange)
        zone_map[analyzer.zones['mo_bacteria_vegetal']] = 10  # MO+Bact+Vég (violet)
        
        # Définir les couleurs (11 couleurs pour indices 0-10)
        colors = [
            '#000000',  # 0: Pas de zone
            '#2C2C2C',  # 1: Fond (zones vides/sans signal)
            '#808080',  # 2: Zones floues (gris)
            '#8B0000',  # 3: Pores (micro-structures sombres)
            '#00FF00',  # 4: Bactéries libres (vert vif)
            '#FF1493',  # 5: MO pure (rose vif)
            '#0000FF',  # 6: Végétal pur (bleu)
            '#FFD700',  # 7: MO colonisée (jaune/or)
            '#00CED1',  # 8: Végétal colonisé (turquoise/cyan)
            '#FF8C00',  # 9: Végétal + MO (orange)
            '#9370DB',  # 10: MO colonisée avec végétal (violet)
        ]
        cmap = ListedColormap(colors)
        
        fig, ax = plt.subplots(figsize=figsize)
        im = ax.imshow(zone_map, cmap=cmap, interpolation='nearest', vmin=0, vmax=10)
        
        # Créer la légende (ordre logique)
        from matplotlib.patches import Patch
        '''legend_elements = [
            Patch(facecolor=colors[10], label='MO colonisée + Végétal (MO+Bact+Vég)'),
            Patch(facecolor=colors[9], label='Végétal + MO (sans bactéries)'),
            Patch(facecolor=colors[7], label='MO colonisée (MO + Bactéries)'),
            Patch(facecolor=colors[8], label='Végétal colonisé (Vég + Bactéries)'),
            Patch(facecolor=colors[6], label='Végétal pur'),
            Patch(facecolor=colors[5], label='MO pure'),
            Patch(facecolor=colors[4], label='Bactéries libres'),
            Patch(facecolor=colors[3], label='Pores (micro-structures)'),
            Patch(facecolor=colors[2], label='Zones floues'),
            Patch(facecolor=colors[1], label='Fond (zones vides)')
        ]
        ax.legend(handles=legend_elements, loc='upper right', 
                 fontsize=10, framealpha=0.9)'''
        
        # Afficher les contours
        if show_contours:
            for zone_name, mask in analyzer.zones.items():
                if np.sum(mask) > 100:  # Ignorer les très petites zones
                    contours = measure.find_contours(mask.astype(float), 0.5)
                    for contour in contours:
                        if len(contour) > 20:
                            ax.plot(contour[:, 1], contour[:, 0], 
                                   linewidth=0.8, color='white', alpha=0.5)
        
        ax.set_title('Carte des zones fonctionnelles', 
                    fontsize=14, fontweight='bold')
        ax.axis('off')
        
    elif mode == 'overlay':
        # Superposer les zones sur l'image RGB originale
        fig, axes = plt.subplots(1, 2, figsize=figsize)
        
        # Image RGB originale
        rgb_image = np.zeros((h, w, 3), dtype=np.float32)
        for i in range(3):
            channel = analyzer.img.data[i]
            vmin = np.percentile(channel, 5)
            vmax = np.percentile(channel, 99.99)
            normalized = np.clip((channel - vmin) / (vmax - vmin), 0, 1)
            
            if i == 0:  # Bleu
                rgb_image[:, :, 2] = normalized
            elif i == 1:  # Vert
                rgb_image[:, :, 1] = normalized
            else:  # Magenta -> Rose
                rgb_image[:, :, 0] += normalized
                rgb_image[:, :, 2] += normalized
        
        rgb_image = np.clip(rgb_image, 0, 1)
        
        # Afficher l'image originale
        axes[0].imshow(rgb_image)
        axes[0].set_title('Image originale RGB', fontsize=12, fontweight='bold')
        axes[0].axis('off')
        
        # Image avec overlay des zones
        overlay = rgb_image.copy()
        
        # Ajouter des overlays semi-transparents colorés
        alpha = 0.4
        
        # MO+Bact+Vég en violet
        violet_overlay = np.zeros((h, w, 3))
        violet_overlay[analyzer.zones['mo_bacteria_vegetal'], 0] = 0.58   # R
        violet_overlay[analyzer.zones['mo_bacteria_vegetal'], 1] = 0.44  # G
        violet_overlay[analyzer.zones['mo_bacteria_vegetal'], 2] = 0.86   # B
        overlay = overlay * (1 - alpha * analyzer.zones['mo_bacteria_vegetal'][:,:,np.newaxis]) + \
                  violet_overlay * alpha
        
        # Végétal + MO (sans bactéries) en orange
        orange_overlay = np.zeros((h, w, 3))
        orange_overlay[analyzer.zones['mo_vegetal_no_bacteria'], 0] = 1.0  # R 
        orange_overlay[analyzer.zones['mo_vegetal_no_bacteria'], 1] = 0.55  # G 
        orange_overlay[analyzer.zones['mo_vegetal_no_bacteria'], 2] = 0.0  # B 
        overlay = overlay * (1 - alpha * analyzer.zones['mo_vegetal_no_bacteria'][:,:,np.newaxis]) + \
                  orange_overlay * alpha
        
        # MO colonisée en jaune
        yellow_overlay = np.zeros((h, w, 3))
        yellow_overlay[analyzer.zones['mo_bacteria_no_vegetal'], 0] = 1  # R
        yellow_overlay[analyzer.zones['mo_bacteria_no_vegetal'], 1] = 1  # G
        overlay = overlay * (1 - alpha * analyzer.zones['mo_bacteria_no_vegetal'][:,:,np.newaxis]) + \
                  yellow_overlay * alpha
        
        # Végétal colonisé en turquoise
        cyan_overlay = np.zeros((h, w, 3))
        cyan_overlay[analyzer.zones['vegetal_bacteria_no_mo'], 1] = 0.8  # G
        cyan_overlay[analyzer.zones['vegetal_bacteria_no_mo'], 2] = 1.0  # B
        overlay = overlay * (1 - alpha * analyzer.zones['vegetal_bacteria_no_mo'][:,:,np.newaxis]) + \
                  cyan_overlay * alpha
        
        # Végétal pur en bleu
        blue_overlay = np.zeros((h, w, 3))
        blue_overlay[analyzer.zones['vegetal_only'], 2] = 1
        overlay = overlay * (1 - alpha * analyzer.zones['vegetal_only'][:,:,np.newaxis]) + \
                  blue_overlay * alpha
        
        # MO pure en rose
        pink_overlay = np.zeros((h, w, 3))
        pink_overlay[analyzer.zones['mo_only'], 0] = 1  # R
        pink_overlay[analyzer.zones['mo_only'], 2] = 0.8  # B
        overlay = overlay * (1 - alpha * analyzer.zones['mo_only'][:,:,np.newaxis]) + \
                  pink_overlay * alpha
        
        overlay = np.clip(overlay, 0, 1)
        axes[1].imshow(overlay)
        axes[1].set_title('Zones superposées (semi-transparent)', 
                         fontsize=12, fontweight='bold')
        axes[1].axis('off')
        
        # Légende
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor='mediumpurple', alpha=0.5, label='MO colonisée + Végétal'),
            Patch(facecolor='orange', alpha=0.5, label='Végétal + MO'),
            Patch(facecolor='yellow', alpha=0.5, label='MO colonisée'),
            Patch(facecolor='cyan', alpha=0.5, label='Végétal colonisé'),
            Patch(facecolor='blue', alpha=0.5, label='Végétal pur'),
            Patch(facecolor='pink', alpha=0.5, label='MO pure')
        ]
        axes[1].legend(handles=legend_elements, loc='upper right', 
                      fontsize=10, framealpha=0.9)
    
    plt.tight_layout()
    plt.show()


def plot_zones_comparison(analyzer, figsize=(20, 6)):
    """
    Affiche 4 vues côte à côte pour comparaison rapide
    1. Image RGB originale
    2. Carte des zones colorées
    3. Masques combinés
    4. Statistiques en barres
    
    Paramètres:
    -----------
    analyzer : SoilZoneAnalyzer
        Instance avec les zones déjà calculées
    figsize : tuple
        Taille de la figure
    """
    if not analyzer.zones:
        print("Aucune zone détectée. Lancer segment_functional_zones() d'abord.")
        return
    
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 0.8])
    
    h, w = list(analyzer.zones.values())[0].shape
    
    # 1. Image RGB originale
    ax1 = fig.add_subplot(gs[0])
    rgb_image = np.zeros((h, w, 3), dtype=np.float32)
    for i in range(3):
        channel = analyzer.img.data[i]
        vmin = np.percentile(channel, 5)
        vmax = np.percentile(channel, 99.99)
        normalized = np.clip((channel - vmin) / (vmax - vmin), 0, 1)
        
        if i == 0:  # Bleu
            rgb_image[:, :, 2] = normalized
        elif i == 1:  # Vert
            rgb_image[:, :, 1] = normalized
        else:  # Magenta
            rgb_image[:, :, 0] += normalized
            rgb_image[:, :, 2] += normalized
    
    rgb_image = np.clip(rgb_image, 0, 1)
    ax1.imshow(rgb_image)
    ax1.set_title('Image originale', fontsize=12, fontweight='bold')
    ax1.axis('off')
    
    # 2. Carte des zones
    ax2 = fig.add_subplot(gs[1])
    zone_map = np.zeros((h, w), dtype=np.uint8)
    zone_map[analyzer.zones['background']] = 1
    zone_map[analyzer.zones['mo_only']] = 2
    zone_map[analyzer.zones['vegetal_only']] = 3
    zone_map[analyzer.zones['mo_bacteria_no_vegetal']] = 4
    zone_map[analyzer.zones['vegetal_bacteria_no_mo']] = 5
    zone_map[analyzer.zones['mo_vegetal_no_bacteria']] = 6
    zone_map[analyzer.zones['mo_bacteria_vegetal']] = 7
    
    colors = ['#000000', '#404040', '#FF1493', '#0000FF', '#FFD700', '#00CED1', '#FF8C00', '#9370DB']
    cmap = ListedColormap(colors)
    ax2.imshow(zone_map, cmap=cmap, interpolation='nearest', vmin=0, vmax=7)
    ax2.set_title('Zones fonctionnelles', fontsize=12, fontweight='bold')
    ax2.axis('off')
    
    # 3. Masques combinés (zones principales)
    ax3 = fig.add_subplot(gs[2])
    mask_rgb = np.zeros((h, w, 3), dtype=np.float32)
    mask_rgb[analyzer.zones['vegetal_only'], 2] = 1  # Bleu
    mask_rgb[analyzer.zones['vegetal_bacteria_no_mo'], 1] = 0.8  # Cyan
    mask_rgb[analyzer.zones['vegetal_bacteria_no_mo'], 2] = 1.0
    mask_rgb[analyzer.zones['mo_bacteria_no_vegetal'], 0] = 1  # Jaune
    mask_rgb[analyzer.zones['mo_bacteria_no_vegetal'], 1] = 1
    mask_rgb[analyzer.zones['mo_vegetal_no_bacteria'], 0] = 1.0  # Orange
    mask_rgb[analyzer.zones['mo_vegetal_no_bacteria'], 1] = 0.55
    mask_rgb[analyzer.zones['mo_vegetal_no_bacteria'], 2] = 0.0
    mask_rgb[analyzer.zones['mo_bacteria_vegetal'], 0] = 0.58  # Violet/Mauve
    mask_rgb[analyzer.zones['mo_bacteria_vegetal'], 1] = 0.44
    mask_rgb[analyzer.zones['mo_bacteria_vegetal'], 2] = 0.86
    mask_rgb[analyzer.zones['mo_only'], 0] = 1  # Rose
    ax3.imshow(mask_rgb)
    ax3.set_title('Masques superposés', fontsize=12, fontweight='bold')
    ax3.axis('off')
    
    # 4. Statistiques en barres
    ax4 = fig.add_subplot(gs[3])
    total_pixels = h * w
    
    zone_names = ['MO+Bact+Vég', 'Vég+MO', 'MO colonisée', 'Vég colonisé', 'Végétal pur', 'MO pure', 'Fond']
    zone_keys = ['mo_bacteria_vegetal', 'mo_vegetal_no_bacteria', 'mo_bacteria_no_vegetal', 'vegetal_bacteria_no_mo', 'vegetal_only', 'mo_only', 'background']
    zone_colors = ['#9370DB', '#FF8C00', '#FFD700', '#00CED1', '#0000FF', '#FF1493', '#404040']
    
    percentages = [
        (np.sum(analyzer.zones[key]) / total_pixels) * 100 
        for key in zone_keys
    ]
    
    bars = ax4.barh(zone_names, percentages, color=zone_colors, alpha=0.7, edgecolor='black')
    ax4.set_xlabel('Surface (%)', fontsize=10)
    ax4.set_title('Répartition des zones', fontsize=12, fontweight='bold')
    ax4.grid(axis='x', alpha=0.3)
    
    # Ajouter les valeurs sur les barres
    for bar, pct in zip(bars, percentages):
        width = bar.get_width()
        ax4.text(width + 0.5, bar.get_y() + bar.get_height()/2, 
                f'{pct:.1f}%', ha='left', va='center', fontsize=9)
    
    plt.suptitle('Analyse complète des zones fonctionnelles', 
                fontsize=14, fontweight='bold', y=0.98)
    plt.tight_layout()
    plt.show()

