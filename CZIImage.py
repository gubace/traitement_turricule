from pathlib import Path
import numpy as np
import czifile as czi
import tifffile
from datetime import datetime
import matplotlib.pyplot as plt
import cv2
import re
from scipy.ndimage import gaussian_gradient_magnitude
from scipy import special
from skimage import restoration
from scipy.ndimage import gaussian_filter, laplace, uniform_filter
from skimage import measure

uniformity_range_10x = [0.2545, 0.5128]
uniformity_range_20x = [0.1296,0.50]
uniformity_range_40x = [0.28, 0.5890]


class CZIImage:
    """
    Classe pour encapsuler une image CZI/TIFF avec ses métadonnées.
    """
    
    def __init__(self, filepath=None, data=None, metadata=None):
        """
        Charge depuis un fichier CZI/TIFF ou crée depuis des données
        
        Paramètres:
        -----------
        filepath : str
            Chemin vers fichier .czi/.tif/.tiff
        data : array
            Données image (si création manuelle)
        metadata : dict
            Métadonnées (si création manuelle)
        """
        self.filepath = Path(filepath) if filepath else None
        self.processing_history = []

        self.blur_mask = None
        self.blur_masks = {}
        self.dark_mask = None
        self.pores_mask = None
        self.dust_mask = None
        self.dust_masks = {}
        self.raw_metadata = None
        
        if filepath:
            self._load_from_file(filepath)
        elif data is not None:
            self.data = self._normalize_loaded_data(data)
            # On passe les métadonnées existantes à l'extracteur pour ne pas les perdre
            self._extract_params(existing_metadata=metadata)
        else:
            raise ValueError("Fournir soit filepath, soit data")

    def _load_from_file(self, filepath):
        """Charge un fichier image en fonction de son extension."""
        suffix = Path(filepath).suffix.lower()
        if suffix == '.czi':
            self._load_from_czi(filepath)
            return
        if suffix in ('.tif', '.tiff'):
            self._load_from_tiff(filepath)
            return
        raise ValueError(f"Format non supporte: {suffix}. Utiliser .czi, .tif ou .tiff")
    
    def _load_from_czi(self, filepath):
        """Charge l'image et extrait les métadonnées"""
        with czi.CziFile(filepath) as czi_file:
            self.data = self._normalize_loaded_data(czi_file.asarray())
            self.raw_metadata = czi_file.metadata()  # XML complet
        
        self._extract_params()
        self._log_processing("Loaded from CZI")

    def _load_from_tiff(self, filepath):
        """Charge l'image TIFF et aligne le format sur (C, Y, X)."""
        with tifffile.TiffFile(filepath) as tif:
            self.data = self._normalize_loaded_data(tif.asarray())
            self.raw_metadata = {
                'is_tiff': True,
                'series_shape': tuple(tif.series[0].shape) if tif.series else None,
                'series_axes': getattr(tif.series[0], 'axes', None) if tif.series else None,
            }

        self._extract_params()
        self._log_processing("Loaded from TIFF")

    def _infer_channel_axis(self, shape):
        """Infere l'axe des canaux sur un tenseur nD."""
        candidate_axes = [ax for ax, size in enumerate(shape) if size in (1, 2, 3, 4)]
        if not candidate_axes:
            return 0

        axes_with_three = [ax for ax in candidate_axes if shape[ax] == 3]
        if len(axes_with_three) == 1:
            return axes_with_three[0]

        largest_axes = set(np.argsort(shape)[-2:])
        non_spatial = [ax for ax in candidate_axes if ax not in largest_axes]
        pool = non_spatial if non_spatial else candidate_axes
        return min(pool, key=lambda ax: (shape[ax], ax))

    def _normalize_loaded_data(self, image_data):
        """Normalise toute image en tenseur (C, Y, X) exploitable par le pipeline."""
        arr = np.asarray(image_data)
        arr = np.squeeze(arr)

        if arr.ndim < 2:
            raise ValueError(f"Image invalide: shape={arr.shape}")

        # 2D -> image mono-canal
        if arr.ndim == 2:
            arr = arr[None, ...]
        else:
            # >= 3D -> remonter l'axe des canaux devant
            ch_axis = self._infer_channel_axis(arr.shape)
            arr = np.moveaxis(arr, ch_axis, 0)

            # Si dimensions supplementaires (Z/T/M), conserver la premiere tranche
            # et garder explicitement les 2 plus grandes dimensions comme Y/X.
            if arr.ndim > 3:
                spatial_axes_rel = np.argsort(arr.shape[1:])[-2:] + 1
                spatial_axes = sorted(spatial_axes_rel.tolist())
                arr = np.moveaxis(arr, spatial_axes, [-2, -1])

                if arr.ndim > 3:
                    indexer = [slice(None)]
                    indexer.extend([0] * (arr.ndim - 3))
                    indexer.extend([slice(None), slice(None)])
                    arr = arr[tuple(indexer)]

        if arr.ndim != 3:
            raise ValueError(f"Impossible de normaliser l'image en (C, Y, X): shape={arr.shape}")

        # Harmoniser le nombre de canaux sur 3 (Blue, Green, Magenta)
        if arr.shape[0] == 1:
            arr = np.repeat(arr, 3, axis=0)
        elif arr.shape[0] == 2:
            arr = np.concatenate([arr, arr[1:2]], axis=0)
        elif arr.shape[0] > 3:
            arr = arr[:3]

        return arr

    def _infer_magnification_from_name(self):
        """Infere le grossissement depuis le nom de fichier (CZI ou TIFF)."""
        if not self.filepath:
            return 20

        name = self.filepath.name.lower()
        for mag in (40, 20, 10):
            if f"{mag}x" in name:
                return mag

        match = re.search(r'_(\d+)x(?:\.[^.]+)?$', name)
        if match:
            try:
                return int(match.group(1))
            except Exception:
                return 20

        return 20
    
    def _extract_params(self, existing_metadata=None):
        """Extrait les paramètres importants depuis les métadonnées ou le filename"""
        
        # On sauvegarde les métadonnées existantes (pour préserver offset_x, offset_y venant du scanner)
        saved_metadata = existing_metadata.copy() if existing_metadata else {}
        self.metadata = {}
        
        magnification = self._infer_magnification_from_name()
        
        # Paramètres par grossissement
        params_dict = {
            10: {'NA': 0.3, 'pixel_size': 1.024, 'magnification': '10x'},
            20: {'NA': 0.5, 'pixel_size': 0.512, 'magnification': '20x'},
            40: {'NA': 0.75, 'pixel_size': 0.256, 'magnification': '40x'}
        }
        
        self.metadata.update(params_dict.get(magnification, params_dict[20]))
        
        # Extraire les informations sur le végétal et la position depuis le nom du fichier
        if self.filepath:
            filename = str(self.filepath.name)

            
            # Chercher le pattern ROI suivi de numéros, puis V (optionnel), puis B ou C
            # Exemples: ROI5VC-02, ROI1VB-02, ROI2B-02, ROI3C-02
            roi_match = re.search(r'ROI\d+(V)?(B|C)-', filename)
            
            if roi_match:
                has_vegetal = roi_match.group(1) is not None  # Groupe 1 = "V" optionnel
                position_code = roi_match.group(2)  # Groupe 2 = "B" ou "C"
                
                self.metadata['has_vegetal'] = has_vegetal
                self.metadata['position'] = 'bord' if position_code == 'B' else 'centre'
            else:
                # Pattern non trouvé, marquer comme non classifié
                self.metadata['has_vegetal'] = 'non_classifié'
                self.metadata['position'] = 'non_classifié'
        else:
            # Pas de filepath, marquer comme non classifié
            self.metadata['has_vegetal'] = 'non_classifié'
            self.metadata['position'] = 'non_classifié'
        
        # Channels
        self.metadata['channels'] = ['Blue', 'Green', 'Magenta']
        
        # Adaptation dynamique mCherry vs DsRed selon le nom du fichier
        filename_lower = self.filepath.name.lower() if self.filepath else ''
        is_scan_like = (
            ('scan' in filename_lower)
            or ('scene' in filename_lower and 'tile' in filename_lower)
        )
        if is_scan_like:
            self.metadata['wavelengths'] = [465, 509, 572]  # nm (DsRed)
        else:
            self.metadata['wavelengths'] = [465, 509, 610]  # nm (mCherry)
        
        # Shape
        self.metadata['shape'] = self.data.shape
        self.metadata['dtype'] = str(self.data.dtype)
        
        # Réintégrer les métadonnées spécifiques du scanner (offset_x, offset_y, scene...)
        # Ces valeurs écraseront les valeurs par défaut si elles existent dans les deux
        for key, value in saved_metadata.items():
            self.metadata[key] = value
        
        # Timestamp
        self.metadata['created'] = datetime.now().isoformat()
    
    def _log_processing(self, operation, params=None):
        """Enregistre une opération de traitement"""
        entry = {
            'timestamp': datetime.now().isoformat(),
            'operation': operation,
            'params': params or {}
        }
        self.processing_history.append(entry)

    def print_log(self):
        """Affiche l'historique de traitement"""
        print("Processing History:")
        for entry in self.processing_history:
            print(f"- {entry['timestamp']}: {entry['operation']} {entry['params']}")

    def get_channel(self, channel_name):
        """Retourne les données d'un canal spécifique"""
        channel_map = {'Blue': 0, 'Green': 1, 'Magenta': 2}
        idx = channel_map.get(channel_name)
        if idx is not None and idx < self.data.shape[0]:
            return self.data[idx]
        else:
            raise ValueError(f"Canal inconnu ou index hors limites: {channel_name}")
    #===================================================
    # afficher les images
    #===================================================

    def plot_rgb(self, display_blur_mask=False, display_dark_mask = False, display_pores_mask = False, display_dust_mask=False):
        """Affiche l'image composite"""

        enabled_masks = int(display_blur_mask) + int(display_dark_mask) + int(display_pores_mask) + int(display_dust_mask)
        if enabled_masks > 1:
            print("Attention: Plusieurs masques sont activés en même temps. On ne peut pas afficher plusieurs masques simultanément.")
            return
        
        rgb_image = np.zeros((self.data.shape[1], self.data.shape[2], 3), dtype=np.float32)
        
        for i in range(3):
            vmin = np.percentile(self.data[i], 5)
            vmax = np.percentile(self.data[i], 99.99) # -> ces seuils sont arbitraires pour ressembler a la visualisation ZEN
            normalized = np.clip((self.data[i] - vmin) / (vmax - vmin), 0, 1)
            
            if i == 0:  # Bleu
                rgb_image[:, :, 2] = normalized
            elif i == 1:  # Vert
                rgb_image[:, :, 1] = normalized
            else:  # Magenta
                rgb_image[:, :, 0] += normalized
                rgb_image[:, :, 2] += normalized
        
        rgb_image = np.clip(rgb_image, 0, 1)
        
        fig, ax = plt.subplots(figsize=(10, 8))
        ax.imshow(rgb_image)
        
        # Afficher les contours du masque de flou si demandé
        if display_blur_mask and self.blur_mask is not None:
            # Trouver les contours du masque global
            contours = measure.find_contours(self.blur_mask.astype(float), 0.5)
            
            # Dessiner les contours en rouge
            for contour in contours:
                if len(contour) > 50:  # Ignorer les petites régions
                    ax.plot(contour[:, 1], contour[:, 0], linewidth=2, color='orange', alpha=0.8)


        if display_dark_mask :
            if self.dark_mask is None :
                self.detect_dark_zones()
            # Trouver les contours du masque global
            contours = measure.find_contours(self.dark_mask.astype(float), 0.5)
            
            # Dessiner les contours en rouge
            for contour in contours:
                if len(contour) > 50:  # Ignorer les petites régions
                    ax.plot(contour[:, 1], contour[:, 0], linewidth=2, color='red', alpha=0.8)
        
        if display_pores_mask :
            if self.pores_mask is None :
                self.detect_dark_zones() # on detecte les pores et les zones sombres avec la meme fonction.
            # Trouver les contours du masque global
            contours = measure.find_contours(self.pores_mask.astype(float), 0.5)
            
            # Dessiner les contours en rouge
            for contour in contours:
                if len(contour) > 50:  # Ignorer les petites régions
                    ax.plot(contour[:, 1], contour[:, 0], linewidth=2, color='yellow', alpha=0.8)

        if display_dust_mask:
            if self.dust_mask is None:
                self.detect_dust_regions(verbose=False)
            contours = measure.find_contours(self.dust_mask.astype(float), 0.5)
            for contour in contours:
                if len(contour) > 20:
                    ax.plot(contour[:, 1], contour[:, 0], linewidth=2, color='cyan', alpha=0.9)
        
        ax.set_title(f'Image composite - {self.filepath.name} - {self.metadata["magnification"]}')
        ax.axis('off')
        plt.tight_layout()
        plt.show()


    
    def plot_canals(self, display_blur_mask = False):
        print("shape:",self.data.shape)

        # Visualiser les 3 canaux séparément
        fig, axes = plt.subplots(1, 3, figsize=(15, 5), facecolor='black')
        
        for i, (ax, title) in enumerate(zip(axes, 
                                            ['Blue', 'Green', 'Red'])):

            vmin = 0
            vmax = np.percentile(self.data[i], 99.99)
            
            ax.imshow(self.data[i], cmap='gray', vmin=vmin, vmax=vmax)

            #afficher les masques de flou si demandé
            if display_blur_mask and self.blur_mask is not None:
                
                if title == 'Blue' :
                    continue # il n'y a pas de masque de flou pour le bleu

                mask = self.blur_masks[title]

                # Trouver les contours
                contours = measure.find_contours(mask.astype(float), 0.5)
                
                # Dessiner les contours en rouge
                for contour in contours:
                    if len(contour) > 50:  # Ignorer les petites régions
                        ax.plot(contour[:, 1], contour[:, 0], linewidth=2, color='red', alpha=0.8)


            ax.set_title(title, color='white')
            ax.axis('off')
            ax.set_facecolor('black')

        plt.tight_layout()
        plt.show()

    #===================================================
    # histogram
    #===================================================

    def calculate_histogram(self, exclude_blur=False, exclude_dark=False):
        """
        Calcule l'histogramme des intensités pour chaque canal
        
        Paramètres:
        -----------
        exclude_blur : bool
            Si True, exclut les pixels des zones floues (nécessite self.blur_mask)
        exclude_dark : bool
            Si True, exclut les pixels des zones sombres (nécessite self.dark_mask)
        
        Returns:
        --------
        dict : Histogrammes par canal {'Blue': (hist, bin_edges), ...}
        """
        img = self.data
        histograms = {}
        
        # Créer un masque combiné
        combined_mask = np.zeros(img.shape[1:], dtype=bool)
        
        if exclude_blur and self.blur_mask is not None:
            combined_mask |= self.blur_mask
        elif exclude_blur and self.blur_mask is None:
            print("Aucun masque de flou disponible, calcul sans exclusion des zones floues")
        
        if exclude_dark and self.dark_mask is not None:
            combined_mask |= self.dark_mask
        elif exclude_dark and self.dark_mask is None:
            print("Aucun masque de zones sombres disponible, calcul sans exclusion des zones sombres")
        
        # Calculer les histogrammes
        for i, color in enumerate(['Blue', 'Green', 'Red']):
            if exclude_blur or exclude_dark:
                # Exclure les pixels masqués
                valid_pixels = img[i][~combined_mask]
                if len(valid_pixels) == 0:
                    print(f"⚠ Aucun pixel valide pour le canal {color}")
                    histograms[color] = (np.array([]), np.array([]))
                    continue
                hist, bin_edges = np.histogram(valid_pixels, bins=256, 
                                            range=(np.min(valid_pixels), np.max(valid_pixels)))
            else:
                # Toute l'image
                hist, bin_edges = np.histogram(img[i], bins=256, 
                                            range=(np.min(img[i]), np.max(img[i])))
            
            histograms[color] = (hist, bin_edges)
        
        return histograms


    def plot_histogram(self, exclude_blur=False, exclude_dark=False):
        """
        Affiche l'histogramme des intensités par canal
        
        Paramètres:
        -----------
        exclude_blur : bool
            Si True, exclut les pixels des zones floues de l'histogramme
        exclude_dark : bool
            Si True, exclut les pixels des zones sombres de l'histogramme
        """
        histograms = self.calculate_histogram(exclude_blur=exclude_blur, exclude_dark=exclude_dark)
        
        # Figure légèrement plus large pour une meilleure lisibilité
        plt.figure(figsize=(12, 6))
        
        # Définition de couleurs plus modernes et agréables que les couleurs pures par défaut
        color_map = {'Blue': '#1f77b4', 'Green': '#2ca02c', 'Red': '#d62728'}
        
        for color, (hist, bin_edges) in histograms.items():
            if len(hist) == 0:
                continue
            
            c = color_map.get(color, color.lower())
            
            # Afficher la ligne de l'histogramme de manière nette
            plt.plot(bin_edges[:-1], hist, color=c, linewidth=2, label=f'{color} Channel')
            
            # Remplir l'aire sous la courbe avec de la transparence (alpha)
            plt.fill_between(bin_edges[:-1], hist, color=c, alpha=0.3)
        
        # Titre adapté
        title = 'Histogramme des intensités par canal'
        if exclude_blur or exclude_dark:
            exclusions = []
            if exclude_blur:
                exclusions.append('zones floues')
            if exclude_dark:
                exclusions.append('zones sombres')
            title += f'\n(Exclusion: {", ".join(exclusions)})'
        
        # Esthétique générale du graphique
        plt.title(title, fontsize=14, fontweight='bold', pad=15)
        plt.xlabel('Intensité', fontsize=12)
        plt.ylabel('Nombre de pixels (log scale)', fontsize=12)
        plt.yscale('log')
        plt.legend(frameon=True, fontsize=11, loc='upper right')
        
        # Grille plus discrète
        plt.grid(True, linestyle='--', alpha=0.5, which='both')
        
        # S'assurer que le graphique commence au bord 0
        plt.xlim(left=0)
        
        plt.tight_layout()
        plt.show()

    def seuiller(self, canal=0, seuil_value=120, superior=True, replace = True):

        img = self.data
        canal_img = img[canal]

        # Appliquer le seuil
        if superior:
            if replace :
                canal_img[canal_img < seuil_value] = seuil_value
            else :
                canal_img[canal_img < seuil_value] = 0
        else:
            if replace :
                canal_img[canal_img > seuil_value] = seuil_value
            else :
                canal_img[canal_img > seuil_value] = 0
        
    
        self.data = img
        self._log_processing("Seuillage", {"canal": canal, "seuil_value": seuil_value})

    #===================================================
    # gradient laplacien
    #===================================================

    def calculate_gradient(self): #calcule le gradient pour chaque canal -> meusure de la variation d'intensité    
        img = self.data
        gradients = {}
        for i, color in enumerate(['Blue', 'Green', 'Red']):
            gradient = gaussian_gradient_magnitude(img[i], sigma=1)
            gradients[color] = gradient
        return gradients

    def plot_gradient(self): #affiche un gradient
        gradients = self.calculate_gradient()
        fig, axes = plt.subplots(1, 3, figsize=(15, 5), facecolor='black')
        for ax, (color, gradient) in zip(axes, gradients.items()):
            vmin = np.percentile(gradient, 5)
            vmax = np.percentile(gradient, 99.99)
            ax.imshow(gradient, cmap='gray', vmin=vmin, vmax=vmax)
            ax.set_title(f'Gradient - {color} Channel', color='white')
            ax.axis('off')
            ax.set_facecolor('black')
        plt.tight_layout()
        plt.show()

    def calculate_laplacian(self):
        img = self.data
        laplacians = {}
        for i, color in enumerate(['Blue', 'Green', 'Red']):
            # Normaliser pour OpenCV
            channel = cv2.normalize(img[i], None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            # Laplacien avec filtre gaussien intégré
            lap = cv2.Laplacian(channel, cv2.CV_64F, ksize=5)
            laplacians[color] = lap
        return laplacians
    
    def plot_laplacian(self): #affiche un laplacien
        laplacians = self.calculate_laplacian()
        fig, axes = plt.subplots(1, 3, figsize=(15, 5), facecolor='black')
        for ax, (color, laplacian) in zip(axes, laplacians.items()):
            vmin = np.percentile(laplacian, 5)
            vmax = np.percentile(laplacian, 99.99)
            ax.imshow(laplacian, cmap='gray', vmin=vmin, vmax=vmax)
            ax.set_title(f'Laplacian - {color} Channel', color='white')
            ax.axis('off')
            ax.set_facecolor('black')
        plt.tight_layout()
        plt.show()

    #===================================================
    # deconvolution
    #===================================================

    def _generate_psf_per_channel(self, psf_size=21):
        """
        Génère une PSF pour chaque canal (bleu, vert, rose)
        
        Paramètres:
        -----------
        psf_size : int
            Taille de la PSF en pixels
        
        Returns:
        --------
        dict : {'Blue': psf_blue, 'Green': psf_green, 'Red': psf_red}
        """
        wavelengths = self.metadata['wavelengths']  # [465, 509, 610] nm
        colors = self.metadata['channels']  # ['Blue', 'Green', 'Magenta']
        na = self.metadata['NA']
        pixel_size = self.metadata['pixel_size']
        
        psfs = {}
        #print(f"\nGénération des PSF (NA={na}, pixel_size={pixel_size}µm):")
        
        for color, wavelength in zip(colors, wavelengths):
            psfs[color] = self._generate_theoretical_psf(wavelength, na, pixel_size, psf_size)
        
        # Remap 'Magenta' to 'Red' pour compatibilité
        if 'Magenta' in psfs:
            psfs['Red'] = psfs.pop('Magenta')
        
        return psfs

    def _generate_theoretical_psf(self, wavelength_nm, na, pixel_size_um, psf_size=21):
        """
        Génère une PSF théorique 2D basée sur le modèle d'Airy
        Pour un microscope à épifluorescence
        
        Paramètres:
        -----------
        wavelength_nm : float
            Longueur d'onde d'émission en nanomètres (465, 509, ou 610)
        na : float
            Ouverture numérique de l'objectif
        pixel_size_um : float
            Taille du pixel en micromètres
        psf_size : int
            Taille de la PSF en pixels (doit être impair)
        
        Returns:
        --------
        psf : array
            PSF normalisée 2D
        """
        from scipy import special
        
        # Conversion en mètres
        wavelength = wavelength_nm * 1e-9
        pixel_size = pixel_size_um * 1e-6
        
        # Calculer la résolution latérale d'Abbe
        r_airy = 0.61 * wavelength / na
        
        #print(f"  PSF pour λ={wavelength_nm}nm: résolution Abbe = {r_airy*1e6:.3f}µm ({r_airy/pixel_size:.2f} pixels)")
        
        # Créer la grille
        center = psf_size // 2
        y, x = np.mgrid[-center:center+1, -center:center+1]
        
        # Distance en unités physiques (mètres)
        r = np.sqrt(x**2 + y**2) * pixel_size
        
        # Fonction d'Airy: PSF = [2*J1(v)/v]^2
        # où v = 2*pi*NA*r/lambda
        v = 2 * np.pi * na * r / wavelength
        
        # Éviter division par zéro
        psf = np.zeros_like(v, dtype=np.float64)
        mask = v != 0
        psf[mask] = (2 * special.j1(v[mask]) / v[mask])**2
        psf[~mask] = 1.0  # Limite quand v->0
        
        # Normaliser
        psf = psf / psf.sum()
        
        return psf

    def deconvolve(self, num_iter=30, psf_size=21, verbose = True):
        """
        Applique la déconvolution Richardson-Lucy avec PSF adaptée au grossissement
        
        Paramètres:
        -----------
        num_iter : int
            Nombre d'itérations Richardson-Lucy (10-50)
        psf_size : int
            Taille de la PSF en pixels (impair, 15-25 recommandé)
        
        Returns:
        --------
        CZIImage
            Nouvelle instance avec l'image déconvoluée
        """
        
        # Générer les PSF pour chaque canal
        psfs = self._generate_psf_per_channel(psf_size)
        
        # Déconvolution canal par canal
        deconv_img = np.zeros_like(self.data, dtype=np.float32)
        colors = ['Blue', 'Green', 'Red']

        if verbose :
            print(f"\nDéconvolution avec {num_iter} itérations:")

        for i, color in enumerate(colors):
            if i >= self.data.shape[0]:
                break
                
            channel = self.data[i].astype(np.float32)
            psf = psfs[color]
            
            # Ajouter un petit offset pour éviter les valeurs nulles
            channel_work = channel + 1e-6
            
            # Richardson-Lucy
            if verbose :
                print(f"  Canal {color}...", end=' ')
            deconv_channel = restoration.richardson_lucy(
                channel_work, 
                psf, 
                num_iter=num_iter,
                clip=False
            )
            if verbose :
                print("OK")
            
            deconv_img[i] = deconv_channel
        
        # Créer une nouvelle instance avec l'image déconvoluée
        deconv_czi = CZIImage(data=deconv_img, metadata=self.metadata.copy())
        deconv_czi.metadata = self.metadata.copy()
        deconv_czi.processing_history = self.processing_history.copy()
        deconv_czi._log_processing('Richardson-Lucy Deconvolution', {
            'num_iter': num_iter,
            'psf_size': psf_size
        })
        deconv_czi.filepath = self.filepath

        if self.blur_mask is not None:
            deconv_czi.blur_mask = self.blur_mask.copy()
            deconv_czi.blur_masks = {k: v.copy() for k, v in self.blur_masks.items()}

        if self.dark_mask is not None:
            deconv_czi.dark_mask = self.dark_mask.copy()

        if self.dust_mask is not None:
            deconv_czi.dust_mask = self.dust_mask.copy()
            deconv_czi.dust_masks = {k: v.copy() for k, v in self.dust_masks.items()}

        
        return deconv_czi

    def deconvolve_one_canal(self, num_iter = 6 , psf_size = 21, canal = 'Blue', verbose = True):
        # Générer les PSF pour chaque canal
        psfs = self._generate_psf_per_channel(psf_size)
        
        # Déconvolution d'un seul canal

        # pour la compatibilité avec la génération de PSF
        if canal == 'Magenta': 
            canal = 'Red' 

        if verbose :
            print(f"\nDéconvolution du canal {canal} avec {num_iter} itérations:")

        if canal not in psfs:
            print(f"Canal {canal} non reconnu. Choisissez parmi {list(psfs.keys())}.")
            return self
        
        psf = psfs[canal]
        i = self.metadata['channels'].index(canal)
        channel_work = self.get_channel(canal).astype(np.float32) + 1e-6
        if verbose :
            print(f"  Canal {canal}...", end=' ')
        deconv_channel = restoration.richardson_lucy(
            channel_work, 
            psf, 
            num_iter=num_iter,
            clip=False
        )
        if verbose :
            print("OK")
        
        deconv_img = self.data.astype(np.float32)

        deconv_img[i] = deconv_channel
        

         # Créer une nouvelle instance avec l'image déconvoluée
        deconv_czi = CZIImage(data=deconv_img, metadata=self.metadata.copy())
        deconv_czi.metadata = self.metadata.copy()
        deconv_czi.processing_history = self.processing_history.copy()
        deconv_czi._log_processing(f'Richardson-Lucy Deconvolution {canal}', {
            'num_iter': num_iter,
            'psf_size': psf_size
        })
        deconv_czi.filepath = self.filepath

        if self.blur_mask is not None:
            deconv_czi.blur_mask = self.blur_mask.copy()
            deconv_czi.blur_masks = {k: v.copy() for k, v in self.blur_masks.items()}

        if self.dark_mask is not None:
            deconv_czi.dark_mask = self.dark_mask.copy()

        if self.dust_mask is not None:
            deconv_czi.dust_mask = self.dust_mask.copy()
            deconv_czi.dust_masks = {k: v.copy() for k, v in self.dust_masks.items()}

        return deconv_czi

    #===================================================
    # Top-Hat (Chapeau haut de forme)
    #===================================================

    def apply_tophat(self, blue_radius=50, green_radius=100, magenta_radius=0, verbose=False):
        """
        Applique un filtre White Top-Hat (chapeau haut de forme) sur les canaux désirés 
        pour accentuer les structures locales et corriger les variations de fond.
        
        Paramètres:
        -----------
        blue_radius : int
            Rayon (en pixels) pour le top-hat sur le canal bleu. 0 pour désactiver.
        green_radius : int
            Rayon (en pixels) pour le top-hat sur le canal vert. 0 pour désactiver.
        magenta_radius : int
            Rayon (en pixels) pour le top-hat sur le canal magenta/rouge. 0 pour désactiver.
        verbose : bool
            Affiche les messages d'information.
            
        Returns:
        --------
        CZIImage
            Nouvelle instance avec les canaux traités au White Top-Hat.
        """

        #cv2.setNumThreads(cv2.getNumberOfCPUs())

        radii = {'Blue': blue_radius, 'Green': green_radius, 'Magenta': magenta_radius, 'Red': magenta_radius}
        
        new_data = self.data.astype(np.float32).copy()
        applied_msg = []
        
        for i, canal in enumerate(self.metadata.get('channels', ['Blue', 'Green', 'Magenta'])):
            r = radii.get(canal, 0)
            if r > 0 and i < new_data.shape[0]:
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
                new_data[i] = cv2.morphologyEx(new_data[i], cv2.MORPH_TOPHAT, kernel)
                applied_msg.append(f"{canal} (r={r})")

        if verbose and applied_msg:
            print(f"  White Top-Hat appliqué : {', '.join(applied_msg)}")

        # Créer une nouvelle instance avec l'image filtrée
        th_czi = CZIImage(data=new_data, metadata=self.metadata.copy())
        th_czi.filepath = self.filepath
        th_czi.processing_history = self.processing_history.copy()
        th_czi._log_processing('White Top-Hat', {
            'blue_radius': blue_radius,
            'green_radius': green_radius,
            'magenta_radius': magenta_radius
        })


        return th_czi

    #==================================================
    # GaussianBlur et Soustraction
    #==================================================

    #===================================================
    # Soustraction de fond doux (Background Subtraction)
    #===================================================

    def apply_gaussian_blur(self, sigma=300, verbose=False):
        """
        Applique un large flou gaussien sur les canaux pour estimer le fond.
        
        Paramètres:
        -----------
        sigma : int ou float
            L'écart-type du noyau gaussien. Plus il est grand, plus les structures
            biologiques sont gommées pour ne garder que le vignettage global.
        verbose : bool
            Afficher les logs d'information.
            
        Returns:
        --------
        CZIImage
            Nouvelle instance contenant l'image floutée.
        """
        
        # Copier les données en float32 pour éviter le débordement des types entiers
        new_data = self.data.astype(np.float32).copy()
        
        # Parcourir chaque canal et appliquer le filtre Gaussien
        for i, _ in enumerate(self.metadata.get('channels', ['Blue', 'Green', 'Magenta'])):
            if i < new_data.shape[0]:
                new_data[i] = gaussian_filter(new_data[i], sigma=sigma)
        
        if verbose:
            print(f"  Flou gaussien appliqué avec sigma={sigma}")
            
        # Création et restitution d'une nouvelle instance CZIImage
        blurred_czi = CZIImage(data=new_data, metadata=self.metadata.copy())
        blurred_czi.filepath = self.filepath
        blurred_czi.processing_history = self.processing_history.copy()
        blurred_czi._log_processing('Gaussian Blur', {'sigma': sigma})
        
        # Conserver les masques existants
        if self.blur_mask is not None:
            blurred_czi.blur_mask = self.blur_mask.copy()
            if hasattr(self, 'blur_masks') and self.blur_masks:
                blurred_czi.blur_masks = {k: v.copy() for k, v in self.blur_masks.items()}

        if self.dark_mask is not None:
            blurred_czi.dark_mask = self.dark_mask.copy()

        if self.pores_mask is not None:
            blurred_czi.pores_mask = self.pores_mask.copy()

        if self.dust_mask is not None:
            blurred_czi.dust_mask = self.dust_mask.copy()
            if hasattr(self, 'dust_masks') and self.dust_masks:
                blurred_czi.dust_masks = {k: v.copy() for k, v in self.dust_masks.items()}

        return blurred_czi

    def apply_gaussian_blur_one_canal(self, canal='Blue', sigma=300, verbose=False):
        """
        Applique un large flou gaussien sur un canal spécifique pour estimer le fond.
        
        Paramètres:
        -----------
        canal : str
            Nom du canal ('Blue', 'Green', 'Magenta' ou 'Red').
        sigma : int ou float
            L'écart-type du noyau gaussien.
        verbose : bool
            Afficher les logs d'information.
            
        Returns:
        --------
        CZIImage
            Nouvelle instance contenant l'image avec ce seul canal flouté.
        """
        channel_map = {'Blue': 0, 'Green': 1, 'Magenta': 2, 'Red': 2}
        idx = channel_map.get(canal)
        
        if idx is None or idx >= self.data.shape[0]:
            raise ValueError(f"Canal inconnu ou index hors limites: {canal}")
            
        # Initialiser avec des zéros pour que les autres canaux n'affectent pas la soustraction
        new_data = np.zeros_like(self.data, dtype=np.float32)
        
        # Appliquer le filtre Gaussien sur le canal spécifique uniquement
        new_data[idx] = gaussian_filter(self.data[idx].astype(np.float32), sigma=sigma)
        
        if verbose:
            print(f"  Flou gaussien appliqué sur le canal {canal} avec sigma={sigma}")
            
        # Création et restitution d'une nouvelle instance CZIImage
        blurred_czi = CZIImage(data=new_data, metadata=self.metadata.copy())
        blurred_czi.filepath = self.filepath
        blurred_czi.processing_history = self.processing_history.copy()
        blurred_czi._log_processing(f'Gaussian Blur {canal}', {'sigma': sigma})
        
        # Conserver les masques existants
        if self.blur_mask is not None:
            blurred_czi.blur_mask = self.blur_mask.copy()
            if hasattr(self, 'blur_masks') and self.blur_masks:
                blurred_czi.blur_masks = {k: v.copy() for k, v in self.blur_masks.items()}

        if self.dark_mask is not None:
            blurred_czi.dark_mask = self.dark_mask.copy()

        if self.pores_mask is not None:
            blurred_czi.pores_mask = self.pores_mask.copy()

        if self.dust_mask is not None:
            blurred_czi.dust_mask = self.dust_mask.copy()
            if hasattr(self, 'dust_masks') and self.dust_masks:
                blurred_czi.dust_masks = {k: v.copy() for k, v in self.dust_masks.items()}

        return blurred_czi

    def subtract_image(self, background_img, verbose=False):
        """
        Soustrait une image de fond (background_img) de l'image actuelle.
        
        Paramètres:
        -----------
        background_img : CZIImage
            L'instance de l'image de fond à soustraire (ex: obtenue via apply_gaussian_blur).
        verbose : bool
            Afficher les logs d'information.
            
        Returns:
        --------
        CZIImage
            Nouvelle instance contenant l'image après soustraction (valeurs négatives clippées à 0).
        """
        # Convertir et copier les données
        new_data = self.data.astype(np.float32).copy()
        bg_data = background_img.data.astype(np.float32)
        
        if new_data.shape != bg_data.shape:
            raise ValueError(f"Les dimensions de l'image ({new_data.shape}) et du fond ({bg_data.shape}) ne correspondent pas.")
            
        # soustraction
        new_data = new_data - bg_data
        
        # clip a 0
        new_data = np.clip(new_data, 0, None)
        
        if verbose:
            print("  Soustraction de l'image de fond effectuée")
            

        sub_czi = CZIImage(data=new_data, metadata=self.metadata.copy())
        sub_czi.filepath = self.filepath
        sub_czi.processing_history = self.processing_history.copy()
        sub_czi._log_processing('Subtract Image', {})
        
        # Conserver les masques originaux
        if self.blur_mask is not None:
            sub_czi.blur_mask = self.blur_mask.copy()
            if hasattr(self, 'blur_masks') and self.blur_masks:
                sub_czi.blur_masks = {k: v.copy() for k, v in self.blur_masks.items()}

        if self.dark_mask is not None:
            sub_czi.dark_mask = self.dark_mask.copy()

        if self.pores_mask is not None:
            sub_czi.pores_mask = self.pores_mask.copy()

        if self.dust_mask is not None:
            sub_czi.dust_mask = self.dust_mask.copy()
            if hasattr(self, 'dust_masks') and self.dust_masks:
                sub_czi.dust_masks = {k: v.copy() for k, v in self.dust_masks.items()}

        return sub_czi

    def apply_soft_background_subtraction(self, sigma=300, verbose=False):
        """
        Méthode "toutes-en-une" pour estimer et soustraire un fond doux.
        Cette fonction encapsule le blur puis la soustraction pour te faire gagner du temps.
        """
        if verbose:
            print(f"Estimation du fond par flou gaussien (sigma={sigma})...")
            
        bg_czi = self.apply_gaussian_blur(sigma=sigma, verbose=verbose)
        
        if verbose:
            print("Soustraction du fond gaussien en cours...")
            
        return self.subtract_image(bg_czi, verbose=verbose)


    #===================================================
    # Detection et attenuation des poussieres fluorescentes
    #===================================================

    def detect_dust_regions(
        self,
        channels=('Blue', 'Magenta'),
        thresholds={ "Blue": 850, "Magenta": 150 }, # de base
        min_area_um2=262,
        max_area_um2=52428,
        dilation_radius_um=2.5,
        close_radius_um=1,
        exclude_dark=False,
        exclude_blur=False,
        verbose=False,
    ):
        """
        Détecte les poussières par seuillage manuel + morphologie.

        Méthode:
        1) seuillage d'intensité par canal,
        2) fermeture morphologique optionnelle,
        3) filtrage des composantes connexes par surface,
        4) dilatation pour englober les bords d'artefacts.

        Parameters
        ----------
        channels : tuple[str]
            Canaux à analyser (par défaut Blue/Magenta).
        thresholds : dict ou None
            Dictionnaire des seuils par canal (ex: {'Blue': 5000, 'Magenta': 900}).
            Si None, des valeurs par défaut adaptées au pipeline sont utilisées.
        """
        channel_map = {'Blue': 0, 'Green': 1, 'Magenta': 2, 'Red': 2}
        h, w = self.data.shape[1], self.data.shape[2]
        
        pixel_size = self.metadata.get('pixel_size', 0.512)
        min_area = int(min_area_um2 / (pixel_size ** 2))
        max_area = int(max_area_um2 / (pixel_size ** 2))
        dilation_radius = int(dilation_radius_um / pixel_size)
        close_radius = int(close_radius_um / pixel_size)

        if thresholds is None:
            print("Aucun seuil fourni")
            return

        base_exclusion = np.zeros((h, w), dtype=bool)

        if exclude_dark:
            if self.dark_mask is None:
                self.detect_dark_zones()
            if self.dark_mask is not None:
                base_exclusion |= self.dark_mask

        if exclude_blur:
            if self.blur_mask is None:
                self.detect_blur_regions(verbose=False)
            if self.blur_mask is not None:
                base_exclusion |= self.blur_mask

        dust_masks = {}
        final_dust_mask = np.zeros((h, w), dtype=bool)

        requested_channels = []
        for name in channels:
            idx = channel_map.get(name)
            if idx is not None and idx < self.data.shape[0]:
                requested_channels.append((name, idx))

        if len(requested_channels) == 0:
            self.dust_masks = {}
            self.dust_mask = np.zeros((h, w), dtype=bool)
            return self.dust_masks, self.dust_mask

        close_kernel = None
        if int(close_radius) > 0:
            close_kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE,
                (2 * int(close_radius) + 1, 2 * int(close_radius) + 1)
            )

        dil_kernel = None
        if int(dilation_radius) > 0:
            dil_kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE,
                (2 * int(dilation_radius) + 1, 2 * int(dilation_radius) + 1)
            )

        for channel_name, channel_idx in requested_channels:
            channel_data = self.data[channel_idx]
            valid_mask = ~base_exclusion

            threshold_value = thresholds.get(channel_name)
            if threshold_value is None and channel_name == 'Red':
                threshold_value = thresholds.get('Magenta')
            if threshold_value is None:
                if verbose:
                    print(f"Seuil manquant pour {channel_name}, canal ignoré.")
                dust_masks[channel_name] = np.zeros((h, w), dtype=bool)
                continue

            candidates = (channel_data > float(threshold_value)) & valid_mask

            if close_kernel is not None and np.any(candidates):
                candidates = cv2.morphologyEx(candidates.astype(np.uint8), cv2.MORPH_CLOSE, close_kernel).astype(bool)

            num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(candidates.astype(np.uint8), connectivity=8)
            if num_labels > 1:
                areas = stats[1:, cv2.CC_STAT_AREA]
                valid_labels = np.where((areas >= int(min_area)) & (areas <= int(max_area)))[0] + 1
                kept_mask = np.isin(labels, valid_labels) if valid_labels.size > 0 else np.zeros((h, w), dtype=bool)
            else:
                kept_mask = np.zeros((h, w), dtype=bool)

            if dil_kernel is not None and np.any(kept_mask):
                kept_mask = cv2.dilate(kept_mask.astype(np.uint8), dil_kernel).astype(bool)

            dust_masks[channel_name] = kept_mask
            final_dust_mask |= kept_mask

            if verbose:
                pct = 100.0 * float(np.sum(kept_mask)) / kept_mask.size
                print(f"Poussières {channel_name} (seuil>{threshold_value}): {pct:.2f}%")

        self.dust_masks = dust_masks
        self.dust_mask = final_dust_mask

        if self.pores_mask is not None:
            self.pores_mask = self.pores_mask & ~self.dust_mask

        coverage = 100.0 * float(np.sum(self.dust_mask)) / self.dust_mask.size
        self._log_processing(
            "Dust detection",
            {
                'channels': list(channels),
                'thresholds': {str(k): float(v) for k, v in thresholds.items()},
                'min_area': int(min_area),
                'max_area': int(max_area),
                'close_radius': int(close_radius),
                'dilation_radius': int(dilation_radius),
                'coverage_pct': round(coverage, 4),
            }
        )

        if verbose:
            print(f"✓ Couverture poussières: {coverage:.2f}%")

        return self.dust_masks, self.dust_mask

    def suppress_dust_artifacts(
        self,
        channels=('Blue', 'Magenta'),
        fill_percentile=5,
        in_place=True,
        detect_if_missing=True,
        verbose=False,
    ):
        """
        Atténue les poussières en remplaçant les pixels masqués par une faible valeur de canal.

        Parameters
        ----------
        channels : tuple[str]
            Canaux à atténuer (ex: ('Blue', 'Magenta')).
        fill_percentile : float
            Percentile des pixels non poussiéreux utilisé comme valeur de remplacement.
        in_place : bool
            Si True, modifie l'image courante. Sinon retourne une nouvelle image.
        detect_if_missing : bool
            Si True, lance detect_dust_regions() si dust_mask est absent.
        """
        if self.dust_mask is None and detect_if_missing:
            self.detect_dust_regions(verbose=verbose)

        if self.dust_mask is None:
            if verbose:
                print("Aucun dust_mask disponible, suppression ignorée.")
            return self

        channel_map = {'Blue': 0, 'Green': 1, 'Magenta': 2, 'Red': 2}

        if in_place:
            target = self
        else:
            target = CZIImage(data=self.data.copy(), metadata=self.metadata.copy())
            target.filepath = self.filepath
            target.processing_history = self.processing_history.copy()
            target.dark_mask = self.dark_mask.copy() if self.dark_mask is not None else None
            target.blur_mask = self.blur_mask.copy() if self.blur_mask is not None else None
            target.blur_masks = {k: v.copy() for k, v in self.blur_masks.items()} if self.blur_masks else {}
            target.pores_mask = self.pores_mask.copy() if self.pores_mask is not None else None
            target.dust_mask = self.dust_mask.copy()
            target.dust_masks = {k: v.copy() for k, v in self.dust_masks.items()} if self.dust_masks else {}

        replaced_channels = []

        for channel_name in channels:
            idx = channel_map.get(channel_name)
            if idx is None or idx >= target.data.shape[0]:
                continue

            # Utiliser en priorité le masque spécifique du canal pour éviter
            # qu'une poussière bleue n'efface aussi le magenta (et inversement).
            channel_mask = target.dust_masks.get(channel_name)
            if channel_mask is None and channel_name == 'Red':
                channel_mask = target.dust_masks.get('Magenta')
            if channel_mask is None and channel_name == 'Magenta':
                channel_mask = target.dust_masks.get('Red')

            if channel_mask is None:
                if verbose:
                    print(f"Aucun masque poussière pour {channel_name}, canal ignoré.")
                continue

            channel_mask = channel_mask.astype(bool)
            if not np.any(channel_mask):
                continue

            channel_data = target.data[idx]
            non_dust = ~channel_mask
            valid_values = channel_data[non_dust]
            if valid_values.size == 0:
                fill_value = float(np.min(channel_data))
            else:
                fill_value = float(np.percentile(valid_values, fill_percentile))

            channel_data[channel_mask] = fill_value
            target.data[idx] = channel_data
            replaced_channels.append((channel_name, fill_value))

        target._log_processing(
            "Dust suppression",
            {
                'channels': [c for c, _ in replaced_channels],
                'fill_percentile': float(fill_percentile),
                'in_place': bool(in_place),
            }
        )

        if verbose and replaced_channels:
            details = ", ".join([f"{name}={val:.2f}" for name, val in replaced_channels])
            print(f"✓ Poussières atténuées ({details})")

        return target

    #====================================================
    # detection de zones sombres
    # ====================================================


    def detect_dark_zones(self, min_area_um2=10485, noise_threshold_um=1.04, 
                                    small_bright_area_threshold_um2=1310, factor = 0.70):
        """
        Détecte les zones sombres avec un seuillage d'Otsu adaptatif.
        Simple et robuste : une zone est sombre si elle est sombre sur vert ET magenta.
        
        Paramètres:
        -----------
        min_area_um2 : int
            Surface minimale en µm² pour qu'une zone sombre soit considérée comme grande.
        noise_threshold_um : float
            Taille du noyau d'ouverture morphologique en µm pour réduire le bruit.
        small_bright_area_threshold_um2 : int
            Surface maximale en µm² pour qu'un îlot clair soit ignoré.
        """
        green_channel = self.get_channel('Green')
        magenta_channel = self.get_channel('Magenta')
        
        pixel_size = self.metadata.get('pixel_size', 0.512)
        min_area = int(min_area_um2 / (pixel_size ** 2))
        small_bright_area_threshold = int(small_bright_area_threshold_um2 / (pixel_size ** 2))
        kernel_size = int(noise_threshold_um / pixel_size)
        kernel_size = max(1, kernel_size) # éviter taille nulle
        
        # 1. Créer une image composite pondérée (ignorer le bleu bruité)
        composite = 0.4 * green_channel.astype(np.float32) + 0.6 * magenta_channel.astype(np.float32)
        composite_norm = cv2.normalize(composite, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        
        # Otsu trouve le seuil automatiquement
        threshold_value, _ = cv2.threshold(
            composite_norm, 0, 255, 
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        
        # Ajuster le seuil pour être plus/moins permissif
        adjusted_threshold = threshold_value * factor
        
        #print(f"  Seuil Otsu original : {threshold_value}/255")
        #print(f"  Seuil ajusté (x{factor}) : {adjusted_threshold:.1f}/255")
        
        # Appliquer le seuil ajusté manuellement
        _, binary_mask = cv2.threshold(
            composite_norm, 
            adjusted_threshold,  # Seuil personnalisé
            255, 
            cv2.THRESH_BINARY
        )

        
        dark_mask = (binary_mask == 0)
        
        #print(f"  Seuil Otsu trouvé : {threshold_value}/255")
        
        # binary_mask : 255 = clair (matière), 0 = sombre (fond)
        # On inverse pour avoir True = sombre
        dark_mask = (binary_mask == 0)
        
        # 3. Nettoyer le bruit avec une ouverture morphologique
        kernel = np.ones((kernel_size, kernel_size), np.uint8)
        opened_mask = cv2.morphologyEx(dark_mask.astype(np.uint8), cv2.MORPH_OPEN, kernel)
        


        # 4. Identifier les grandes zones et les pores 
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            opened_mask, connectivity=8
        )
        
        # Vectorisation : éviter la boucle for lente
        if num_labels > 1:
            areas = stats[1:, cv2.CC_STAT_AREA]  # Ignorer le label 0 (fond)
            
            # Identifier les labels des grandes et petites zones
            large_labels = np.where(areas >= min_area)[0] + 1
            small_labels = np.where(areas < min_area)[0] + 1
            
            # Créer les masques en une seule opération vectorisée
            large_zones_mask = np.isin(labels, large_labels)
            small_zones_mask = np.isin(labels, small_labels)
        else:
            large_zones_mask = np.zeros_like(dark_mask, dtype=bool)
            small_zones_mask = np.zeros_like(dark_mask, dtype=bool)
        
        # 5. Combler les petits îlots clairs dans les grandes zones sombres
        holes = ~large_zones_mask
        num_labels_holes, labels_holes, stats_holes, _ = cv2.connectedComponentsWithStats(
            holes.astype(np.uint8), connectivity=8
        )
        
        # Vectorisation : éviter la boucle for lente
        if num_labels_holes > 1:
            areas_holes = stats_holes[1:, cv2.CC_STAT_AREA]
            small_hole_labels = np.where(areas_holes < small_bright_area_threshold)[0] + 1
            
            # Utiliser l'opérateur OR pour fusionner les masques
            large_zones_mask |= np.isin(labels_holes, small_hole_labels)
        
        self.dark_mask = large_zones_mask
        self.pores_mask = small_zones_mask
        
        # Statistiques
        coverage = (large_zones_mask.sum() / large_zones_mask.size) * 100
        #print(f"✓ Zones sombres détectées : {coverage:.1f}% de l'image")
        
        if np.any(~large_zones_mask):
            mean_bg = np.mean(composite[large_zones_mask]) if np.any(large_zones_mask) else 0
            mean_matter = np.mean(composite[~large_zones_mask])
            #print(f"  Intensité fond : {mean_bg:.0f} | Intensité matière : {mean_matter:.0f}")
        
        return large_zones_mask
    

    #===================================================
    # Creation de masques de flou
    #===================================================

    def detect_blur_regions(self, window_size_um=50, min_blur_area_um2=786, percentile_threshold=0, verbose = False):
        """
        Détection de flou basée sur le gradient local avec seuillage par percentile.
        Plus robuste aux variations d'éclairage et au bruit.
        
        Paramètres:
        -----------
        window_size_um : int
            Taille de la fenêtre en µm pour calculer la netteté locale.
        min_blur_area_um2 : int
            Surface minimale en µm² pour qu'une zone floue soit conservée.
        percentile_threshold : int
            Percentile pour le seuillage (15-25 = + strict, 5-10 = + permissif). -> 0 detection automatique
        """
        
        pixel_size = self.metadata.get('pixel_size', 0.512)
        min_blur_area = int(min_blur_area_um2 / (pixel_size ** 2))
        window_size = int(window_size_um / pixel_size)
        window_size = max(3, window_size) # Eviter fenêtre trop petite


        if self.dark_mask is None:
            self.detect_dark_zones()
        
        dark_mask_local = self.dark_mask
        
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))

        blur_masks = {}
        uniformity_scores = []  # Pour calculer l'uniformité si nécessaire

        
        
        # Traiter Green et Magenta (ignorer le bleu bruité)
        for i, color in enumerate(['Green', 'Red']):
            if color == 'Green':
                channel_idx = 1
            else:  # Red/Magenta
                channel_idx = 2
                
            if channel_idx >= self.data.shape[0]:
                continue
                
            channel_data = self.data[channel_idx].astype(np.float32)
            
            #débruitage léger avec filtre bilatéral
            channel_norm = cv2.normalize(channel_data, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            channel_denoised = cv2.bilateralFilter(
                channel_norm,
                d=5,  # Diamètre du voisinage
                sigmaColor=50,  # Filtre dans l'espace des couleurs
                sigmaSpace=50   # Filtre dans l'espace des coordonnées
            ).astype(np.float32)
            
            #  gradient de Sobel
            grad_x = cv2.Sobel(channel_denoised, cv2.CV_64F, 1, 0, ksize=3)
            grad_y = cv2.Sobel(channel_denoised, cv2.CV_64F, 0, 1, ksize=3)
            
            #magnitude du gradient (mesure de netteté)
            gradient_magnitude = np.sqrt(grad_x**2 + grad_y**2)
            
            # Calculer la nettete locale avec une fenêtre glissante
            local_sharpness = uniform_filter(gradient_magnitude, size=window_size, mode='constant')
            
            local_mean = uniform_filter(channel_denoised, size=window_size*2, mode='constant')
            
            # Normaliser la netteté par l'intensité locale (zones claires = plus de gradient attendu)
            normalized_sharpness = np.divide(
                local_sharpness, 
                local_mean + 1e-6,  # Ajouter un epsilon
                out=np.zeros_like(local_sharpness),
                where=(local_mean + 1e-6) != 0
            )
            
            #Seuillage par percentile sur les zones VALIDES uniquement
            valid_sharpness = normalized_sharpness[~dark_mask_local]
            
            if valid_sharpness.size == 0:
                blur_masks[color] = np.zeros_like(normalized_sharpness, dtype=bool)
                continue
            
            # Calculer l'uniformité si nécessaire (pour auto-threshold)
            if percentile_threshold == 0:
                p5, p95 = np.percentile(valid_sharpness, [5, 95])
                robust_sharpness = valid_sharpness[(valid_sharpness >= p5) & (valid_sharpness <= p95)]
                if robust_sharpness.size > 0:
                    max_val = np.max(robust_sharpness)
                    range_val = max_val - np.min(robust_sharpness)
                    uniformity = 1 - (range_val / max_val) if max_val > 0 else 0
                    uniformity_scores.append(uniformity)
            
            # Si percentile_threshold est fourni, l'utiliser directement
            if percentile_threshold > 0:
                threshold = np.percentile(valid_sharpness, percentile_threshold)
            else:
                threshold = None
            

            if threshold is None:
                blur_masks[f'{color}_temp'] = (normalized_sharpness, valid_sharpness, dark_mask_local)
                continue
            

            blur_mask_channel = (normalized_sharpness < threshold)
            
            blur_mask_channel[dark_mask_local] = False
            
            #  Nettoyage morphologique

            blur_mask_uint8 = blur_mask_channel.astype(np.uint8)
            
            # Fermeture : combler les petits trous dans les zones floues
            blur_mask_uint8 = cv2.morphologyEx(blur_mask_uint8, cv2.MORPH_CLOSE, kernel)
            
            # Ouverture : enlever les petites détections isolées
            blur_mask_uint8 = cv2.morphologyEx(blur_mask_uint8, cv2.MORPH_OPEN, kernel)
            

            num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
                blur_mask_uint8, connectivity=8
            )

            if num_labels > 1:
                areas = stats[1:, cv2.CC_STAT_AREA]
                valid_labels = np.where(areas >= min_blur_area)[0] + 1
                filtered_blur_mask = np.isin(labels, valid_labels) if valid_labels.size > 0 else np.zeros_like(blur_mask_channel, dtype=bool)
            else:
                filtered_blur_mask = np.zeros_like(blur_mask_channel, dtype=bool)
            
            blur_masks[color] = filtered_blur_mask
        
        # Traitement du seuil automatique si nécessaire
        if percentile_threshold == 0 and uniformity_scores:
            # Calculer le percentile_threshold basé sur l'uniformité moyenne
            uniformity = np.mean(uniformity_scores)
            mag = self.metadata.get('magnification')
            
            if mag == '10x':
                range_vals = uniformity_range_10x
            elif mag == '20x':
                range_vals = uniformity_range_20x
            elif mag == '40x':
                range_vals = uniformity_range_40x
            else:
                range_vals = [0.15, 0.55]
            
            if uniformity < range_vals[0]:
                percentile_threshold = 35
            elif uniformity > range_vals[1]:
                percentile_threshold = 3
            else:
                percentile_threshold = 3 + (35 - 3) * (range_vals[1] - uniformity) / (range_vals[1] - range_vals[0])
            
            if verbose:
                print(f"Uniformité estimée : {uniformity:.3f} -> Percentile seuil : {percentile_threshold:.1f}")
            
            # Traiter les données temporaires avec le seuil calculé
            for color in ['Green', 'Red']:
                temp_key = f'{color}_temp'
                if temp_key in blur_masks:
                    normalized_sharpness, valid_sharpness, dark_mask_local = blur_masks[temp_key]
                    del blur_masks[temp_key]
                    
                    threshold = np.percentile(valid_sharpness, percentile_threshold)
                    blur_mask_channel = (normalized_sharpness < threshold)
                    blur_mask_channel[dark_mask_local] = False
                    
                    # Opérations morphologiques
                    blur_mask_uint8 = blur_mask_channel.astype(np.uint8)
                    blur_mask_uint8 = cv2.morphologyEx(blur_mask_uint8, cv2.MORPH_CLOSE, kernel)
                    blur_mask_uint8 = cv2.morphologyEx(blur_mask_uint8, cv2.MORPH_OPEN, kernel)
                    
                    # Filtrage par taille
                    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(blur_mask_uint8, connectivity=8)
                    if num_labels > 1:
                        areas = stats[1:, cv2.CC_STAT_AREA]
                        valid_labels = np.where(areas >= min_blur_area)[0] + 1
                        filtered_blur_mask = np.isin(labels, valid_labels) if valid_labels.size > 0 else np.zeros_like(blur_mask_channel, dtype=bool)
                    else:
                        filtered_blur_mask = np.zeros_like(blur_mask_channel, dtype=bool)
                    
                    blur_masks[color] = filtered_blur_mask
        

        # (Green OU Magenta, car le flou affecte généralement tous les canaux)
        final_blur_mask =  blur_masks.get('Red', np.zeros(self.data.shape[1:], dtype=bool)) | blur_masks.get('Green', np.zeros(self.data.shape[1:], dtype=bool))
        
        self.blur_masks = blur_masks
        self.blur_mask = final_blur_mask
        
        blur_percentage = (final_blur_mask.sum() / final_blur_mask.size) * 100
        if verbose :
            print(f"\n  ✓ Couverture du flou: {blur_percentage:.1f}%")

        # Exclure les zones floues des pores détectés
        if self.pores_mask is not None:
            self.pores_mask = self.pores_mask & ~self.blur_mask
        
        return blur_masks, final_blur_mask




