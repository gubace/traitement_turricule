import os
import glob
import random
from pathlib import Path

def chose_random_image_from_folder(path = ''):

    if not path:
        print("Aucun chemin de dossier fourni.")
        return None

    # Trouver toutes les images .czi dans le dossier et ses sous-dossiers
    all_images = glob.glob(os.path.join(path, "**", "*.czi"), recursive=True)


    #all_images = [f for f in all_images if "_40x" in os.path.basename(f)]
    #all_images = [f for f in all_images if "C_" in os.path.basename(f)]
    #all_images = [f for f in all_images if "A2_" in os.path.basename(f)]
    #all_images = [f for f in all_images if "V" in os.path.basename(f)]

    print(f"{len(all_images)} images .czi trouvées dans {path}")

    if all_images:
        # Sélectionner une image aléatoire
        image_path = random.choice(all_images)
        print(f"Image sélectionnée: {os.path.basename(image_path)}")
        print(f"Chemin complet: {image_path}")
        
        return image_path

    else:
        print(f"Aucune image .czi trouvée dans {path}")
        return None