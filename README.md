# 🖐 File System Memory Palace v3

Explorez votre système de fichiers en **3D**, contrôlé uniquement par vos gestes capturés via webcam.

---

## Aperçu

File System Memory Palace est une interface de navigation de fichiers immersive qui représente votre arborescence sous forme de **graphe 3D interactif**. Les nœuds orbitent autour du dossier courant, et vous naviguez en pointant, pinçant ou fermant le poing devant votre caméra.

---

## Prérequis

- Python 3.10+
- Une webcam
- Le modèle MediaPipe Hand Landmarker : [`hand_landmarker.task`](https://developers.google.com/mediapipe/solutions/vision/hand_landmarker)

### Dépendances Python

```bash
pip install opencv-python mediapipe numpy
```

---

## Installation

```bash
git clone https://github.com/Yusufibin/memory_palace
cd file-system-memory-palace

# Télécharger le modèle MediaPipe
wget https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task

python script.py
```

---

## Utilisation

```bash
# Démarrer dans le dossier home
python script.py

# Démarrer dans un dossier spécifique
python script.py /chemin/vers/dossier
```

Appuyez sur `Q` pour quitter.

---

## Contrôles gestuels

| Geste | Action |
|-------|--------|
| ☝️ **Index** | Orbiter la caméra + pointer un nœud |
| 🤌 **Pinch** *(tenir 0.6s)* | Ouvrir un dossier ou lire un fichier |
| ✊ **Poing** *(tenir 0.6s)* | Retour au dossier parent / fermer un fichier |
| ✌️ **Peace** *(tenir 0.6s)* | Afficher / masquer les fichiers cachés |
| 🖐 **Main ouverte** | Scroller dans le contenu d'un fichier ouvert |

> **Hold** : certaines actions nécessitent de maintenir le geste ~0.6 seconde pour éviter les déclenchements accidentels.

---

## Fonctionnalités

- **Navigation 3D** avec projection perspective et effet de brouillard (fog)
- **Lissage des gestes** via filtre EMA + historique d'hysteresis pour éviter les faux positifs
- **Lecture de fichiers texte** directement dans le panneau latéral (UTF-8, latin-1, cp1252)
- **Scroll gestuel** du contenu via position verticale de la main
- **Zoom animé** avec interpolation smooth (ease in/out)
- **Historique de navigation** avec retour arrière
- **Skeleton de la main** affiché en overlay sur la webcam
- **Effet scanlines** et fond caméra en niveaux de gris pour l'ambiance visuelle
- **Boussole** indiquant l'orientation de la caméra 3D

---

## Architecture

```
script.py
│
├── FileNode          — Représentation d'un fichier/dossier en 3D
├── App               — État global : navigation, caméra, gestes
│
├── GestureFilter     — Lissage temporel des gestes (historique + seuil)
├── EMA / VelocityEMA — Filtres exponentiels pour caméra et scroll
│
├── _build_nodes()    — Construction du graphe depuis le dossier courant
├── _get_layout()     — Positionnement 3D stable par hash de dossier
├── project()         — Projection 3D → 2D (perspective)
├── find_best_node()  — Ray casting angulaire pour la sélection
│
├── _draw_scene()     — Rendu du graphe 3D
└── _draw_panel()     — Panneau latéral (info, contenu, légende)
```

---

## Types de fichiers supportés

La lecture de contenu est disponible pour les extensions texte courantes : `.txt`, `.md`, `.py`, `.js`, `.ts`, `.json`, `.yaml`, `.sh`, `.c`, `.cpp`, `.rs`, `.go`, `.java`, `.html`, `.css`, `.csv`, `.log`, et bien d'autres.

Les fichiers binaires sont détectés et signalés, mais non affichés. La lecture est limitée aux premiers **120 000 octets**.

---

## Paramètres clés

| Paramètre | Valeur par défaut | Description |
|-----------|:-----------------:|-------------|
| `HOLD_DUR` | 0.55 s | Durée de maintien pour déclencher une action |
| `COOLDOWN` | 0.60 s | Délai minimum entre deux actions |
| `GESTURE_THRESH` | 0.70 | Fraction nécessaire dans l'historique pour valider un geste |
| `MAX_FILE_BYTES` | 120 000 | Taille maximale de fichier lue |
| `FOCAL` | 680.0 | Distance focale de la projection 3D |

---

## Licence

MIT
