<div align="center">

# Memory Palace

### Vos fichiers, dans un espace à explorer.

Un explorateur local en 3D : pointez, ouvrez et parcourez vos fichiers
avec la souris ou les gestes de votre main.

[![CI](https://github.com/Yusufibin/memory_palace/actions/workflows/ci.yml/badge.svg)](https://github.com/Yusufibin/memory_palace/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.10%2B-77b6fa?logo=python&logoColor=white)](pyproject.toml)
[![Version](https://img.shields.io/badge/version-0.4.0-172435)](CHANGELOG.md)
[![Licence](https://img.shields.io/badge/licence-Apache--2.0-69daba)](LICENSE)

[Commencer](#démarrage-sans-webcam) · [Gestes](#navigation-gestuelle) · [Commandes](#commandes) · [Développement](#développement)

![Capture réelle du mode souris sur le dossier exemple](docs/preview.png)

</div>

## Une autre façon de parcourir un dossier

Les sous-dossiers et fichiers forment un graphe spatial autour du dossier courant.
Les liens restent visibles pendant la rotation, et le panneau latéral permet de
lire un fichier texte sans perdre sa place.

- **Accessible sans webcam** : souris, clavier et aide intégrée avec `H`.
- **Gestes en option** : pointage, pincement, retour et défilement via MediaPipe.
- **Interface lisible** : contraste renforcé, grille discrète, libellés Noto et couleurs par type.
- **Lecture bornée** : au plus 120 000 octets par fichier, avec indication de troncature.
- **Navigation stable** : disposition déterministe pour un même dossier et historique de navigation.
- **Aperçu sans écran** : génération d’une image PNG sans ouvrir de caméra ni de fenêtre.

Les fichiers sont lus localement. Aucune image de webcam ni aucun contenu de fichier
n’est envoyé à un service par cette application. Le téléchargement explicite du modèle
contacte le stockage public Google ; la reconnaissance gestuelle s’exécute ensuite sur l’ordinateur.

## Démarrage sans webcam

Python 3.10+ et une session graphique sont nécessaires pour ouvrir la fenêtre.

```bash
git clone https://github.com/Yusufibin/memory_palace.git
cd memory_palace
python -m venv .venv
source .venv/bin/activate  # Windows : .venv\Scripts\Activate.ps1
python -m pip install .

memory-palace examples/gallery --mouse
```

Depuis les sources, `python main.py examples/gallery --mouse` et
`python -m memory_palace examples/gallery --mouse` fonctionnent également.
Sans chemin, le dossier courant est utilisé.

## Commandes

| Entrée | Action |
| --- | --- |
| Déplacer la souris | Pointer un nœud |
| Double-clic / `Entrée` | Ouvrir le dossier ou le fichier pointé |
| `Retour arrière` | Fermer le fichier ou revenir au dossier précédent |
| Flèches gauche / droite | Tourner autour du graphe |
| Flèches haut / bas | Incliner la vue ou faire défiler le texte ouvert |
| Molette | Zoomer ou faire défiler le texte ouvert |
| `.` | Afficher ou masquer les fichiers cachés |
| `H` | Afficher ou masquer le guide |
| `Q` / `Échap` | Quitter |

La touche Retour arrière suit l’historique : au dossier initial, elle ne quitte pas
le dossier choisi. Les fichiers sont consultés en lecture seule ; aucun éditeur n’est lancé.

## Navigation gestuelle

Utilisez une version de Python prise en charge par MediaPipe, par exemple Python 3.10 à 3.13.
Le mode souris et les captures restent indépendants de MediaPipe.

```bash
python -m pip install '.[gestures]'

# Premier lancement : télécharger le modèle versionné, puis ouvrir la caméra
memory-palace examples/gallery --download-model

# Lancements suivants : réutiliser le modèle en cache
memory-palace /chemin/vers/dossier

# Autre caméra ou modèle déjà installé
memory-palace /chemin/vers/dossier --camera 1 --model /chemin/hand_landmarker.task
```

Le modèle téléchargé est contrôlé par SHA-256 puis publié atomiquement dans
`~/.cache/memory-palace/hand_landmarker.task` (ou sous `XDG_CACHE_HOME`).
Un modèle personnalisé existant n’est jamais écrasé par le téléchargement.
La caméra et le détecteur sont fermés lorsque l’application quitte ou rencontre une erreur.

| Geste | Action |
| --- | --- |
| Index | Orienter la vue et pointer |
| Pincement maintenu | Ouvrir la sélection |
| Poing maintenu | Fermer le fichier ou revenir en arrière |
| Deux doigts maintenus | Afficher ou masquer les fichiers cachés |
| Main ouverte | Faire défiler le texte |

Les actions maintenues demandent environ 0,55 seconde. Perdre le suivi de la main
annule l’action en attente. La reconnaissance dépend de l’éclairage, du cadrage et de la caméra.

## Capturer un aperçu sans webcam

```bash
memory-palace examples/gallery --snapshot output/preview.png
```

Cette commande ne charge pas MediaPipe et n’ouvre aucune fenêtre. Elle sert aussi
à vérifier le rendu dans la CI ou sur une machine sans session graphique.

## Formats et limites

Le lecteur accepte les extensions texte courantes : Python, JSON, Markdown, HTML,
CSS, Rust, JavaScript, journaux et fichiers de configuration. Les fichiers contenant
des octets nuls et les extensions non textuelles sont signalés. La lecture essaie
UTF-8 avec BOM, Windows-1252 puis Latin-1 ; elle reste limitée à 120 000 octets.
Les polices couvrent notamment les caractères latins accentués ; tous les alphabets
Unicode ne sont pas couverts par la police embarquée.

L’application est un explorateur expérimental. Un dossier contenant énormément de
fichiers peut produire un graphe dense ; la navigation n’est pas encore paginée.

## Développement

```bash
uv sync --extra dev
uv run ruff check .
uv run ruff format --check .
uv run pytest -q
uv build
```

Les tests ne demandent pas de webcam : navigation, fichiers cachés, lecture bornée,
encodages, gestes perdus, stabilité de la disposition, erreurs et captures PNG.
La CI vérifie Python 3.10 et 3.14 pour le mode sans webcam.

| Module | Rôle |
| --- | --- |
| `memory_palace/core.py` | Graphe, projection, gestes et état de navigation |
| `memory_palace/render.py` | Rendu, typographie et guide intégré |
| `memory_palace/runtime.py` | Fenêtre, entrées et cycle de vie de la caméra |
| `memory_palace/model.py` | Téléchargement vérifié du modèle |
| `memory_palace/cli.py` | Installation, options et erreurs |

## Licence

Le code suit la [licence Apache 2.0](LICENSE) présente dans le dépôt.
L’ancienne mention MIT du README a été corrigée pour correspondre à ce fichier.
La police Noto Sans est distribuée avec sa [licence SIL OFL](memory_palace/assets/OFL.txt).
