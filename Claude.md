# Claude.md - Documentation du Projet TinyRecursiveModels

## Vue d'ensemble du Projet

**Tiny Recursion Model (TRM)** est un modèle de raisonnement récursif qui atteint des scores impressionnants de 45% sur ARC-AGI-1 et 8% sur ARC-AGI-2 en utilisant un réseau de neurones minuscule de seulement 7M de paramètres.

**Papier de recherche:** [Less is More: Recursive Reasoning with Tiny Networks](https://arxiv.org/abs/2510.04871)

## Philosophie

L'idée centrale est que "moins c'est plus" : on n'a pas toujours besoin d'augmenter la taille du modèle pour qu'il puisse raisonner et résoudre des problèmes difficiles. Un modèle minuscule pré-entraîné à partir de zéro, récursant sur lui-même et mettant à jour ses réponses au fil du temps, peut accomplir beaucoup sans coûter une fortune.

## Architecture TRM

### Principe de Fonctionnement

TRM améliore récursivement sa réponse prédite `y` avec un réseau minuscule :

1. **Initialisation** : Commence avec l'entrée embarquée `x`, la réponse initiale `y` et le latent `z`
2. **Boucle d'amélioration** (jusqu'à K étapes) :
   - i) Met à jour récursivement `n` fois son latent `z` en fonction de la question `x`, la réponse actuelle `y`, et le latent actuel `z` (raisonnement récursif)
   - ii) Met à jour sa réponse `y` en fonction de la réponse actuelle `y` et du latent actuel `z`

### Paramètres Clés

- `L_layers` : Nombre de couches (généralement 2)
- `H_cycles` : Nombre de cycles de haut niveau (généralement 3)
- `L_cycles` : Nombre de cycles de bas niveau (varie selon la tâche : 4-6)

## Structure du Code

### Fichiers Principaux

- **`pretrain.py`** : Script principal d'entraînement du modèle
- **`puzzle_dataset.py`** : Gestion des datasets de puzzles
- **`requirements.txt`** : Dépendances Python du projet

### Répertoires

- **`models/`** : Architecture du modèle TRM
- **`dataset/`** : Scripts de construction des datasets
- **`config/`** : Fichiers de configuration
- **`evaluators/`** : Évaluateurs de performance
- **`utils/`** : Fonctions utilitaires
- **`kaggle/`** : Données et fichiers liés à Kaggle
- **`assets/`** : Ressources visuelles

## Datasets Supportés

### 1. ARC-AGI-1
```bash
python -m dataset.build_arc_dataset \
  --input-file-prefix kaggle/combined/arc-agi \
  --output-dir data/arc1concept-aug-1000 \
  --subsets training evaluation concept \
  --test-set-name evaluation
```

### 2. ARC-AGI-2
```bash
python -m dataset.build_arc_dataset \
  --input-file-prefix kaggle/combined/arc-agi \
  --output-dir data/arc2concept-aug-1000 \
  --subsets training2 evaluation2 concept \
  --test-set-name evaluation2
```

**Note importante** : Impossible d'entraîner sur ARC-AGI-1 et ARC-AGI-2 simultanément car les données d'entraînement d'ARC-AGI-2 contiennent certaines données d'évaluation d'ARC-AGI-1.

### 3. Sudoku-Extreme
```bash
python dataset/build_sudoku_dataset.py \
  --output-dir data/sudoku-extreme-1k-aug-1000 \
  --subsample-size 1000 \
  --num-aug 1000
```

### 4. Maze-Hard
```bash
python dataset/build_maze_dataset.py
```

## Configuration de l'Entraînement

### Paramètres Communs

- **Optimisation** : Adam-Atan2
- **EMA** : Exponential Moving Average activé (`ema=True`)
- **Learning Rate** : 1e-4 (pour Sudoku et Maze)
- **Weight Decay** : 1.0 (pour Sudoku et Maze)

### Cas d'Usage Spécifiques

#### ARC-AGI (GPU : 4x H100, Runtime : ~3 jours)
- Architecture : TRM avec attention
- `L_layers=2, H_cycles=3, L_cycles=4`

#### Sudoku-Extreme (GPU : 1x L40S, Runtime : <36h)
- Deux variantes : MLP-T et Attention
- `L_layers=2, H_cycles=3, L_cycles=6`
- 50000 epochs, évaluation tous les 5000 epochs

#### Maze-Hard (GPU : 4x L40S, Runtime : <24h)
- Architecture : TRM avec attention
- `L_layers=2, H_cycles=3, L_cycles=4`
- 50000 epochs, évaluation tous les 5000 epochs

## Entraînement Distribué

Le projet utilise `torchrun` pour l'entraînement multi-GPU :

```bash
torchrun --nproc-per-node 4 \
  --rdzv_backend=c10d \
  --rdzv_endpoint=localhost:0 \
  --nnodes=1 \
  pretrain.py [arguments...]
```

## Dépendances Techniques

- Python 3.10+
- CUDA 12.6.0+
- PyTorch (nightly build)
- Weights & Biases (optionnel, pour le logging)
- adam-atan2 (optimiseur personnalisé)

## Installation

```bash
pip install --upgrade pip wheel setuptools
pip install --pre --upgrade torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cu126
pip install -r requirements.txt
pip install --no-cache-dir --no-build-isolation adam-atan2
wandb login YOUR-LOGIN  # Optionnel
```

## Références

Ce code est basé sur :
- Hierarchical Reasoning Model (HRM) [code](https://github.com/sapientinc/HRM)
- Hierarchical Reasoning Model Analysis [code](https://github.com/arcprize/hierarchical-reasoning-model-analysis)

## Points d'Attention pour le Développement

1. **Gestion GPU** : Les expériences nécessitent des GPUs puissants (H100, L40S)
2. **Temps d'entraînement** : Les runs peuvent prendre plusieurs jours
3. **Incompatibilité datasets** : ARC-AGI-1 et ARC-AGI-2 ne peuvent pas être combinés
4. **Checkpoints** : Utilisation d'EMA pour de meilleurs résultats
5. **Logging** : Integration avec Weights & Biases recommandée

## Commandes Utiles

```bash
# Lister les runs disponibles
ls -la

# Vérifier la configuration
cat config/[fichier].yaml

# Monitorer l'entraînement
tail -f [log-file]

# Évaluer un modèle
python pretrain.py --eval-only --checkpoint [path]
```

## Citation

```bibtex
@misc{jolicoeurmartineau2025morerecursivereasoningtiny,
      title={Less is More: Recursive Reasoning with Tiny Networks},
      author={Alexia Jolicoeur-Martineau},
      year={2025},
      eprint={2510.04871},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2510.04871},
}
```
