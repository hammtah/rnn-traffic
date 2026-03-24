# Documentation Complète du Projet
# Prédiction du Trafic Routier avec un Réseau LSTM

Dataset : PeMS-BAY-2022 | Langage : Python | Framework : PyTorch


## Table des matières

1. [Le problème qu'on résout](#1-le-problème-quon-résout)
2. [Le dataset PeMS-BAY-2022](#2-le-dataset-pems-bay-2022)
3. [C'est quoi un réseau de neurones ?](#3-cest-quoi-un-réseau-de-neurones-)
4. [C'est quoi un RNN ?](#4-cest-quoi-un-rnn-)
5. [C'est quoi un LSTM ?](#5-cest-quoi-un-lstm-)
6. [Le prétraitement des données](#6-le-prétraitement-des-données)
7. [L'architecture du modèle](#7-larchitecture-du-modèle)
8. [L'entraînement](#8-lentraînement)
9. [L'évaluation](#9-lévaluation)
10. [Structure du code](#10-structure-du-code)
11. [Résultats finaux](#11-résultats-finaux)

---

## 1. Le problème qu'on résout

### La situation concrète

Imagine 320 capteurs physiques enterrés sous le bitume des autoroutes de San Francisco.
Chaque capteur mesure, **toutes les 5 minutes** :

- La **vitesse moyenne** des voitures qui passent (en mph)
- Le **débit** — combien de voitures sont passées (en nombre de véhicules)

Ces capteurs enregistrent ça en continu, 24h/24.

### La question qu'on pose au modèle

```
"En regardant les données des 60 dernières minutes,
 peux-tu prédire la vitesse et le débit dans 5 minutes ?"
```

### Pourquoi c'est utile ?

- Les applications GPS (Waze, Google Maps) pour avertir des bouchons
- Les autorités routières pour gérer les feux et les panneaux dynamiques
- Les chercheurs pour comprendre les patterns du trafic urbain

### Le type de problème

En machine learning, on appelle ça de la **prédiction de séries temporelles** :
une série temporelle = des données mesurées à intervalles réguliers dans le temps.

```
Exemples de séries temporelles :
  - Prix d'une action en bourse (chaque heure)
  - Température d'une ville (chaque jour)
  - Vitesse du trafic (chaque 5 minutes)  ← notre cas
```

---

## 2. Le dataset PeMS-BAY-2022

### C'est quoi PeMS ?

PeMS = **Performance Measurement System**.
C'est un système officiel de l'État de Californie (Caltrans) qui gère des milliers de capteurs sur les autoroutes.

**BAY** = Bay Area = la région de San Francisco.
**2022** = les données sont de janvier 2022.

### Les fichiers du dataset

Le dataset se compose de 5 fichiers :

---

#### `d04_text_station_5min_2022_01_01.txt.gz`

C'est **le fichier principal** — il contient toutes les mesures brutes.
Il est compressé (`.gz`) car il est très lourd.

Chaque ligne ressemble à ça :

```
01/01/2022 00:00:00, 400001, 4, 101, N, ML, 0.265, 0, 0, 69, 0.0101, 71.8, ...
```

Ce qui signifie :
```
Colonne 00 → Timestamp    : 01/01/2022 00:00:00
Colonne 01 → Station_ID   : 400001  (identifiant du capteur)
Colonne 02 → District     : 4
Colonne 03 → Fwy          : 101  (autoroute 101)
Colonne 04 → Dir          : N  (direction Nord)
Colonne 05 → Type         : ML  (Main Line = voie principale)
Colonne 06 → Length       : 0.265  (longueur en miles)
Colonne 07 → Samples      : 0
Colonne 08 → Pct_Obs      : 0
Colonne 09 → Total_Flow   : 69   (69 véhicules en 5 min)
Colonne 10 → Avg_Occ      : 0.0101
Colonne 11 → Avg_Speed    : 71.8  (vitesse moyenne = 71.8 mph)
...puis les données par voie (jusqu'à 8 voies)
```

Le fichier contient **1,149,408 lignes** en tout.

---

#### `graph_sensor_locations_bay.csv`

Contient les coordonnées GPS de chaque capteur :

```
ID      | Latitude   | Longitude   | Fwy | Name
400001  | 37.364085  | -121.901149 | 101 | NB 880 rm-n-loop
400002  | 37.584097  | -122.328465 | 101 | Peninsula Ave OC
...
```

Il y a **3991 capteurs** au total dans ce fichier.

---

#### `adj_mx_bay.pkl`

PKL = format **Pickle** (format binaire Python pour sauvegarder des objets).

Ce fichier contient 3 choses :
1. Une liste de **325 IDs** de capteurs sélectionnés pour ce benchmark
2. Un dictionnaire `ID → index` (ex: `'400001' → 0`)
3. Une matrice **325×325** qui indique à quel point deux capteurs sont proches

```
adj_matrix[i][j] = 0.96  →  capteurs i et j sont très proches
adj_matrix[i][j] = 0.0   →  capteurs i et j sont très loin
adj_matrix[i][i] = 1.0   →  un capteur est à distance 0 de lui-même
```

> Pourquoi 325 et pas 3991 ? Les chercheurs ont sélectionné les 325 capteurs les plus pertinents pour le benchmark — ceux avec des données complètes et bien répartis sur le réseau.

---

#### `d04_text_meta_2021_10_16.txt`

Métadonnées de chaque station : nom, localisation, nombre de voies, type de route, etc.

```
ID      | Fwy | Dir | Lanes | Name
400000  | 101 | S   | 4     | SR-37 conn-s-diag
400001  | 101 | N   | 5     | NB 880 rm-n-loop
...
```

---

#### `process.py`

Script Python fourni par les auteurs du dataset pour le prétraitement.
On s'en est inspiré mais on a écrit notre propre version.

---

### Ce qu'on a découvert en explorant

```
Nombre total de capteurs dans le fichier  : 3991
Capteurs sélectionnés par adj_mx          : 325
Capteurs avec données complètes           : 320  (5 manquants ce jour-là)
Mesures par capteur sur une journée       : 288  (24h × 12 mesures/heure)
Lignes après filtrage                     : 92,160  (320 × 288)
Valeurs manquantes                        : 0  (après remplissage)
```

---

## 3. C'est quoi un réseau de neurones ?

### L'analogie biologique

Ton cerveau contient environ 86 milliards de neurones.
Un neurone reçoit des signaux de ses voisins, les traite, et décide d'envoyer ou non un signal.

Un réseau de neurones **artificiel** fait exactement la même chose, mais avec des nombres.

### Un neurone artificiel

```
        entrée 1 (x1) ──× poids w1 ──┐
        entrée 2 (x2) ──× poids w2 ──┤──→ [somme + activation] ──→ sortie
        entrée 3 (x3) ──× poids w3 ──┘
```

**Formule mathématique :**
```
sortie = activation( x1×w1 + x2×w2 + x3×w3 + biais )
```

- Les **poids (w)** : c'est ce que le modèle apprend. Au début ils sont aléatoires.
- Le **biais** : un ajustement supplémentaire
- La **fonction d'activation** : décide si le neurone "s'active" ou non

### Un réseau complet

On empile des couches de neurones :

```
COUCHE D'ENTRÉE    COUCHES CACHÉES    COUCHE DE SORTIE

    x1 ──────→  [n] [n] [n]
                              ──→  [n] [n]  ──→  résultat
    x2 ──────→  [n] [n] [n]
                              ──→  [n] [n]
    x3 ──────→  [n] [n] [n]
```

### Comment le réseau apprend ?

C'est le processus d'**entraînement** :

```
ÉTAPE 1 : Le réseau fait une prédiction (au hasard au début)
ÉTAPE 2 : On compare avec la vraie valeur → on calcule l'erreur
ÉTAPE 3 : On propage l'erreur en arrière (backpropagation)
ÉTAPE 4 : On ajuste les poids pour réduire l'erreur
ÉTAPE 5 : On répète des milliers de fois → le réseau s'améliore
```

> **Analogie :** C'est comme apprendre à lancer un ballon dans un panier.
> Tu lances (prédiction), tu vois où ça tombe (erreur), tu ajustes ton geste (mise à jour des poids), tu relances.
> Après des centaines d'essais, tu vises juste.

---

## 4. C'est quoi un RNN ?

### Le problème avec un réseau classique

Un réseau classique (appelé "feedforward") traite chaque entrée **séparément**.
Il n'a aucune mémoire des entrées précédentes.

```
Réseau classique :

  [données 08:00] ──→ modèle ──→ prédiction  (oublie 08:00)
  [données 08:05] ──→ modèle ──→ prédiction  (oublie 08:05)
  [données 08:10] ──→ modèle ──→ prédiction  (repart de zéro)
```

Pour le trafic, c'est catastrophique :
la vitesse à 08:10 **dépend** de ce qui s'est passé à 07:00, 07:30, 08:00...
Un réseau sans mémoire ne peut pas capturer ça.

### La solution : RNN (Recurrent Neural Network)

Un RNN introduit une **connexion récurrente** : la sortie d'un instant est réinjectée comme entrée à l'instant suivant.

```
RNN :

  [données t=1] ──→ [neurones] ──→ prédiction
                         │
                   (état caché h1)
                         ↓
  [données t=2] ──→ [neurones] ──→ prédiction
                         │
                   (état caché h2)
                         ↓
  [données t=3] ──→ [neurones] ──→ prédiction
```

L'**état caché (h)** = la mémoire du réseau. Il se transmet d'un instant au suivant.

### Le problème du RNN simple : mémoire trop courte

Le RNN de base souffre du **vanishing gradient problem** :
quand on propage l'erreur en arrière sur de longues séquences, le signal devient de plus en plus petit et disparaît.

En pratique : le RNN simple **oublie rapidement** les informations anciennes.

```
Séquence de 12 timesteps :

  t=1 [important !] ──→ t=2 ──→ t=3 ──→ ... ──→ t=12
         ↑
   le RNN simple a presque oublié ça quand il arrive à t=12
```

C'est pourquoi on utilise le **LSTM**.

---

## 5. C'est quoi un LSTM ?

LSTM = **Long Short-Term Memory**
Inventé en 1997 par Hochreiter & Schmidhuber. C'est aujourd'hui l'une des architectures les plus utilisées pour les séries temporelles.

### L'idée principale : deux types de mémoire

Un LSTM maintient **deux états** à chaque instant :

```
h_t = état caché    → mémoire à court terme (ce qui est utile maintenant)
c_t = état de cellule → mémoire à long terme (ce qui est important depuis longtemps)
```

### Les 3 portes (gates)

Le LSTM contrôle sa mémoire avec 3 "portes" — des mécanismes qui décident quoi garder ou oublier.

---

#### Porte d'oubli (Forget Gate)

```
"Qu'est-ce que je dois oublier de ma mémoire longue ?"

Exemple : il était 3h du matin avec peu de trafic.
          Maintenant il est 8h. Je dois oublier le contexte de 3h.
```

Mathématiquement : elle produit un nombre entre 0 et 1.
- 0 = oublier complètement
- 1 = garder entièrement

---

#### Porte d'entrée (Input Gate)

```
"Qu'est-ce que je dois ajouter à ma mémoire longue ?"

Exemple : un embouteillage vient de commencer à 8h00.
          C'est important, je dois le mémoriser.
```

---

#### Porte de sortie (Output Gate)

```
"Qu'est-ce que j'utilise de ma mémoire pour prédire maintenant ?"

Exemple : pour prédire la vitesse à 8h15,
          j'utilise le fait qu'un bouchon a commencé à 8h00.
```

---

### Visualisation complète d'un LSTM

```
                    ┌─────────────────────────────────┐
  état long terme   │  c_{t-1} ──→ [×forget] ──→ [+input] ──→ c_t  │
                    └─────────────────────────────────┘
                                         │
  entrée x_t ──→ [forget gate]           │
              ──→ [input gate]  ──────────┘
              ──→ [output gate] ──→ [× tanh(c_t)] ──→ h_t
                    ↑
  état court terme h_{t-1}
```

### Pourquoi LSTM pour le trafic ?

```
Situation réelle :

  07:00 → embouteillage commence          [LSTM mémorise dans c_t]
  07:15 → embouteillage s'intensifie      [LSTM met à jour c_t]
  07:30 → trafic dense                    [LSTM garde le contexte]
  07:45 → toujours dense                  [LSTM garde le contexte]
  08:00 → INPUT GATE : "toujours bouchon" [LSTM utilise c_t]
  08:05 → PRÉDICTION : "vitesse faible"   ✅
```

Un RNN simple aurait oublié l'embouteillage de 7h00.
Le LSTM non, grâce à sa mémoire longue `c_t`.

---

## 6. Le prétraitement des données

Le prétraitement = transformer les données brutes en quelque chose que le modèle peut comprendre.

C'est souvent **80% du travail réel** en machine learning.

### Étape 1 : Chargement et filtrage

On charge le fichier compressé et on garde seulement les **320 capteurs** de notre benchmark.

```
AVANT : 1,149,408 lignes (tous les 3991 capteurs)
APRÈS :    92,160 lignes (320 capteurs × 288 timesteps)
```

### Étape 2 : Pivot en matrice 2D

On transforme le format "liste de lignes" en matrice.

```
AVANT (format liste) :
╔════════════════════╦═══════════╦═══════════╦════════════╗
║ Timestamp          ║ StationID ║ Avg_Speed ║ Total_Flow ║
╠════════════════════╬═══════════╬═══════════╬════════════╣
║ 01/01/2022 00:00   ║ 400001    ║ 71.8      ║ 69         ║
║ 01/01/2022 00:00   ║ 400017    ║ 68.1      ║ 73         ║
║ 01/01/2022 00:05   ║ 400001    ║ 70.2      ║ 72         ║
║ 01/01/2022 00:05   ║ 400017    ║ 67.9      ║ 71         ║
╚════════════════════╩═══════════╩═══════════╩════════════╝

APRÈS (format matrice - speed_pivot) :
╔══════════════════╦════════╦════════╦═════╗
║ Timestamp        ║ 400001 ║ 400017 ║ ... ║
╠══════════════════╬════════╬════════╬═════╣
║ 00:00            ║ 71.8   ║ 68.1   ║ ... ║
║ 00:05            ║ 70.2   ║ 67.9   ║ ... ║
║ 00:10            ║ 69.5   ║ 67.2   ║ ... ║
║ ...              ║ ...    ║ ...    ║ ... ║
╚══════════════════╩════════╩════════╩═════╝

Résultat : matrice 288 × 320
```

On fait la même chose pour le débit → deux matrices 288×320.

### Étape 3 : Normalisation (Z-Score)

**Problème :** les vitesses vont de 0 à ~80 mph, les débits de 0 à ~300 véhicules.
Des échelles si différentes perturbent l'entraînement — le modèle va sur-pondérer les grandes valeurs.

**Solution :** Normalisation avec Z-Score
> Et pourquoi ce n'est pas **MinMax** ?! 
```
	- Z-Score vs Min-Max
  - **Min-Max**: Squiches everthing to [0,1]
  `x_norm = (x - x_min) / (x_max - x_min)`

  - **Z-Score**: Centers around mean, scales by standard deviation
  `x_norm = (x - mean) / std`

  Traffic flow can have large peaks; Min-Max is sensitive to extreme values and can compress most normal values into a narrow range, which often hurts learning.(-> in other words: Imagine a crash caused the vehicle to have an extreme value, this will influence the entire scale (because this is the x_max), contrary to Z-Score which dosen't get influenced by outlier
  )
```

> On garde les "scalers" (speed_scaler, flow_scaler) pour pouvoir faire l'opération inverse à la fin et retrouver les vraies valeurs en mph.

### Étape 4 : Combinaison des features

On combine les deux matrices (vitesse + débit) en un seul tableau 3D :

```
data.shape = (288, 320, 2)
              ↑    ↑    ↑
         timesteps sensors features
                         (0=speed, 1=flow)
```

### Étape 5 : Fenêtres glissantes (Sliding Windows)

C'est l'étape **la plus importante** pour préparer les données d'un LSTM.

On découpe les données en séquences avec une fenêtre qui glisse :

```
SEQ_LEN = 12  (12 × 5min = 1 heure d'historique)

      ←── 12 timesteps ──→  prédit
      [t0,t1,t2,...,t11]  → t12    (séquence 1)
         [t1,t2,...,t12]  → t13    (séquence 2)
            [t2,...,t13]  → t14    (séquence 3)
            ...
```

**Résultat :**
```
X.shape = (276, 12, 320, 2)
           ↑    ↑    ↑   ↑
        nb_séq timestep sensors features

y.shape = (276, 320, 2)
           ↑    ↑    ↑
        nb_séq sensors features
```

On a 276 séquences car : 288 timesteps - 12 (SEQ_LEN) = 276.

### Étape 6 : Reshape pour le LSTM

Le LSTM de PyTorch attend une entrée 3D : `(batch, seq_len, features)`

On aplatie les dimensions sensors × features :

```
AVANT reshape :  (276, 12, 320, 2)
APRÈS reshape :  (276, 12, 640)     ← 320×2 = 640
```

### Étape 7 : Split Train / Test

```
80% → train : 220 séquences  (le modèle apprend dessus)
20% → test  :  56 séquences  (on évalue dessus, jamais vues pendant l'entraînement)
```

> C'est comme préparer un étudiant avec des exercices (train) et l'évaluer avec un examen différent (test). Si les deux scores sont proches, le modèle a vraiment appris — il ne fait pas que mémoriser.

### Étape 8 : Conversion en Tenseurs PyTorch

PyTorch (notre framework de deep learning) ne travaille pas avec des tableaux NumPy.
Il travaille avec des **Tenseurs** — le même concept, mais optimisé pour le calcul.

```python
X_train_t = torch.FloatTensor(X_train)  # numpy array → tenseur PyTorch
```

---

## 7. L'architecture du modèle

### Vue d'ensemble

```
Entrée : (batch=32, seq_len=12, features=640)
    ↓
LSTM Layer 1 (640 → 128 neurones)
    ↓
LSTM Layer 2 (128 → 128 neurones)
    ↓
Prendre seulement le dernier timestep (t=12)
    ↓
Fully Connected Layer (128 → 640)
    ↓
Sortie : (batch=32, 640)
         = 320 vitesses prédites + 320 débits prédits
```

### Les paramètres

```
INPUT_SIZE  = 640   → 320 capteurs × 2 features
HIDDEN_SIZE = 128   → taille de la mémoire interne du LSTM
NUM_LAYERS  = 2     → 2 LSTMs empilés (le 2e raffine le 1er)
OUTPUT_SIZE = 640   → même chose que l'entrée
DROPOUT     = 0.2   → désactive 20% des neurones aléatoirement
                      pour éviter la mémorisation (overfitting)
```

### Pourquoi 2 couches LSTM ?

```
LSTM Layer 1 : apprend les patterns de bas niveau
               (ex: "la vitesse monte le matin")

LSTM Layer 2 : apprend les patterns de haut niveau
               (ex: "après une montée, il y a souvent un bouchon")
```

### Pourquoi prendre le dernier timestep ?

```
LSTM traite la séquence un pas à la fois :

  t=1  → h1 (mémoire partielle)
  t=2  → h2 (mémoire enrichie)
  ...
  t=12 → h12 (mémoire COMPLÈTE de toute la séquence)

On prend h12 car il contient l'information de TOUS les timesteps précédents.
```

### Pourquoi une couche Dense (Fully Connected) à la fin ?

La sortie du LSTM est de taille 128. On doit prédire 640 valeurs.
La couche Dense fait cette transformation linéaire : 128 → 640.

### Total des paramètres : 608,896

Ce sont les poids que l'entraînement va ajuster.
C'est relativement petit — certains modèles en ont des milliards.

---

## 8. L'entraînement

### Les concepts clés

#### Loss function (Fonction de perte) — MSELoss

La loss mesure **à quel point la prédiction est mauvaise**.

On utilise MSE = Mean Squared Error :

```
MSE = (1/n) × Σ (prédit_i - réel_i)²

Exemple :
  Prédiction : [72, 68, 75]
  Réalité    : [71, 70, 73]
  Erreurs    : [ 1, -2,  2]
  Carrés     : [ 1,  4,  4]
  MSE        : (1 + 4 + 4) / 3 = 3.0
```

On prend le carré pour deux raisons :
- Éliminer les négatifs
- Pénaliser plus les grosses erreurs

#### Optimizer — Adam

L'optimizer ajuste les poids après chaque batch pour **réduire la loss**.

Adam est une version améliorée de la descente de gradient — il adapte automatiquement le learning rate pour chaque paramètre.

```
Learning rate = 0.001
→ C'est la taille du "pas" lors de la mise à jour des poids.
→ Trop grand : le modèle saute par-dessus la solution optimale
→ Trop petit : l'entraînement est trop lent
→ 0.001 est une valeur standard qui marche bien dans la plupart des cas
```

#### Epoch et Batch

```
EPOCH = 1 passage complet sur TOUTES les données d'entraînement
        On fait 50 epochs en tout.

BATCH = sous-ensemble de données traité en une seule fois
        Batch size = 32 séquences

Pourquoi des batches ?
→ Charger toutes les 220 séquences d'un coup = lent et gourmand en mémoire
→ On divise en batches de 32, on met à jour les poids à chaque batch
→ Plus rapide, résultats souvent meilleurs
```

### La boucle d'entraînement étape par étape

```
Pour chaque epoch (50 fois) :
│
├── Mélanger les données aléatoirement (torch.randperm)
│   → Évite que le modèle mémorise l'ordre
│
├── Pour chaque batch de 32 séquences :
│   │
│   ├── 1. optimizer.zero_grad()
│   │      → Remettre les gradients à 0 (sinon ils s'accumulent)
│   │
│   ├── 2. output = model(X_batch)
│   │      → Passer les données dans le modèle (forward pass)
│   │      → Obtenir les prédictions
│   │
│   ├── 3. loss = criterion(output, y_batch)
│   │      → Calculer l'erreur entre prédictions et réalité
│   │
│   ├── 4. loss.backward()
│   │      → Propager l'erreur en arrière (backpropagation)
│   │      → Calculer le gradient de chaque poids
│   │
│   └── 5. optimizer.step()
│          → Mettre à jour les poids selon les gradients
│
└── Calculer la loss sur le jeu de test (sans modifier les poids)
    → Permet de surveiller si le modèle généralise bien
```

### Ce qu'on a observé

```
Epoch 10 | Train: 0.0127 | Test: 0.0137  → le modèle apprend vite
Epoch 20 | Train: 0.0094 | Test: 0.0180  → continue à s'améliorer
Epoch 30 | Train: 0.0060 | Test: 0.0199  → train loss descend encore
Epoch 40 | Train: 0.0053 | Test: 0.0180  → test loss se stabilise
Epoch 50 | Train: 0.0049 | Test: 0.0167  → convergence atteinte ✅
```

La train loss descend continuellement → le modèle apprend.
La test loss se stabilise autour de 0.017 → le modèle généralise.
L'écart entre les deux est faible → **pas d'overfitting**.

> **Overfitting** = quand le modèle mémorise les données d'entraînement au lieu d'apprendre les vrais patterns. Symptôme : train loss très basse, test loss élevée.

---

## 9. L'évaluation

### Dénormalisation

Avant de calculer les métriques, on reconvertit les prédictions en vraies unités :

```
valeur_réelle = valeur_normalisée × (max - min) + min

Exemple :
  Prédit normalisé : 0.875
  → 0.875 × 80 = 70 mph  ✅
```

### MAE — Mean Absolute Error

```
MAE = moyenne de |prédit - réel|

C'est l'erreur moyenne en unités réelles.
→ MAE speed = 0.81 mph signifie qu'en moyenne,
  notre prédiction est à 0.81 mph de la vraie valeur.
```

### RMSE — Root Mean Squared Error

```
RMSE = √( moyenne de (prédit - réel)² )

Pénalise plus les grandes erreurs que MAE.
→ RMSE speed = 1.67 mph  
→ Si RMSE >> MAE, il y a des pics d'erreur importants.
```

### Nos résultats

```
╔═══════════════╦══════════════════╦══════════════════╗
║ Métrique      ║ Vitesse          ║ Débit            ║
╠═══════════════╬══════════════════╬══════════════════╣
║ MAE           ║ 0.81 mph    ✅   ║ 28.38 veh   ⚠️   ║
║ RMSE          ║ 1.67 mph    ✅   ║ 37.63 veh   ⚠️   ║
╚═══════════════╩══════════════════╩══════════════════╝
```

**Vitesse :** excellente précision. Erreur < 1 mph en moyenne.

**Débit :** précision correcte mais moins bonne.
Pourquoi ? Le débit varie plus brusquement (une voiture = +1 d'un coup),
alors que la vitesse change plus progressivement.

**Limite principale :** on n'a qu'**une seule journée** de données.
Un vrai modèle de production serait entraîné sur des semaines ou des mois.
Avec plus de données, les métriques seraient bien meilleures.

---

## 10. Structure du code

```
rnn-traffic/
│
├── data/                          ← fichiers bruts du dataset
│   ├── adj_mx_bay.pkl
│   ├── d04_text_meta_2021_10_16.txt
│   ├── d04_text_station_5min_2022_01_01.txt.gz
│   ├── graph_sensor_locations_bay.csv
│   └── process.py
│
├── notebooks/
│   └── 01_exploration.ipynb       ← exploration initiale des données
│
├── src/                           ← code source du projet
│   ├── config.py                  ← tous les paramètres centralisés
│   ├── preprocess.py              ← chargement et préparation des données
│   ├── model.py                   ← architecture du réseau LSTM
│   ├── train.py                   ← boucle d'entraînement
│   ├── evaluate.py                ← calcul des métriques
│   └── visualize.py               ← génération des graphiques
│
├── results/                       ← graphiques générés
│   ├── loss_curve.png             ← courbe de loss pendant l'entraînement
│   ├── predictions.png            ← prédictions vs valeurs réelles
│   └── error_distribution.png    ← distribution des erreurs
│
└── main.py                        ← point d'entrée, orchestre tout
```

### Rôle de chaque fichier

#### `config.py`
Centralise tous les hyperparamètres du projet.
Si tu veux changer la taille du LSTM ou le nombre d'epochs,
tu modifies **uniquement ce fichier** et tout le reste s'adapte.

```python
SEQ_LEN     = 12    # 1 heure d'historique
HIDDEN_SIZE = 128   # taille de la mémoire LSTM
EPOCHS      = 50    # nombre de passages sur les données
BATCH_SIZE  = 32    # séquences traitées en parallèle
LR          = 0.001 # vitesse d'apprentissage
```

#### `preprocess.py`
Toute la logique de transformation des données.
Entrée : fichiers bruts → Sortie : tenseurs PyTorch prêts à l'emploi.

Fonctions principales :
- `load_adjacency()` → charge les 325 IDs de capteurs
- `load_traffic_data()` → charge et filtre les données brutes
- `build_matrices()` → pivot en matrices 2D
- `normalize()` → normalisation 0-1
- `create_sequences()` → fenêtres glissantes
- `split_and_tensorize()` → train/test split + conversion tenseurs

#### `model.py`
Définit l'architecture du réseau LSTM.
C'est une classe Python qui hérite de `nn.Module` (la classe de base PyTorch).

#### `train.py`
Contient la boucle d'entraînement complète.
Retourne les listes de losses pour tracer la courbe d'apprentissage.

#### `evaluate.py`
Calcule MAE et RMSE en unités réelles (après dénormalisation).
Retourne un dictionnaire avec toutes les métriques et les tableaux de prédictions.

#### `visualize.py`
Génère 3 graphiques et les sauvegarde dans `results/` :
- `loss_curve.png` → courbe d'apprentissage
- `predictions.png` → prédictions vs réalité pour un capteur
- `error_distribution.png` → histogramme des erreurs

#### `main.py`
Le chef d'orchestre. Il appelle toutes les fonctions dans le bon ordre.
C'est le seul fichier qu'on lance : `python main.py`

---

## 11. Résultats finaux

### Métriques

```
Speed MAE  : 0.81 mph  → erreur moyenne < 1 mph        ✅
Speed RMSE : 1.67 mph                                   ✅
Flow  MAE  : 28.38 veh → erreur moyenne ~28 véhicules   ⚠️
Flow  RMSE : 37.63 veh                                  ⚠️
```

### Graphiques générés

**loss_curve.png** → montre que le modèle a bien appris (loss descend)

**predictions.png** → montre les prédictions vs valeurs réelles pour un capteur

**error_distribution.png** → histogramme centré en 0 = pas de biais systématique

### Limitations et améliorations possibles

```
Limitation 1 : Une seule journée de données
→ Amélioration : utiliser plusieurs semaines/mois de données

Limitation 2 : On ne tient pas compte des relations entre capteurs
→ Amélioration : utiliser un Graph Neural Network (GNN) avec adj_mx_bay.pkl

Limitation 3 : Architecture simple
→ Amélioration : tester des architectures plus complexes (Transformer, etc.)

Limitation 4 : CPU seulement
→ Amélioration : utiliser un GPU pour entraîner plus vite et sur plus de données
```

---

## Résumé en une phrase

> On a pris les mesures brutes de 320 capteurs routiers californiens,
> on les a transformées en séquences temporelles de 1 heure,
> on a entraîné un réseau LSTM à reconnaître les patterns du trafic,
> et le modèle prédit maintenant la vitesse avec une erreur moyenne de **0.81 mph** et le débit avec une erreur de **28 véhicules**. 🎯

---

*Documentation rédigée par : Ayyoub EL KOURI, Yassine EL BARNI, Taha HAMMADATE, Hafsa OUAZRHOU*
*Année universitaire : 2025/2026*
