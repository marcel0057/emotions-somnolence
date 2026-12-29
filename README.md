# Émotions et somnolence à la webcam

Ce programme lit l'expression d'un visage en direct (joie, tristesse, colère, peur, dégoût, surprise ou neutre) et sonne quand la personne garde les yeux fermés plus d'une seconde et demie. Il peut aussi reconnaître les personnes qui ont accepté d'être enregistrées.

Tout se passe sur le PC, sans carte graphique et sans envoyer d'image sur Internet.

## Installation

Il faut Python 3.11 ou 3.12 (MediaPipe 0.10.21 n'existe pas pour les versions suivantes). Sous Windows, place le projet dans un dossier dont le chemin ne contient pas d'accent.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python demo.py
```

Les trois modèles (44 Mo) se téléchargent au premier lancement et leur empreinte SHA-256 est vérifiée.

Regarde la caméra les yeux ouverts pendant les trois premières secondes : c'est le calibrage. `C` le relance, `Q` quitte.

## Commandes

| Commande | Effet |
|---|---|
| `python demo.py` | démo avec la webcam |
| `python demo.py --source video.mp4 --sortie resultat.mp4` | même chose sur une vidéo |
| `python enregistrer_visage.py Marcel` | apprendre à reconnaître quelqu'un |
| `python evaluer.py chemin/images` | scores et matrice de confusion sur des images classées |
| `python -m pytest` | lancer les tests (`pip install pytest` avant) |

## Fonctionnement

1. YuNet trouve les visages et cinq points de repère (yeux, nez, coins de la bouche).
2. Chaque visage est redressé sur un gabarit de 112 x 112 pixels.
3. Un MobileFaceNet donne une probabilité pour chacune des sept expressions. Une moyenne sur une demi-seconde évite que l'étiquette clignote, et sous 45 % le programme affiche « incertain ».
4. MediaPipe place des points sur les paupières. Le rapport entre la hauteur et la largeur de l'œil (EAR) chute quand il se ferme.

Pour la somnolence, le seuil dépend de chaque personne. Le programme mesure l'ouverture normale des yeux, puis les considère fermés sous 70 % de cette valeur et rouverts au-dessus de 80 %. Il suit aussi la part du temps passée les yeux fermés sur une minute (PERCLOS), un signe de fatigue. Les durées sont comptées en secondes, donc le résultat ne dépend pas de la vitesse du PC.

```
vigie/
  visages.py      détection, alignement, suivi d'une image à l'autre
  emotions.py     classification et lissage
  somnolence.py   ouverture des yeux, calibrage, alerte
  identite.py     reconnaissance des personnes enregistrées
  analyse.py      assemblage et dessin
```

## Modèles utilisés

Les réseaux de neurones sont pré-entraînés. Le projet porte sur ce qu'il y a autour : l'alignement, le suivi, le lissage, la détection de somnolence, l'évaluation et les tests.

| Modèle | Rôle | Licence |
|---|---|---|
| [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) | détection | MIT |
| [MobileFaceNet, Progressive Teacher](https://github.com/opencv/opencv_zoo/tree/main/models/facial_expression_recognition) | expressions | Apache 2.0 |
| [SFace](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface) | identité | Apache 2.0 |
| [MediaPipe Face Mesh](https://github.com/google-ai-edge/mediapipe) | paupières | Apache 2.0 |

OpenCV Zoo annonce 88,27 % de bonnes réponses sur RAF-DB pour le modèle d'expressions. Ce score n'a pas été remesuré ici. `evaluer.py` permet de le faire sur ses propres images.

## Limites

- Le modèle lit une expression, pas ce que la personne ressent. On peut sourire en étant triste.
- Il se trompe plus souvent de profil, dans le noir ou avec un visage en partie caché, et ses erreurs peuvent varier selon l'âge ou la couleur de peau.
- Des lunettes de soleil rendent la détection de somnolence inutilisable.
- C'est un projet d'étude. Il ne doit pas servir à surveiller un conducteur.
- Les empreintes des visages sont des données biométriques. Elles restent dans `visages/`, un dossier exclu de Git, et il suffit de supprimer un fichier pour oublier quelqu'un.

## Référence

T. Soukupová et J. Čech, *Real-Time Eye Blink Detection using Facial Landmarks*, 2016.
