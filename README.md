# Émotions et somnolence à la webcam

Ce programme lit l'expression d'un visage en direct (joie, tristesse, colère, peur, dégoût, surprise ou neutre) et donne l'alerte quand la personne garde les yeux fermés plus d'une seconde et demie, tête droite ou baissée : trois bips, puis une voix qui dit « État de somnolence constaté ». Il signale aussi les bâillements, même avec la main devant la bouche. Il peut aussi reconnaître les personnes qui ont accepté d'être enregistrées.

Tout se passe sur le PC, sans carte graphique et sans envoyer d'image sur Internet.

## Installation

Il faut Python 3.11 ou 3.12 (MediaPipe 0.10.21 n'existe pas pour les versions suivantes). Sous Windows, place le projet dans un dossier dont le chemin ne contient pas d'accent.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python demo.py
```

Les trois modèles (55 Mo) se téléchargent au premier lancement et leur empreinte SHA-256 est vérifiée.

Regarde la caméra la tête droite et les yeux ouverts pendant les trois premières secondes : c'est le calibrage. `C` le relance, `D` affiche les mesures, `Q` quitte.

## Commandes

| Commande | Effet |
|---|---|
| `python demo.py` | démo avec la webcam |
| `python demo.py --source video.mp4 --sortie resultat.mp4` | même chose sur une vidéo |
| `python regler.py` | adapter les seuils à son visage, guidé par une voix (une minute) |
| `python enregistrer_visage.py Marcel` | apprendre à reconnaître quelqu'un |
| `python evaluer.py chemin/images` | scores et matrice de confusion sur des images classées |
| `python -m pytest` | lancer les tests (`pip install pytest` avant) |

## Fonctionnement

1. YuNet trouve les visages et cinq points de repère (yeux, nez, coins de la bouche).
2. Chaque visage est découpé dans un carré et tourné pour que les yeux soient à l'horizontale.
3. Un EfficientNet-B0 donne une probabilité pour chacune des sept expressions, cinq fois par seconde. Une moyenne sur une demi-seconde évite que l'étiquette clignote, et sous 40 % le programme affiche « incertain ».
4. MediaPipe place des points sur les paupières. Le rapport entre la hauteur et la largeur de l'œil (EAR) chute quand il se ferme.
5. Deux autres points, le front et le menton, donnent l'inclinaison de la tête.

Pour la somnolence, le seuil dépend de chaque personne. Le programme mesure l'ouverture normale des yeux au départ, la corrige ensuite en continu, et les considère fermés sous 55 % de cette valeur et rouverts au-dessus de 65 %. Il suit aussi la part du temps passée les yeux fermés sur une minute (PERCLOS), un signe de fatigue. Les durées sont comptées en secondes, donc le résultat ne dépend pas de la vitesse du PC.

Baisser la tête ne suffit pas : on le fait tout le temps en étant réveillé. Au-delà de 20°, les paupières descendent parce qu'on regarde vers le bas : le seuil passe peu à peu de 55 à 45 %, et si les yeux ne sont pas nettement fermés, il faut attendre deux secondes et demie. Si le visage disparaît alors que la tête tombait les yeux déjà fermés, l'alerte continue jusqu'à son retour, 20 secondes au maximum.

### Bâillements

Bouche visible, un bâillement est une bouche grande ouverte pendant au moins une seconde. En parlant, elle ne s'ouvre que par petits coups.

Quand la main couvre la bouche, MediaPipe place les lèvres comme si elles étaient fermées. Le programme cherche donc une main sur la bouche, puis un de ces deux signes : la bouche commençait à s'ouvrir juste avant, ou les yeux se plissent. Une main posée là pour réfléchir ne déclenche rien.

Au troisième bâillement en cinq minutes, l'état passe à « fatigué » et l'alerte de somnolence est lancée.

### Réglage personnel

Des lunettes, l'éclairage ou la position de la caméra changent les mesures. `python regler.py` demande de garder les yeux ouverts puis fermés, tête droite puis baissée, et place chaque seuil à mi-chemin. Le résultat va dans `reglages/`, un dossier exclu de Git qui ne contient que des nombres. Le supprimer remet les valeurs par défaut.

### Résultats

Sur 16 enregistrements annotés de conducteurs (49 minutes, mesures tirées du jeu de données DMD), le programme retrouve 63 des 65 fermetures de plus d'une seconde et demie, avec 1 fausse alerte. La première version en retrouvait 50, avec 47 fausses alertes. Une version intermédiaire était trop stricte dès que la tête penchait et n'en retrouvait plus que 47 : j'avais mesuré la règle des yeux sans celle de la tête. Pour les bâillements bouche visible, il en trouve 36 sur 38, avec 1 erreur. Avec la main, je n'ai que les mesures du visage et pas les images, donc la main a été simulée : 33 sur 36 si elle est vue 60 % du temps.

Les réglages ont été choisis sur ces mêmes enregistrements, donc le résultat sera sans doute un peu moins bon ailleurs.

```
vigie/
  visages.py      détection, recadrage, suivi d'une image à l'autre
  emotions.py     classification et lissage
  somnolence.py   yeux fermés, tête baissée, calibrage
  baillement.py   bouche ouverte, main devant la bouche
  alerte.py       messages vocaux
  reglages.py     seuils personnels
  identite.py     reconnaissance des personnes enregistrées
  analyse.py      assemblage et dessin
```

## Modèles utilisés

Les réseaux de neurones sont pré-entraînés. Le projet porte sur ce qu'il y a autour : le recadrage, le suivi, le lissage, la détection de somnolence, l'évaluation et les tests.

| Modèle | Rôle | Licence |
|---|---|---|
| [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) | détection | MIT |
| [EfficientNet-B0, HSEmotion](https://github.com/HSE-asavchenko/face-emotion-recognition) | expressions | Apache 2.0 |
| [SFace](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface) | identité | Apache 2.0 |
| [MediaPipe Face Mesh](https://github.com/google-ai-edge/mediapipe) | paupières, lèvres, inclinaison | Apache 2.0 |
| [MediaPipe Hands](https://github.com/google-ai-edge/mediapipe) | main devant la bouche | Apache 2.0 |

J'ai d'abord utilisé le MobileFaceNet d'OpenCV Zoo, mais il ne reconnaissait presque jamais la colère. Comparaison sur KDEF, un jeu de photos prises en studio (2 934 photos pour l'ancien modèle, une sur deux pour le nouveau) :

| | MobileFaceNet | EfficientNet-B0 |
|---|---|---|
| Bonnes réponses | 66 % | 85 % |
| Colère reconnue | 24 % | 78 % |
| Peur reconnue | 4 % | 60 % |

Devant une webcam, le score sera plus bas. `evaluer.py` permet de le mesurer sur ses propres images.

Les messages du dossier `sons` sont une voix de synthèse, générée avec [Piper](https://github.com/OHF-Voice/piper1-gpl) et la voix française SIWIS (CC BY 4.0).

## Limites

- La peur est souvent prise pour de la surprise, et la colère parfois pour du dégoût.
- Le modèle lit une expression, pas ce que la personne ressent. On peut sourire en étant triste.
- Il se trompe plus souvent de profil, dans le noir ou avec un visage en partie caché, et ses erreurs peuvent varier selon l'âge ou la couleur de peau.
- Lire longtemps sur son téléphone, les paupières très basses, peut encore ressembler à des yeux fermés.
- Des lunettes de soleil rendent la détection de somnolence inutilisable.
- C'est un projet d'étude. Il ne doit pas servir à surveiller un conducteur.
- Les empreintes des visages sont des données biométriques. Elles restent dans `visages/`, un dossier exclu de Git, et il suffit de supprimer un fichier pour oublier quelqu'un.

## Référence

T. Soukupová et J. Čech, *Real-Time Eye Blink Detection using Facial Landmarks*, 2016.
