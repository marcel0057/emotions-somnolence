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
| `python -m pytest` | lancer les tests (`pip install pytest` avant) |
