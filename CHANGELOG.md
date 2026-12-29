# Changelog

## Non publié

- La somnolence est de nouveau bien détectée quand la tête penche (#27)
- `regler.py` adapte les seuils à son visage (#27)
- Nouveau modèle d'expressions : la colère est reconnue 78 fois sur 100 sur KDEF, contre 24 avant (#23)
- Détection des bâillements, avec ou sans la main devant la bouche (#22)
- Alerte quand on s'endort et que la tête tombe, même si le visage sort du champ (#19)
- Baisser la tête en étant réveillé ne déclenche plus rien, et une tête un peu penchée est acceptée (#21)
- La touche D affiche les mesures à l'écran (#21)
- Le bip est suivi d'une voix qui dit « État de somnolence constaté » (#19)
- Le téléchargement des modèles affiche son avancement, et Ctrl+C l'arrête proprement (#17)

## 1.0.0 (29 décembre 2026)

Première version publiée.

- Détection et suivi des visages
- Reconnaissance de 7 expressions
- Alerte quand les yeux restent fermés plus d'une seconde et demie
- Reconnaissance des personnes enregistrées, avec leur accord
- Script d'évaluation avec matrice de confusion

Bug corrigé avant la publication : l'alerte ne partait pas quand la mesure des yeux tremblait autour du seuil (#11).
