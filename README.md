# 🏠 Prédiction du prix d'une nuitée Airbnb — Bordeaux, Lyon, Paris, Pays Basque

Projet IA/ML : proposer **le bon prix pour un nouveau logement** sur Airbnb, le plus proche possible
du prix affiché sur la plateforme.

## 🚀 Tester l'application en 1 clic (Google Colab)

[![Ouvrir dans Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rimou2002/airbnb-prix-france/blob/main/notebook/lancer_application.ipynb)

1. Cliquer sur le bouton ci-dessus, puis **Exécution → Tout exécuter** (processeur standard, pas besoin de GPU).
2. Ouvrir l'un des deux liens affichés : **lien 1 (Cloudflare)** dans n'importe quel navigateur, ou **lien 2 (Colab)** dans le même navigateur, connecté au même compte Google.

- ⏳ Si le lien 1 affiche « Ce site est inaccessible », attendre **30 secondes à 2 minutes** puis actualiser : un nouveau lien met un peu de temps à être connu sur Internet. En attendant, utiliser le lien 2.
- ⏳ Le premier clic sur « Estimer le prix » prend **1 à 2 minutes** (téléchargement des modèles texte et photo). Les suivants sont rapides.
- 🧪 Annonces de test avec leur prix réel : [tests/fiche_tests.md](tests/fiche_tests.md)

Notebook complet du projet (collecte → modèles, avec tous les résultats) :
[![Ouvrir dans Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rimou2002/airbnb-prix-france/blob/main/notebook/airbnb_prix_france.ipynb)

## Résultats (jeu de test : annonces jamais vues pendant l'entraînement)

| Modèle | Erreur moyenne (MAE) | R² | Erreur médiane |
|---|---|---|---|
| LightGBM complet + texte + photo | 52.0 € | 0.763 | 15.5 % |
| LightGBM complet | 53.3 € | 0.757 | 16.1 % |
| LightGBM complet + voisins | 53.5 € | 0.756 | 16.2 % |
| LightGBM nouveau + texte + photo | 60.9 € | 0.674 | 18.2 % |
| LightGBM nouveau + photo | 61.2 € | 0.669 | 18.4 % |
| LightGBM nouveau + texte | 62.1 € | 0.668 | 18.7 % |
| LightGBM nouveau + voisins | 63.1 € | 0.661 | 19.2 % |
| LightGBM nouveau logement | 63.2 € | 0.660 | 19.1 % |
| LR multiple Ridge (toutes variables) | 75.8 € | 0.523 | 23.5 % |
| LR multiple (8 variables) | 87.2 € | 0.219 | 26.9 % |
| LR simple (voyageurs) | 110.1 € | 0.151 | 37.7 % |

**Modèle utilisé par l'application : « LightGBM nouveau + texte + photo »** (uniquement des informations
connues avant la mise en ligne d'un logement). Détail par ville :

| Ville | MAE | R² | Erreur médiane |
|---|---|---|---|
| Toutes | 60.9 € | 0.674 | 18.2 % |
| Bordeaux | 30.5 € | 0.746 | 16.4 % |
| Lyon | 27.1 € | 0.609 | 16.1 % |
| Paris | 73.1 € | 0.625 | 18.7 % |
| Pays Basque | 47.6 € | 0.769 | 18.4 % |

### Test de l'application sur 3 annonces du jeu de test

| Annonce | Prix réel | Prix prédit | Erreur |
|---|---|---|---|
| Paris, appartement économique (location longue durée) | 116 € | 113 € | 2.6 % |
| Paris, appartement haut de gamme (Le Marais) | 495 € | 431 € | 13 % |
| Pays Basque, studio vue mer (Biarritz) | 166 € | 149 € | 10 % |

## Démarche

1. **Collecte** : tous les `listings.csv.gz` d'Inside Airbnb pour les 4 zones et toutes les dates disponibles
   (déc. 2025, mars, juin, sept. 2026) + `calendar` et `reviews`.
2. **Prétraitement** : sélection des colonnes, doublons, valeurs manquantes (médiane à capacité égale),
   conversion des types (prix, booléens, pourcentages, dates).
3. **Analyse descriptive** : distribution des prix, prix par ville, capacité, saison, carte des prix.
4. **Recodage** : distance au centre, 80 équipements, mots-clés, type de bien regroupé.
5. **Données externes** : DVF (prix du m² des ventes voisines), INSEE Filosofi (revenus au carreau de 200 m),
   OpenStreetMap (transports, plages, lieux touristiques, restaurants), vacances scolaires et jours fériés.
6. **Valeurs aberrantes** : méthode IQR sur log(prix), **ville par ville**.
7. **Séparation train/test par annonce** (une même annonce apparaît à plusieurs dates : un découpage
   aléatoire provoquerait une fuite).
8. **Modèles** : régression linéaire simple → multiple → Ridge → LightGBM, puis ajout du texte
   (sentence-transformers multilingue) et de la photo (CLIP).
9. **Deux modèles** : « complet » (avec avis et réservations) et « nouveau logement » (pour l'application).

## Structure

```
app/            application Streamlit (app.py, features.py, modèle, tables de référence)
notebook/       notebook Colab complet (collecte → modèles)
reports/        figures et tableau des résultats
tests/          fiche de test de l'application
slides/         présentation
```

## Lancer l'application

```bash
cd app
pip install -r requirements.txt
streamlit run app.py
```

Au premier calcul, l'application télécharge les modèles texte et photo (≈ 1 Go).

## Limites

- Les fichiers de décembre 2025 n'ont pas de prix : l'entraînement couvre mars, juin et septembre.
- Les prix très élevés sont légèrement sous-estimés (effet classique des modèles par arbres).
- Le prix affiché n'est pas forcément le prix payé (réductions, frais de ménage).

## Sources et licences

- [Inside Airbnb](https://insideairbnb.com/get-the-data/) — CC BY 4.0
- [DVF géolocalisées](https://www.data.gouv.fr/datasets/demandes-de-valeurs-foncieres-geolocalisees) — Licence Ouverte
- [INSEE Filosofi 2021, carreaux de 200 m](https://www.insee.fr/fr/statistiques/8735162)
- [OpenStreetMap](https://www.openstreetmap.org/copyright) — ODbL
- Calendrier scolaire (Éducation nationale) et jours fériés (data.gouv.fr)
