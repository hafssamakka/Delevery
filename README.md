# Eco-Delevery
#  Dashboard Livraison

Ce projet est un pipeline de data science pour Eco-Delivery, analysant les performances de livraison et prédisant les temps de livraison à l'aide de modèles d'apprentissage automatique.

## Objectif

Analyser les délais de livraison et identifier les facteurs influents :

* trafic
* météo
* distance
* heure

## Fonctionnalités

* Analyse exploratoire des données (EDA)
* Prétraitement et ingénierie des features
* Modélisation prédictive avec Random Forest
* Évaluation des performances du modèle
* Recommandations opérationnelles pour optimiser les livraisons

## Lancer le projet

```bash
pip install -r requirements.txt
jupyter notebook pipeline_model.ipynb
```

## Fichiers du Projet

- **livraison.ipynb** : Notebook Jupyter pour l'exploration initiale des données de livraison. Inclut le chargement des données, le nettoyage, l'ingénierie des features (comme la création de zones de livraison) et des statistiques descriptives de base.

- **livraison.py** : Script Python pour une application Streamlit interactive. Fournit un dashboard pour analyser les performances de livraison avec des visualisations, des KPIs et des filtres pour explorer les données.

- **pipeline_model.ipynb** : Notebook principal du pipeline de data science. Couvre l'analyse exploratoire approfondie, le prétraitement avancé, la construction et l'évaluation d'un modèle de prédiction du temps de livraison (Random Forest), ainsi que des recommandations pour optimiser les opérations d'Eco-Delivery.

- **train.csv** : Jeu de données d'entraînement contenant les informations sur les livraisons (trafic, météo, distances, etc.).

- **requirements.txt** : Liste des dépendances Python nécessaires pour exécuter le projet.
