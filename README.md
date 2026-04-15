
# DB et ORM
Les caractéristiques urbaines, environnementales et socio-économiques d’une zone influencent significativement la valeur médiane des logements.

## MERISE impose :
 - Une entité = un concept métier
 - Une clé primaire fonctionnelle
 - Relations explicites avec cardinalités

## RGPD
### Variable B: proportion de résidents issus d’un groupe démographique particulier
 **Exclue**  car ne respecte pas  les principes éthiques et réglementaires européens (RGPD)
Non indispensable à la performance prédictive

### Autres data
ne sont pas des données personnelles directes ou indirectes.

## Strucure DB

ZONE(id_zone PK, nom_zone,  ville,  annee_observation): certains champs n'existent pas mais si rajout de données futures, ou dans le temps, ou de villes de la banlieue, 
CARACTERESTIQUES_HABITAT(  id_caracteristiques PK,  rm,  age,  medv,  id_zone FK)
ENVIRONNEMENT_URBAIN(  id_environnement PK,  crim,  nox,  chas,  dis,  rad,  id_zone FK)
STRUCTURE_TERRITORIALE(  id_structure PK,  zn,  indus,  id_zone FK)
CONTEXTE_SOCIO_ECO(  id_socio PK,  ptratio,  lstat,  tax,  id_zone FK)

## Creation DB
Dans le repertoire /data
fichier create_db.py basé sur les modèles dans models.py pour creer la DB

Import csv avec  le script import_csv.py

Avec alembic rajout en en dur pour ces données ville=Boston, et année_observation=2026

## API 
uv run uvicorn api:app --reload

URL: http://127.0.0.1:8000 

 - http://127.0.0.1:8000/health [GET] pour health de l'API
 - http://127.0.0.1:8000/zones [GET] pour consulter des utilisateurs
 - http://127.0.0.1:8000/zones/id [GET]  pour consulter 1 utilisateur selon id
 - http://127.0.0.1:8000/zones/id [DELETE]  pour supprimer 1 utilisateur selon id

 ### Lancement MLFLoW Server
uvx mlflow server --host 127.0.0.1 --port 5000


# Mes runs
## Coté FEATURES
1. **ALL_FEATURES** : modele sur l'ensemble des colonnes/features 
2. **SELECT_KBEST_7** : modèle sur une selection de 7 features via: SelectKBest
3. **RF_IMPORTANCE_7** : modèle sur une selection de 7 features via Random Forest 

## Coté  REGRESSION
1. **LinearRegression**
2. **RandomForest**
3. **LightGBM**
4. **reseau Neurone** avec EarlyStopping

# Resultats

## Tableau
|                                     |   RMSE   |   R2    |   MAE   |
|-------------------------------------|----------|---------|---------|
|NeuralNetwork__ALL_FEATURES          | 3.76150  | 0.80706 | 2.51548 |
|LightGBM__RF_IMPORTANCE_7            | 2.81368  | 0.89204 | 2.02893 |
|LightGBM__KBEST_7                    | 3.25186  | 0.85580 | 2.22671 |
|LightGBM__ALL_FEATURES               | 2.91409  | 0.88420 | 1.99455 |
|RandomForest__KBEST_7                | 3.38023  | 0.84419 | 2.20457 |
|RandomForest__RF_IMPORTANCE_7        | 3.04617  | 0.87346 | 2.04125 |
|RandomForest__ALL_FEATURES           | 3.00620  | 0.87676 | 2.06429 |
|LinearRegression__RF_IMPORTANCE_7    | 5.13901  | 0.63987 | 3.37441 |
|LinearRegression__KBEST_7            | 5.08810  | 0.64697 | 3.19231 |
|LinearRegression__ALL_FEATURES       | 4.77609  | 0.68894 | 3.10735 |

## Conclusion
Le meilleur modèle est donc LightGBM__RF_IMPORTANCE_7

✅ meilleur RMSE (2.81)
✅ meilleur R² (0.892)
✅ MAE très faible (≈ 2.03)

Certaines variables sont redondantes donc corélées entre elles (lstat, rm, ptratio, tax, nox, dis)
donc RandomForest permet d'eliminer ces redondances et garder les + "porteuses"
LightGBM adapté à peu de variables, bien choisies
