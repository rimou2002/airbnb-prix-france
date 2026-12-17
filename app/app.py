"""Application : quel prix pour mon logement Airbnb ?
Lancer :  streamlit run app.py   (depuis le dossier app/)"""
from datetime import date

import pandas as pd
import requests
import streamlit as st
from PIL import Image

from features import Predicteur

st.set_page_config(page_title='Prix Airbnb', page_icon='🏠', layout='wide')

NOMS_VILLES = {'bordeaux': 'Bordeaux', 'lyon': 'Lyon', 'paris': 'Paris', 'pays-basque': 'Pays Basque'}
TYPES_LOCATION = {'Entire home/apt': 'Logement entier', 'Private room': 'Chambre privée',
                  'Shared room': 'Chambre partagée', 'Hotel room': "Chambre d'hôtel"}
TYPES_BIEN = {'appartement': 'Appartement', 'maison': 'Maison', 'villa': 'Villa', 'loft': 'Loft',
              'chambre': "Chambre chez l'habitant", 'hotel': 'Hôtel / maison d’hôtes', 'autre': 'Autre'}


@st.cache_resource(show_spinner='Chargement du modèle et des données de référence…')
def charger():
    return Predicteur()


def geocoder(adresse):
    """Adresse → (lat, lon, libellé) avec le service public de géocodage (IGN / BAN)."""
    for url in ['https://data.geopf.fr/geocodage/search', 'https://api-adresse.data.gouv.fr/search/']:
        try:
            r = requests.get(url, params={'q': adresse, 'limit': 1}, timeout=10)
            f = r.json()['features']
            if f:
                lon, lat = f[0]['geometry']['coordinates']
                return lat, lon, f[0]['properties'].get('label', adresse)
        except Exception:
            continue
    return None


pred = charger()
meta = pred.calc.meta

st.title('🏠 Quel prix pour mon logement Airbnb ?')
st.caption('Bordeaux · Lyon · Paris · Pays Basque — modèle LightGBM entraîné sur les données Inside Airbnb '
           '(déc. 2025 → sept. 2026), enrichies avec DVF, INSEE et OpenStreetMap.')

with st.form('saisie'):
    st.subheader('1. Où se trouve le logement ?')
    adresse = st.text_input('Adresse', '10 rue de la République, Lyon')
    with st.expander('Ou saisir directement les coordonnées GPS'):
        c1, c2 = st.columns(2)
        lat_man = c1.number_input('Latitude', value=0.0, format='%.5f')
        lon_man = c2.number_input('Longitude', value=0.0, format='%.5f')

    st.subheader('2. Le logement')
    c1, c2, c3 = st.columns(3)
    room_type = c1.selectbox('Type de location', [r for r in TYPES_LOCATION if r in meta['room_types']],
                             format_func=TYPES_LOCATION.get)
    type_bien = c2.selectbox('Type de bien', [t for t in TYPES_BIEN if t in meta['types_bien']],
                             format_func=TYPES_BIEN.get)
    jour = c3.date_input('Date du séjour', date.today())
    c1, c2, c3, c4, c5 = st.columns(5)
    voyageurs = c1.number_input('Voyageurs', 1, 16, 2)
    chambres = c2.number_input('Chambres', 0, 10, 1)
    lits = c3.number_input('Lits', 1, 16, 1)
    sdb = c4.number_input('Salles de bain', 0.5, 8.0, 1.0, step=0.5)
    nuits_min = c5.number_input('Nuits minimum', 1, 365, 2)
    c1, c2 = st.columns(2)
    sdb_partagee = c1.checkbox('Salle de bain partagée')
    licence = c2.checkbox("Numéro d'enregistrement (licence) de la mairie")

    eq = meta['equipements']
    par_defaut = [c for c, f in meta['frequence_equipements'].items() if f > 0.8]
    equipements = st.multiselect('Équipements', list(eq), default=par_defaut, format_func=lambda c: eq[c])

    st.subheader("3. L'annonce")
    titre = st.text_input("Titre de l'annonce", 'Appartement lumineux au cœur de la ville')
    description = st.text_area('Description', 'Bel appartement rénové, proche des commerces et des transports.')
    fichier = st.file_uploader('Photo principale (facultatif)', type=['jpg', 'jpeg', 'png', 'webp'])

    envoyer = st.form_submit_button('💶 Estimer le prix', type='primary', use_container_width=True)

if envoyer:
    if lat_man and lon_man:
        lat, lon, libelle = lat_man, lon_man, f'{lat_man:.5f}, {lon_man:.5f}'
    else:
        g = geocoder(adresse)
        if g is None:
            st.error("Adresse introuvable. Essayez une adresse plus précise, ou saisissez les coordonnées GPS.")
            st.stop()
        lat, lon, libelle = g

    ville, dist_km = pred.calc.ville_la_plus_proche(lat, lon)
    if dist_km > 5:
        st.error(f'Cette adresse ({libelle}) est hors des zones couvertes par le modèle '
                 '(Bordeaux, Lyon, Paris, Pays Basque).')
        st.stop()

    photo = Image.open(fichier) if fichier else None
    with st.spinner('Calcul des variables (quartier, prix du m², transports, texte, photo)…'):
        res = pred.predire({'ville': ville, 'lat': lat, 'lon': lon, 'date': jour,
                            'room_type': room_type, 'type_bien': type_bien,
                            'voyageurs': voyageurs, 'chambres': chambres, 'lits': lits, 'sdb': sdb,
                            'nuits_min': nuits_min, 'sdb_partagee': sdb_partagee, 'licence': licence,
                            'equipements': equipements, 'titre': titre, 'description': description,
                            'photo': photo})

    prix = res['prix']
    perf = {p['ville']: p for p in meta['performance']}
    err = perf.get(ville, perf.get('TOUTES', {})).get('erreur_mediane_%', 20) / 100

    st.success(f'📍 {libelle} — {NOMS_VILLES[ville]}, quartier « {res["quartier"]} »')
    c1, c2, c3 = st.columns(3)
    c1.metric('Prix conseillé par nuit', f'{prix:,.0f} €'.replace(',', ' '))
    c2.metric('Fourchette probable', f'{prix * (1 - err):,.0f} – {prix * (1 + err):,.0f} €'.replace(',', ' '))
    c3.metric('Par voyageur', f'{prix / voyageurs:,.0f} €')
    if jour.month not in (3, 6, 9):
        st.info('Les données d’entraînement couvrent mars, juin et septembre : '
                'pour les autres mois, la saisonnalité est approximative.')

    v = res['variables']
    gauche, droite = st.columns([3, 2])
    with gauche:
        st.markdown('**Le logement et ses voisins comparables**')
        comp = pred.calc.comparables(ville, lat, lon, room_type, voyageurs)
        points = pd.concat([pd.DataFrame({'lat': [lat], 'lon': [lon], 'couleur': ['#E4572E'], 'taille': [60]}),
                            pd.DataFrame({'lat': comp['latitude'], 'lon': comp['longitude'],
                                          'couleur': '#4C72B0', 'taille': 25})])
        st.map(points, latitude='lat', longitude='lon', color='couleur', size='taille', zoom=14)
    with droite:
        st.markdown('**Ce que le modèle a calculé pour cette adresse**')
        fmt = lambda x, u='': '—' if pd.isna(x) else f'{x:,.0f}{u}'.replace(',', ' ')
        st.table(pd.DataFrame({'Valeur': [
            fmt(v.get('dvf_prix_m2_50'), ' €/m²'),
            fmt(v.get('dist_centre_km', 0) * 1000, ' m'),
            fmt(v.get('dist_metro_tram_m'), ' m'),
            fmt(v.get('dist_plage_m'), ' m'),
            fmt(v.get('nb_restaurant_500m')),
            fmt(v.get('niveau_vie_1km'), ' €/an'),
        ]}, index=['Prix du m² (50 ventes voisines)', 'Distance au centre', 'Métro / tram le plus proche',
                   'Plage la plus proche', 'Restaurants à moins de 500 m', 'Niveau de vie du quartier']))
        if len(comp):
            st.markdown(f'**{len(comp)} annonces comparables** (même type, {voyageurs}±1 voyageurs) : '
                        f'médiane **{comp["price"].median():.0f} €**, '
                        f'50 % entre {comp["price"].quantile(.25):.0f} € et {comp["price"].quantile(.75):.0f} €.')

    if photo is not None:
        scores = {k.replace('photo_', ''): v[k] for k in v if k.startswith('photo_')}
        top = sorted(scores, key=scores.get, reverse=True)[:3]
        st.caption('Ce que le modèle « voit » sur la photo : ' + ', '.join(top))

with st.expander('Performance du modèle (annonces jamais vues pendant l’entraînement)'):
    st.dataframe(pd.DataFrame(meta['performance'])[['ville', 'MAE €', 'R2', 'erreur_mediane_%']],
                 hide_index=True)
