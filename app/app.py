"""Application : estimer le prix d'une nuitée Airbnb (Bordeaux, Lyon, Paris, Pays Basque).
Lancer :  streamlit run app.py   (depuis le dossier app/)"""
from datetime import date
from html import escape

import pandas as pd
import requests
import streamlit as st
from PIL import Image

from features import Predicteur

st.set_page_config(page_title='Prix d’une nuitée', layout='wide')

NOMS_VILLES = {'bordeaux': 'Bordeaux', 'lyon': 'Lyon', 'paris': 'Paris', 'pays-basque': 'Pays Basque'}
TYPES_LOCATION = {'Entire home/apt': 'Logement entier', 'Private room': 'Chambre privée',
                  'Shared room': 'Chambre partagée', 'Hotel room': "Chambre d'hôtel"}
TYPES_BIEN = {'appartement': 'Appartement', 'maison': 'Maison', 'villa': 'Villa', 'loft': 'Loft',
              'chambre': "Chambre chez l'habitant", 'hotel': 'Hôtel ou maison d’hôtes', 'autre': 'Autre'}
PHOTO = {'luxe': 'haut de gamme', 'moderne': 'moderne et lumineux', 'ancien': 'ancien', 'vue_mer': 'vue mer',
         'piscine': 'piscine', 'exterieur': 'façade', 'chambre': 'chambre', 'sejour': 'séjour',
         'cuisine': 'cuisine', 'jardin': 'jardin ou terrasse', 'sombre': 'peu lumineux'}

# ---------- Style : une seule pièce forte, l'affichette de prix ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Spectral:wght@400;600&display=swap');
:root { --encre:#1F2A37; --zinc:#5B6670; --brume:#EEF1F0; --filet:#D5DAD8; --volet:#2F5D50; }
.block-container { max-width: 1180px; padding-top: 2.2rem; }
.entete { border-bottom: 1px solid var(--filet); padding-bottom: 1rem; margin-bottom: 1.6rem; }
.entete h1 { font-family: 'Spectral', Georgia, serif; font-weight: 600; font-size: 2.35rem;
             line-height: 1.15; color: var(--encre); margin: 0; padding: 0; }
.entete p { color: var(--zinc); margin: .35rem 0 0; max-width: 62ch; }
h3 { font-size: 1.05rem !important; font-weight: 600 !important; color: var(--encre);
     margin: 1.2rem 0 .2rem !important; }
.attente { border: 1px dashed var(--filet); padding: 1.6rem 1.4rem; color: var(--zinc); line-height: 1.55; }
.tarif { border: 1px solid var(--encre); padding: 5px; background: #fff; margin-bottom: .8rem; }
.tarif-int { border: 1px solid var(--encre); padding: 1.5rem 1.2rem 1.3rem; text-align: center; color: var(--encre); }
.tarif .titre { font-family: 'Spectral', Georgia, serif; font-size: 1.15rem; }
.tarif .lieu { color: var(--zinc); font-size: .92rem; margin-top: .15rem; }
.tarif .prix { font-family: 'Spectral', Georgia, serif; font-weight: 600; font-size: 4.2rem; line-height: 1;
               margin: 1.1rem 0 .2rem; font-variant-numeric: lining-nums tabular-nums; }
.tarif .unite { font-size: .95rem; color: var(--zinc); }
.tarif .bas { display: flex; justify-content: space-between; gap: 1rem; margin-top: 1.2rem;
              padding-top: .8rem; border-top: 1px solid var(--filet); font-size: .95rem; text-align: left; }
.tarif .bas span { color: var(--zinc); display: block; font-size: .85rem; }
.environs { margin: 0; }
.environs div { display: flex; justify-content: space-between; gap: 1rem; padding: .55rem 0;
                border-bottom: 1px solid var(--filet); }
.environs dt { color: var(--zinc); }
.environs dd { margin: 0; font-variant-numeric: tabular-nums; color: var(--encre); }
.note { color: var(--zinc); font-size: .92rem; line-height: 1.5; margin-top: .9rem; }
@media (max-width: 640px) { .tarif .prix { font-size: 3.3rem; } .entete h1 { font-size: 1.9rem; } }
</style>
""", unsafe_allow_html=True)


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


def euros(x):
    return f'{x:,.0f} €'.replace(',', '\u202f')


pred = charger()
meta = pred.calc.meta

st.markdown("""
<div class="entete">
  <h1>Combien louer votre logement pour une nuit&nbsp;?</h1>
  <p>Estimation à partir de 190&nbsp;000 annonces Airbnb de Bordeaux, Lyon, Paris et du Pays Basque,
  croisées avec les ventes immobilières, les revenus du quartier et les transports.</p>
</div>
""", unsafe_allow_html=True)

gauche, droite = st.columns([7, 5], gap='large')

with gauche:
    with st.form('saisie', border=False):
        st.markdown('### Adresse')
        adresse = st.text_input('Adresse du logement', '10 rue de la République, Lyon',
                                label_visibility='collapsed')
        with st.expander('Saisir des coordonnées GPS à la place'):
            c1, c2 = st.columns(2)
            lat_man = c1.number_input('Latitude', value=0.0, format='%.5f')
            lon_man = c2.number_input('Longitude', value=0.0, format='%.5f')

        st.markdown('### Logement')
        c1, c2, c3 = st.columns(3)
        room_type = c1.selectbox('Type de location', [r for r in TYPES_LOCATION if r in meta['room_types']],
                                 format_func=TYPES_LOCATION.get)
        type_bien = c2.selectbox('Type de bien', [t for t in TYPES_BIEN if t in meta['types_bien']],
                                 format_func=TYPES_BIEN.get)
        jour = c3.date_input('Date du séjour', date.today(), format='DD/MM/YYYY')
        c1, c2, c3, c4, c5 = st.columns(5)
        voyageurs = c1.number_input('Voyageurs', 1, 16, 2)
        chambres = c2.number_input('Chambres', 0, 10, 1)
        lits = c3.number_input('Lits', 1, 16, 1)
        sdb = c4.number_input('Salles de bain', 0, 8, 1)
        nuits_min = c5.number_input('Nuits minimum', 1, 365, 2)
        c1, c2 = st.columns(2)
        sdb_partagee = c1.checkbox('Salle de bain partagée')
        licence = c2.checkbox("Numéro d'enregistrement en mairie")

        eq = meta['equipements']
        par_defaut = [c for c, f in meta['frequence_equipements'].items() if f > 0.8]
        equipements = st.multiselect('Équipements', list(eq), default=par_defaut, format_func=lambda c: eq[c])

        st.markdown('### Annonce')
        titre = st.text_input("Titre de l'annonce", 'Appartement lumineux au cœur de la ville')
        description = st.text_area('Description', 'Bel appartement rénové, proche des commerces et des transports.')
        fichier = st.file_uploader('Photo principale (facultative)', type=['jpg', 'jpeg', 'png', 'webp'])

        envoyer = st.form_submit_button('Estimer le prix', type='primary', use_container_width=True)

resultat = None
with droite:
    if not envoyer:
        st.markdown('<div class="attente">Le prix conseillé s’affichera ici.<br>Renseignez l’adresse et '
                    'le logement, puis cliquez sur « Estimer le prix ».</div>', unsafe_allow_html=True)
    else:
        if lat_man and lon_man:
            lat, lon, libelle = lat_man, lon_man, f'{lat_man:.5f}, {lon_man:.5f}'
        else:
            g = geocoder(adresse)
            if g is None:
                st.error('Adresse introuvable. Précisez le numéro et la ville, ou saisissez les coordonnées GPS.')
                st.stop()
            lat, lon, libelle = g

        ville, dist_km = pred.calc.ville_la_plus_proche(lat, lon)
        if dist_km > 5:
            st.error(f'{libelle} est en dehors des zones couvertes. '
                     'Choisissez une adresse à Bordeaux, Lyon, Paris ou au Pays Basque.')
            st.stop()

        photo = Image.open(fichier) if fichier else None
        with st.spinner('Calcul en cours…'):
            res = pred.predire({'ville': ville, 'lat': lat, 'lon': lon, 'date': jour,
                                'room_type': room_type, 'type_bien': type_bien,
                                'voyageurs': voyageurs, 'chambres': chambres, 'lits': lits, 'sdb': sdb,
                                'nuits_min': nuits_min, 'sdb_partagee': sdb_partagee, 'licence': licence,
                                'equipements': equipements, 'titre': titre, 'description': description,
                                'photo': photo})
        prix = res['prix']
        perf = {p['ville']: p for p in meta['performance']}
        err = perf.get(ville, perf.get('TOUTES', {})).get('erreur_mediane_%', 20) / 100

        st.markdown(f"""
<div class="tarif"><div class="tarif-int">
  <div class="titre">Prix conseillé</div>
  <div class="lieu">{escape(res['quartier'])}, {NOMS_VILLES[ville]}</div>
  <div class="prix">{euros(prix)}</div>
  <div class="unite">par nuit</div>
  <div class="bas">
    <div><span>Fourchette probable</span>{euros(prix * (1 - err))} à {euros(prix * (1 + err))}</div>
    <div style="text-align:right"><span>Par voyageur</span>{euros(prix / voyageurs)}</div>
  </div>
</div></div>
""", unsafe_allow_html=True)

        notes = [f'Adresse retenue : {escape(libelle)}.']
        if jour.month not in (3, 6, 9):
            notes.append('Les données couvrent mars, juin et septembre : pour ce mois, '
                         'l’effet de la saison est approximatif.')
        if photo is not None:
            scores = {k.replace('photo_', ''): res['variables'][k] for k in res['variables'] if k.startswith('photo_')}
            vus = [PHOTO.get(k, k) for k in sorted(scores, key=scores.get, reverse=True)[:3]]
            notes.append('Sur la photo, le modèle reconnaît surtout : ' + ', '.join(vus) + '.')
        st.markdown('<p class="note">' + '<br>'.join(notes) + '</p>', unsafe_allow_html=True)
        resultat = (ville, lat, lon, res)

if resultat:
    ville, lat, lon, res = resultat
    v = res['variables']
    comp = pred.calc.comparables(ville, lat, lon, room_type, voyageurs)
    st.markdown('### Autour de l’adresse')
    carte, liste = st.columns([7, 5], gap='large')
    with carte:
        points = pd.concat([pd.DataFrame({'lat': [lat], 'lon': [lon], 'couleur': ['#E4572E'], 'taille': [60]}),
                            pd.DataFrame({'lat': comp['latitude'], 'lon': comp['longitude'],
                                          'couleur': '#4C72B0', 'taille': 25})])
        st.map(points, latitude='lat', longitude='lon', color='couleur', size='taille', zoom=14)
        st.caption('En orange, le logement ; en bleu, des annonces comparables (même type, nombre de voyageurs proche).')
    with liste:
        def val(x, u=''):
            return '—' if pd.isna(x) else f'{x:,.0f}{u}'.replace(',', '\u202f')
        lignes = [('Prix du m² (50 ventes voisines)', val(v.get('dvf_prix_m2_50'), ' €')),
                  ('Distance au centre', val(v.get('dist_centre_km', 0) * 1000, ' m')),
                  ('Métro ou tram le plus proche', val(v.get('dist_metro_tram_m'), ' m')),
                  ('Restaurants à moins de 500 m', val(v.get('nb_restaurant_500m'))),
                  ('Niveau de vie du quartier', val(v.get('niveau_vie_1km'), ' € par an'))]
        st.markdown('<dl class="environs">' + ''.join(f'<div><dt>{a}</dt><dd>{b}</dd></div>' for a, b in lignes)
                    + '</dl>', unsafe_allow_html=True)
        if len(comp):
            st.markdown(f'<p class="note">{len(comp)} annonces comparables à proximité : prix médian '
                        f'{euros(comp["price"].median())}, la moitié entre {euros(comp["price"].quantile(.25))} '
                        f'et {euros(comp["price"].quantile(.75))}.</p>', unsafe_allow_html=True)

with st.expander('Précision du modèle'):
    perf = pd.DataFrame(meta['performance'])
    perf['ville'] = perf['ville'].map({**NOMS_VILLES, 'TOUTES': 'Toutes les villes'}).fillna(perf['ville'])
    st.dataframe(perf[['ville', 'MAE €', 'R2', 'erreur_mediane_%']].rename(columns={
        'ville': 'Ville', 'MAE €': 'Erreur moyenne (€)', 'R2': 'R²', 'erreur_mediane_%': 'Erreur médiane (%)'}),
        hide_index=True)
    st.caption('Mesurée sur des annonces que le modèle n’a jamais vues pendant l’entraînement.')
