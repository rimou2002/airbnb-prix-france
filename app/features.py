"""Calcul des variables d'un NOUVEAU logement à partir de la saisie de l'utilisateur,
avec exactement les mêmes règles que dans le notebook d'entraînement."""
import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from pyproj import Transformer
from sklearn.neighbors import BallTree

ICI = Path(__file__).resolve().parent
PACK = ICI / 'donnees'
R = 6_371_000  # rayon de la Terre (m)

CENTRES = {'bordeaux': (44.8378, -0.5792), 'lyon': (45.7640, 4.8357),
           'paris': (48.8566, 2.3522), 'pays-basque': (43.4832, -1.5586)}
ZONES = {'bordeaux': 'Zone A', 'lyon': 'Zone A', 'pays-basque': 'Zone A', 'paris': 'Zone C'}
MOTS = {
    'duplex': r'duplex', 'loft': r'loft', 'terrasse': r'terrasse|terrace|rooftop',
    'balcon': r'balcon|balcony', 'jardin': r'jardin|garden', 'piscine': r'piscine|pool',
    'jacuzzi': r'jacuzzi|hot tub|spa\b', 'luxe': r'luxe|luxury|luxueux|prestige|haussmann',
    'renove': r'rénové|renove|renovated|refait', 'vue': r'\bvue\b|\bview\b',
    'vue_mer': r'vue mer|sea view|ocean view|vue océan', 'tour_eiffel': r'tour eiffel|eiffel tower',
    'studio': r'studio', 'parking': r'parking|garage', 'climatisation': r'clim|air condition',
}
PROMPTS = {
    'luxe':      'a photo of a luxurious high-end apartment interior',
    'moderne':   'a photo of a modern bright renovated interior',
    'ancien':    'a photo of an old dated worn-out room',
    'vue_mer':   'a photo of a sea view from a window or a balcony',
    'piscine':   'a photo of a swimming pool',
    'exterieur': 'a photo of a building exterior or facade',
    'chambre':   'a photo of a bedroom with a bed',
    'sejour':    'a photo of a living room with a sofa',
    'cuisine':   'a photo of a kitchen',
    'jardin':    'a photo of a garden or a terrace',
    'sombre':    'a dark, poorly lit photo',
}


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


def arbre(df, lat='latitude', lon='longitude'):
    return BallTree(np.radians(df[[lat, lon]].to_numpy()), metric='haversine')


class Calculateur:
    """Charge les tables de référence une seule fois, puis calcule les variables d'un lieu."""

    def __init__(self):
        self.meta = json.loads((PACK / 'meta.json').read_text(encoding='utf-8'))

        self.annonces = pd.read_parquet(PACK / 'annonces.parquet')
        self.arbres_annonces = {v: (arbre(g), g.reset_index(drop=True))
                                for v, g in self.annonces.groupby('ville')}

        osm = pd.read_parquet(PACK / 'osm.parquet')
        self.arbres_osm = {k: arbre(g, 'lat', 'lon') for k, g in osm.groupby(['ville', 'categorie'])}

        dvf = pd.read_parquet(PACK / 'dvf.parquet')
        self.arbre_dvf, self.prix_dvf = arbre(dvf), dvf['prix_m2'].to_numpy()

        f200 = pd.read_parquet(PACK / 'filo_200m.parquet')
        f1k = pd.read_parquet(PACK / 'filo_1km.parquet')
        self.f200 = f200.drop_duplicates('cle').set_index('cle')
        self.f1k = f1k.drop_duplicates('cle').set_index('cle')
        self.proj = Transformer.from_crs('EPSG:4326', 'EPSG:3035', always_xy=True)

        vac = pd.read_csv(PACK / 'vacances_scolaires.csv', sep=';')
        vac = vac[vac['zones'].isin(['Zone A', 'Zone C']) & vac['population'].isin(['-', 'Élèves'])]
        for c, n in [('start_date', 'debut'), ('end_date', 'fin')]:
            vac[n] = (pd.to_datetime(vac[c], utc=True).dt.tz_convert('Europe/Paris')
                        .dt.tz_localize(None).dt.normalize())
        self.vac = vac[['zones', 'debut', 'fin']].drop_duplicates()
        self.feries = pd.to_datetime(list(json.loads((PACK / 'jours_feries.json').read_text()).keys()))

    # ---------- Lieu ----------
    def ville_la_plus_proche(self, lat, lon):
        """Ville couverte la plus proche et distance (km) à l'annonce connue la plus proche."""
        meilleur = (None, np.inf)
        for v, (a, _) in self.arbres_annonces.items():
            d, _ = a.query(np.radians([[lat, lon]]), k=1)
            if d[0, 0] * R / 1000 < meilleur[1]:
                meilleur = (v, d[0, 0] * R / 1000)
        return meilleur

    def quartier(self, ville, lat, lon):
        a, g = self.arbres_annonces[ville]
        _, i = a.query(np.radians([[lat, lon]]), k=1)
        return g.loc[i[0, 0], 'neighbourhood_cleansed']

    def comparables(self, ville, lat, lon, room_type, voyageurs, n=30):
        a, g = self.arbres_annonces[ville]
        d, i = a.query(np.radians([[lat, lon]]), k=min(500, len(g)))
        voisins = g.loc[i[0]].assign(distance_m=d[0] * R)
        ok = (voisins['room_type'] == room_type) & voisins['accommodates'].between(voyageurs - 1, voyageurs + 1)
        return voisins[ok].head(n)

    def variables_lieu(self, ville, lat, lon):
        out = {'latitude': lat, 'longitude': lon}
        c = CENTRES[ville]
        out['dist_centre_km'] = float(haversine_km(lat, lon, c[0], c[1]))
        X = np.radians([[lat, lon]])
        for cat in ['metro_tram', 'gare', 'plage', 'touristique', 'hotel', 'restaurant', 'commerce']:
            a = self.arbres_osm.get((ville, cat))
            if a is None:
                out[f'dist_{cat}_m'] = np.nan
                continue
            d, _ = a.query(X, k=1)
            out[f'dist_{cat}_m'] = float(d[0, 0] * R)
            if cat in ['touristique', 'hotel', 'restaurant', 'commerce']:
                out[f'nb_{cat}_500m'] = float(a.query_radius(X, r=500 / R, count_only=True)[0])
        d, idx = self.arbre_dvf.query(X, k=200)
        for k in [20, 50, 200]:
            out[f'dvf_prix_m2_{k}'] = float(np.median(self.prix_dvf[idx[0, :k]]))
        out['dvf_dist_50e_vente_m'] = float(d[0, 49] * R)
        x, y = self.proj.transform(lon, lat)
        for tab, pas in [(self.f200, 200), (self.f1k, 1000)]:
            cle = f'N{int(np.floor(y / pas) * pas)}E{int(np.floor(x / pas) * pas)}'
            if cle in tab.index:
                out.update({k: float(v) for k, v in tab.loc[cle].items()})
        return out

    # ---------- Date ----------
    def variables_date(self, ville, jour):
        jour = pd.Timestamp(jour).normalize()
        z = self.vac[self.vac['zones'] == ZONES[ville]]
        jours_30 = pd.date_range(jour, periods=30)
        en_vac = [((z['debut'] <= j) & (j < z['fin'])).any() for j in jours_30]
        proch = z.loc[z['debut'] > jour, 'debut']
        return {'mois': jour.month, 'en_vacances': int(en_vac[0]), 'jours_vacances_30j': int(sum(en_vac)),
                'jours_avant_vacances': float((proch.min() - jour).days) if len(proch) else np.nan,
                'feries_30j': int(self.feries.isin(jours_30).sum())}

    # ---------- Annonce ----------
    def variables_annonce(self, titre, description, equipements, licence, sdb_partagee):
        texte = (titre + ' ' + description).lower()
        out = {f'mot_{nom}': int(bool(re.search(motif, texte))) for nom, motif in MOTS.items()}
        out['long_description'] = len(description)
        out['long_titre'] = len(titre)
        for col in self.meta['equipements']:
            out[col] = int(col in equipements)
        out['nb_equipements'] = round(len(equipements) * self.meta['ratio_equipements'])
        out['a_licence'] = int(licence)
        out['sdb_partagee'] = int(sdb_partagee)
        return out


class Predicteur:
    """Modèle "nouveau logement" + calcul des variables (texte et photo compris)."""

    def __init__(self):
        self.m = joblib.load(ICI / 'modele_nouveau.joblib')
        self.calc = Calculateur()
        self._texte, self._clip = None, None

    # Les gros modèles ne sont chargés qu'au premier usage
    def _modele_texte(self):
        if self._texte is None:
            from sentence_transformers import SentenceTransformer
            self._texte = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2', device='cpu')
        return self._texte

    def _modele_clip(self):
        if self._clip is None:
            import torch
            from transformers import CLIPModel, CLIPProcessor
            clip = CLIPModel.from_pretrained('openai/clip-vit-base-patch32').eval()
            proc = CLIPProcessor.from_pretrained('openai/clip-vit-base-patch32')
            with torch.no_grad():
                t = proc(text=list(PROMPTS.values()), return_tensors='pt', padding=True)
                v = clip.text_projection(clip.text_model(**t).pooler_output)
                v = (v / v.norm(dim=-1, keepdim=True)).numpy()
            self._clip = (clip, proc, v)
        return self._clip

    def vecteur_texte(self, titre, description):
        """Renvoie le vecteur de sens normalisé (384 valeurs)."""
        t = (titre + '. ' + re.sub(r'<[^>]+>', ' ', description))[:1000]
        return self._modele_texte().encode([t], normalize_embeddings=True)

    def vecteur_photo(self, image):
        """Renvoie (vecteur CLIP normalisé (512), scores des 11 questions)."""
        import torch
        clip, proc, vec_prompts = self._modele_clip()
        im = image.convert('RGB')
        im.thumbnail((256, 256))
        with torch.no_grad():
            px = proc(images=[im], return_tensors='pt')['pixel_values']
            v = clip.visual_projection(clip.vision_model(pixel_values=px).pooler_output)
            v = (v / v.norm(dim=-1, keepdim=True)).numpy()
        return v, (v @ vec_prompts.T)[0]

    def variables_texte(self, titre, description):
        e = self.vecteur_texte(titre, description)
        out = {f'txt_pca{i}': float(x) for i, x in enumerate(self.m['pca_txt'].transform(e)[0])}
        out['prix_selon_texte'] = float(self.m['ridge_txt'].predict(e)[0])
        return out

    def variables_photo(self, image):
        if image is None:
            return {}  # pas de photo → valeurs manquantes (le modèle sait les gérer)
        e, scores = self.vecteur_photo(image)
        out = {f'img_pca{i}': float(x) for i, x in enumerate(self.m['pca_img'].transform(e)[0])}
        out['prix_selon_photo'] = float(self.m['ridge_img'].predict(e)[0])
        out.update({f'photo_{nom}': float(s) for nom, s in zip(PROMPTS, scores)})
        return out

    def predire(self, s):
        """s : dictionnaire de la saisie (voir app.py). Renvoie le prix et les détails."""
        ville = s['ville']
        ligne = dict(self.calc.meta['medianes'][ville])  # valeurs par défaut
        ligne.update(self.calc.variables_lieu(ville, s['lat'], s['lon']))
        ligne.update(self.calc.variables_date(ville, s['date']))
        ligne.update(self.calc.variables_annonce(s['titre'], s['description'], s['equipements'],
                                                 s['licence'], s['sdb_partagee']))
        ligne.update(self.variables_texte(s['titre'], s['description']))
        ligne.update(self.variables_photo(s.get('photo')))
        ligne.update({'accommodates': s['voyageurs'], 'bedrooms': s['chambres'], 'beds': s['lits'],
                      'bathrooms': s['sdb'], 'minimum_nights': s['nuits_min']})
        quartier = self.calc.quartier(ville, s['lat'], s['lon'])
        ligne.update({'ville': ville, 'neighbourhood_cleansed': quartier,
                      'room_type': s['room_type'], 'type_bien': s['type_bien']})

        cols, cat = self.m['colonnes'], self.m['cat']
        X = pd.DataFrame([{c: ligne.get(c, np.nan) for c in cols + cat}])
        X[cols] = X[cols].astype(float)
        for c in cat:
            X[c] = pd.Categorical(X[c], categories=self.m['categories'][c])
        prix = float(np.expm1(self.m['modele'].predict(X)[0]))
        return {'prix': prix, 'quartier': quartier, 'variables': ligne}
