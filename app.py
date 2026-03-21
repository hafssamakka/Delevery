import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px

st.set_page_config(page_title="Dashboard Livraison", layout="wide")

# =========================
# 1. CHARGEMENT + NETTOYAGE
# =========================

@st.cache_data
def load_data():
    df = pd.read_csv("train.csv")

    # Nettoyage colonnes texte
    text_cols = [
        "City",
        "Road_traffic_density",
        "Weatherconditions",
        "Delivery_person_ID",
        "Festival",
        "Type_of_order",
        "Type_of_vehicle",
    ]
    for col in text_cols:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()

    # Nettoyage météo
    if "Weatherconditions" in df.columns:
        df["Weatherconditions"] = df["Weatherconditions"].str.replace(
            r"^conditions\s+", "", regex=True
        )

    # Temps de livraison
    if "Time_taken(min)" in df.columns:
        df["Time_taken(min)"] = (
            df["Time_taken(min)"]
            .astype(str)
            .str.extract(r"(\d+)", expand=False)
        )
        df["Time_taken(min)"] = pd.to_numeric(df["Time_taken(min)"], errors="coerce")

    # Heure de commande
    if "Time_Orderd" in df.columns:
        df["order_hour"] = pd.to_numeric(
            df["Time_Orderd"].astype(str).str.slice(0, 2),
            errors="coerce"
        )
    else:
        df["order_hour"] = np.nan

    # Colonnes numériques utiles
    num_cols = [
        "Delivery_person_Age",
        "Delivery_person_Ratings",
        "Restaurant_latitude",
        "Restaurant_longitude",
        "Delivery_location_latitude",
        "Delivery_location_longitude",
        "multiple_deliveries",
        "Vehicle_condition",
    ]
    for col in num_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Calcul distance haversine
    required_geo = [
        "Restaurant_latitude",
        "Restaurant_longitude",
        "Delivery_location_latitude",
        "Delivery_location_longitude",
    ]
    if all(col in df.columns for col in required_geo):
        lat1 = np.radians(df["Restaurant_latitude"])
        lon1 = np.radians(df["Restaurant_longitude"])
        lat2 = np.radians(df["Delivery_location_latitude"])
        lon2 = np.radians(df["Delivery_location_longitude"])

        dlat = lat2 - lat1
        dlon = lon2 - lon1

        a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
        c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
        df["distance_km"] = 6371 * c
    else:
        df["distance_km"] = np.nan

    # Tranche horaire
    if "order_hour" in df.columns:
        conditions = [
            (df["order_hour"] >= 6) & (df["order_hour"] < 11),
            (df["order_hour"] >= 11) & (df["order_hour"] < 15),
            (df["order_hour"] >= 15) & (df["order_hour"] < 19),
            (df["order_hour"] >= 19) & (df["order_hour"] < 23),
        ]
        choices = ["Matin", "Déjeuner", "Après-midi", "Dîner"]
        df["tranche_horaire"] = np.select(conditions, choices, default="Nuit")

    # SLA 30 min
    if "Time_taken(min)" in df.columns:
        df["sla_30"] = np.where(df["Time_taken(min)"] <= 30, "Respect SLA", "Hors SLA")

    # Garder lignes valides
    keep_cols = [
        "Time_taken(min)",
        "distance_km",
        "order_hour",
        "City",
        "Road_traffic_density",
        "Weatherconditions",
        "Delivery_person_ID",
    ]
    existing_keep = [c for c in keep_cols if c in df.columns]
    df = df.dropna(subset=existing_keep)

    return df


df = load_data()

st.title("Dashboard Livraison")
st.caption("Analyse des performances de livraison")

# =========================
# 2. SIDEBAR FILTRES
# =========================

st.sidebar.header("Filtres")

city_options = ["Toutes"] + sorted(df["City"].dropna().unique().tolist())
traffic_options = ["Tous"] + sorted(df["Road_traffic_density"].dropna().unique().tolist())
weather_options = ["Toutes"] + sorted(df["Weatherconditions"].dropna().unique().tolist())
tranche_options = ["Toutes"] + sorted(df["tranche_horaire"].dropna().astype(str).unique().tolist())

selected_city = st.sidebar.selectbox("Ville", city_options)
selected_traffic = st.sidebar.selectbox("Trafic", traffic_options)
selected_weather = st.sidebar.selectbox("Météo", weather_options)
selected_tranche = st.sidebar.selectbox("Tranche horaire", tranche_options)

min_dist = float(np.floor(df["distance_km"].min()))
max_dist = float(np.ceil(df["distance_km"].max()))
selected_dist = st.sidebar.slider(
    "Distance (km)",
    min_dist,
    max_dist,
    (min_dist, max_dist)
)

# =========================
# 3. FILTRAGE
# =========================

filtered = df.copy()

if selected_city != "Toutes":
    filtered = filtered[filtered["City"] == selected_city]

if selected_traffic != "Tous":
    filtered = filtered[filtered["Road_traffic_density"] == selected_traffic]

if selected_weather != "Toutes":
    filtered = filtered[filtered["Weatherconditions"] == selected_weather]

if selected_tranche != "Toutes":
    filtered = filtered[filtered["tranche_horaire"].astype(str) == selected_tranche]

filtered = filtered[
    (filtered["distance_km"] >= selected_dist[0]) &
    (filtered["distance_km"] <= selected_dist[1])
]

# =========================
# 4. KPI
# =========================

nb_commandes = len(filtered)
temps_moyen = round(filtered["Time_taken(min)"].mean(), 1) if nb_commandes else 0
distance_moyenne = round(filtered["distance_km"].mean(), 2) if nb_commandes else 0
nb_livreurs = filtered["Delivery_person_ID"].nunique() if nb_commandes else 0
sla_ok = round((filtered["Time_taken(min)"] <= 30).mean() * 100, 1) if nb_commandes else 0
sla_retard = round((filtered["Time_taken(min)"] > 30).mean() * 100, 1) if nb_commandes else 0

c1, c2, c3, c4 = st.columns(4)
c1.metric("Nombre de commandes", f"{nb_commandes}")
c2.metric("Temps moyen", f"{temps_moyen} min")
c3.metric("Distance moyenne", f"{distance_moyenne} km")
c4.metric("Nombre de livreurs", f"{nb_livreurs}")

c5, c6 = st.columns(2)
c5.metric("Livraisons respectant SLA 30 min", f"{sla_ok}%")
c6.metric("Livraisons en retard", f"{sla_retard}%")

if nb_commandes == 0:
    st.warning("Aucune donnée disponible avec ces filtres.")
    st.stop()

# =========================
# 5. ONGLETS
# =========================

tab1, tab2, tab3 = st.tabs(["Vue globale", "Analyse avancée", "Tableau résumé"])

# =========================
# 6. ONGLET 1 - VUE GLOBALE
# =========================

with tab1:
    st.subheader("Vue globale")

    col1, col2 = st.columns(2)

    with col1:
        fig_hist = px.histogram(
            filtered,
            x="Time_taken(min)",
            nbins=30,
            title="Distribution du temps de livraison"
        )
        fig_hist.update_layout(
            xaxis_title="Temps de livraison (min)",
            yaxis_title="Nombre de commandes"
        )
        st.plotly_chart(fig_hist, use_container_width=True)

    with col2:
        trafic_df = (
            filtered.groupby("Road_traffic_density", as_index=False)["Time_taken(min)"]
            .mean()
            .rename(columns={"Time_taken(min)": "temps_moyen"})
        )

        ordre_trafic = ["Low", "Medium", "High", "Jam"]
        trafic_df["Road_traffic_density"] = pd.Categorical(
            trafic_df["Road_traffic_density"],
            categories=ordre_trafic,
            ordered=True
        )
        trafic_df = trafic_df.sort_values("Road_traffic_density")

        fig_trafic = px.bar(
            trafic_df,
            x="Road_traffic_density",
            y="temps_moyen",
            title="Temps moyen par niveau de trafic"
        )
        fig_trafic.update_layout(
            xaxis_title="Trafic",
            yaxis_title="Temps moyen (min)"
        )
        st.plotly_chart(fig_trafic, use_container_width=True)

    col3, col4 = st.columns(2)

    with col3:
        heure_df = (
            filtered.groupby("order_hour", as_index=False)["Time_taken(min)"]
            .mean()
            .rename(columns={"Time_taken(min)": "temps_moyen"})
            .sort_values("order_hour")
        )
        fig_heure = px.line(
            heure_df,
            x="order_hour",
            y="temps_moyen",
            markers=True,
            title="Temps moyen par heure"
        )
        fig_heure.update_layout(
            xaxis_title="Heure",
            yaxis_title="Temps moyen (min)"
        )
        st.plotly_chart(fig_heure, use_container_width=True)

    with col4:
        fig_scatter = px.scatter(
            filtered,
            x="distance_km",
            y="Time_taken(min)",
            color="Road_traffic_density",
            title="Distance vs temps de livraison",
            opacity=0.7
        )
        fig_scatter.update_layout(
            xaxis_title="Distance (km)",
            yaxis_title="Temps de livraison (min)"
        )
        st.plotly_chart(fig_scatter, use_container_width=True)

# =========================
# 7. ONGLET 2 - ANALYSE AVANCEE
# =========================

with tab2:
    st.subheader("Analyse avancée")

    col5, col6 = st.columns(2)

    with col5:
        ville_df = (
            filtered.groupby("City", as_index=False)["Time_taken(min)"]
            .mean()
            .rename(columns={"Time_taken(min)": "temps_moyen"})
            .sort_values("temps_moyen", ascending=False)
        )
        fig_ville = px.bar(
            ville_df,
            x="temps_moyen",
            y="City",
            orientation="h",
            title="Temps moyen par ville"
        )
        fig_ville.update_layout(
            xaxis_title="Temps moyen (min)",
            yaxis_title="Ville"
        )
        st.plotly_chart(fig_ville, use_container_width=True)

    with col6:
        meteo_df = (
            filtered.groupby("Weatherconditions", as_index=False)["Time_taken(min)"]
            .mean()
            .rename(columns={"Time_taken(min)": "temps_moyen"})
            .sort_values("temps_moyen", ascending=False)
        )
        fig_meteo = px.bar(
            meteo_df,
            x="temps_moyen",
            y="Weatherconditions",
            orientation="h",
            title="Temps moyen par météo"
        )
        fig_meteo.update_layout(
            xaxis_title="Temps moyen (min)",
            yaxis_title="Météo"
        )
        st.plotly_chart(fig_meteo, use_container_width=True)

    col7, col8 = st.columns(2)

    with col7:
        livreurs_df = (
            filtered.groupby("Delivery_person_ID", as_index=False)
            .agg(
                temps_moyen=("Time_taken(min)", "mean"),
                nb_livraisons=("Time_taken(min)", "count")
            )
        )
        livreurs_df = (
            livreurs_df[livreurs_df["nb_livraisons"] >= 5]
            .sort_values("temps_moyen", ascending=True)
            .head(10)
        )

        if not livreurs_df.empty:
            fig_livreurs = px.bar(
                livreurs_df,
                x="temps_moyen",
                y="Delivery_person_ID",
                orientation="h",
                title="Top 10 livreurs les plus rapides"
            )
            fig_livreurs.update_layout(
                xaxis_title="Temps moyen (min)",
                yaxis_title="Livreur"
            )
            st.plotly_chart(fig_livreurs, use_container_width=True)
        else:
            st.info("Pas assez de données pour afficher le top 10 des livreurs.")

    with col8:
        if "Type_of_vehicle" in filtered.columns:
            vehicule_df = (
                filtered[
                    filtered["Type_of_vehicle"].notna() &
                    (filtered["Type_of_vehicle"] != "")
                ]
                .groupby("Type_of_vehicle", as_index=False)["Time_taken(min)"]
                .mean()
                .rename(columns={"Time_taken(min)": "temps_moyen"})
                .sort_values("temps_moyen", ascending=False)
            )

            if not vehicule_df.empty:
                fig_vehicule = px.bar(
                    vehicule_df,
                    x="Type_of_vehicle",
                    y="temps_moyen",
                    title="Temps moyen par type de véhicule"
                )
                fig_vehicule.update_layout(
                    xaxis_title="Type de véhicule",
                    yaxis_title="Temps moyen (min)"
                )
                st.plotly_chart(fig_vehicule, use_container_width=True)
            else:
                st.info("Aucune donnée disponible pour le type de véhicule.")

# =========================
# 8. ONGLET 3 - TABLEAU RESUME
# =========================

with tab3:
    st.subheader("Tableau résumé")

    resume = pd.DataFrame({
        "Indicateur": [
            "Nombre de commandes",
            "Temps moyen de livraison",
            "Distance moyenne",
            "Nombre de livreurs",
            "% livraisons <= 30 min",
            "% livraisons > 30 min",
        ],
        "Valeur": [
            nb_commandes,
            f"{temps_moyen} min",
            f"{distance_moyenne} km",
            nb_livreurs,
            f"{sla_ok} %",
            f"{sla_retard} %",
        ]
    })

    st.dataframe(resume, use_container_width=True)