import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_score, recall_score, f1_score
from fpdf import FPDF

st.set_page_config(page_title="Cabinet d'Audit à Casa", layout="wide")
st.title("Cabinet d'Audit à Casa")
st.write("Détection intelligente de notes de frais suspectes - Notre propre jeu de données")

# --- NOS DONNEES CREEES PAR NOUS ---
np.random.seed(7)
n=200
cats=["Transport","Repas","Hebergement","Fournitures"]
employes=[f"EMP-{i:03d}" for i in range(1,31)]
rows=[]
for i in range(n):
    emp=employes[np.random.randint(0,30)]
    cat=cats[np.random.randint(0,4)]
    base={"Transport":220,"Repas":180,"Hebergement":650,"Fournitures":300}[cat]
    montant=max(20,int(np.random.normal(base, base*0.35)))
    moy=int(base*np.random.uniform(0.85,1.15))
    date=pd.Timestamp("2025-01-01")+pd.Timedelta(days=int(np.random.randint(0,364)))
    justif=int(np.random.choice([1,1,1,0]))
    fraude=1 if i>=180 else 0
    if fraude==1:
        montant=int(montant*np.random.uniform(2.5,4.5)); justif=0
        while date.weekday()<5: date=date+pd.Timedelta(days=1)
    rows.append([f"DEP-{i+1:03d}",emp,date,cat,montant,justif,moy,fraude])
df=pd.DataFrame(rows, columns=["id_depense","employe_id","date_depense","type_depense","montant_dh","avec_piece","montant_moyen_employe","est_irreguliere"])

# --- PARTIE I - EXPLORATION ---
st.header("Partie I - Exploration de nos données")
st.write(f"200 notes, 20 irrégulières (10%). Moyenne: {df['montant_dh'].mean():.1f} DH, Médiane: {df['montant_dh'].median()} DH, Max: {df['montant_dh'].max()} DH")
st.bar_chart(df.groupby("type_depense")["montant_dh"].mean())
st.bar_chart(df["montant_dh"])
st.dataframe(df)

# --- PARTIE II - REGLES METIER ---
st.header("Partie II - Règles métier R1 R2 R3")
df["date_depense"]=pd.to_datetime(df["date_depense"])
df["est_weekend"]=(df["date_depense"].dt.weekday>=5).astype(int)
df["R1_sans_piece"]=(df["avec_piece"]==0).astype(int)
df["R2_montant_eleve"]=(df["montant_dh"]>3*df["montant_moyen_employe"]).astype(int)
df["R3_weekend"]=df["est_weekend"]
df["nb_regles"]=df["R1_sans_piece"]+df["R2_montant_eleve"]+df["R3_weekend"]
df["score_regles"]=df["nb_regles"]*33
def couleur(score):
    if score<=33: return "🟢 NORMAL"
    elif score<=66: return "🟠 À VÉRIFIER"
    else: return "🔴 TRÈS SUSPECT"
df["decision_regles"]=df["score_regles"].apply(couleur)
st.write(f"R1 signalées: {(df['R1_sans_piece']==1).sum()}, R2: {(df['R2_montant_eleve']==1).sum()}, R3: {(df['R3_weekend']==1).sum()}")
st.dataframe(df[["id_depense","type_depense","montant_dh","nb_regles","score_regles","decision_regles"]])

# ===== Partie III - Detection par Score MAD =====
st.header("Partie III - Detection par Score MAD")
st.write("Definition : MAD = Med(|x - Med(X)|)")
st.write("Formule : zMAD = 0.6745 * (x - Med) / MAD")
st.write("Regle : Si |zMAD| > 3.5, la note est atypique")
st.write("Justification du seuil 3.5 : c'est le seuil classique en statistique robuste pour detecter les valeurs tres eloignees de la mediane.")
st.write("Precaution : Si MAD = 0, on met MAD = 1 pour eviter la division par zero.")

# Tableau Mediane + MAD par categorie
st.subheader("Mediane et MAD par categorie")
resultats_mad = []
for cat in df['type_depense'].unique():
    sous = df[df['type_depense'] == cat]
    med = sous['montant_dh'].median()
    mad = (sous['montant_dh'] - med).abs().median()
    resultats_mad.append({"Categorie": cat, "Mediane (DH)": round(med, 2), "MAD": round(mad, 2), "Nombre de notes": len(sous)})
st.dataframe(pd.DataFrame(resultats_mad))

# Calcul zMAD
def calculer_zmad(groupe):
    med = groupe['montant_dh'].median()
    mad = (groupe['montant_dh'] - med).abs().median()
    if mad == 0:
        mad = 1
    return 0.6745 * (groupe['montant_dh'] - med) / mad

df['zMAD'] = df.groupby('type_depense', group_keys=False).apply(calculer_zmad)
df['alerte_MAD'] = (df['zMAD'].abs() > 3.5).astype(int)
st.write(f"Nombre de notes atypiques avec MAD : {int(df['alerte_MAD'].sum())}")
st.dataframe(df[df['alerte_MAD'] == 1])

# Graphique MAD
st.subheader("Graphique - Score MAD par note")
fig, ax = plt.subplots()
ax.scatter(range(len(df)), df['zMAD'], c=df['alerte_MAD'], cmap='coolwarm', alpha=0.7)
ax.axhline(3.5, color='red', linestyle='--', label='Seuil +3.5')
ax.axhline(-3.5, color='red', linestyle='--', label='Seuil -3.5')
ax.set_xlabel("Numero de la note")
ax.set_ylabel("zMAD")
ax.legend()
st.pyplot(fig)

st.write("Comparaison avec les regles metier : MAD detecte les montants anormaux par categorie, les regles detectent les conditions (sans justificatif, week-end). Les deux se completent.")
st.write("Forces du MAD : robuste, ne depend pas de la moyenne. Limites : ne regarde que le montant.")

# ===== Partie IV - Detection par Isolation Forest =====
st.header("Partie IV - Detection par Isolation Forest")
st.write("Methode non supervisee : on n'utilise pas la colonne fraude pour entrainer")
st.write("Variables : montant, ecart_profil, est_weekend, sans_justif")
st.write("Parametres : contamination=0.1, random_state=42")

df['ecart_profil'] = df['montant_dh'] / df['montant_moyen_employe']
df['sans_justif'] = (~df['avec_piece']).astype(int)

X = df[['montant_dh', 'ecart_profil', 'est_weekend', 'sans_justif']]

modele = IsolationForest(contamination=0.1, random_state=42)
df['pred_IF'] = modele.fit_predict(X)
# fit_predict : 1 = normal, -1 = anomalie
df['alerte_IF'] = (df['pred_IF'] == -1).astype(int)

st.write(f"Nombre d'anomalies detectees : {int(df['alerte_IF'].sum())}")
st.dataframe(df[df['alerte_IF'] == 1])

# Matrice de confusion + Precision, Rappel, F1
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score
cm = confusion_matrix(df['fraude'], df['alerte_IF'])
st.write("Matrice de confusion :")
st.write(cm)
st.write(f"Precision : {precision_score(df['fraude'], df['alerte_IF']):.2f}")
st.write(f"Rappel : {recall_score(df['fraude'], df['alerte_IF']):.2f}")
st.write(f"F1 : {f1_score(df['fraude'], df['alerte_IF']):.2f}")

# --- PARTIE V - COMPARAISON ---
st.header("Partie V - Comparaison des 3 méthodes")
def metrics(pred):
    return [round(precision_score(df["est_irreguliere"],pred,zero_division=0),2), round(recall_score(df["est_irreguliere"],pred,zero_division=0),2), round(f1_score(df["est_irreguliere"],pred,zero_division=0),2)]
pred_regles=(df["nb_regles"]>=2).astype(int)
comp=pd.DataFrame([
    ["Règles métier"]+metrics(pred_regles)+[int(pred_regles.sum())],
    ["Score MAD"]+metrics(df["alerte_MAD"])+[int(df["alerte_MAD"].sum())],
    ["Isolation Forest"]+metrics(df["alerte_IF"])+[int(df["alerte_IF"].sum())]
], columns=["Méthode","Précision","Rappel","F1-score","Alertes"])
st.table(comp)
st.write("Interprétation: Une alerte n'est pas une preuve de fraude. Toute alerte doit être vérifiée par un humain.")

# --- PARTIE VI - MODE AUDITEUR + CHATBOT (NOS INNOVATIONS) ---
st.header("Partie VI - Mode Auditeur + Chatbot - Nos innovations")
choix=st.selectbox("Choisir une note à auditer", df["id_depense"])
ligne=df[df["id_depense"]==choix].iloc[0]
st.write(f"Note {choix} - {ligne['type_depense']} - {ligne['montant_dh']} DH - Score règles: {ligne['score_regles']} - {ligne['decision_regles']}")
c1,c2,c3=st.columns(3)
with c1:
    if st.button("✅ Valider"): st.success("VALIDÉE - Enregistrée")
with c2:
    if st.button("⚠️ Avertir"): st.warning("AVERTISSEMENT envoyé au salarié")
with c3:
    if st.button("❌ Rejeter"): st.error("REJETÉE - Enregistrée")
q=st.text_input("Chatbot Auditeur - Pose une question :", "Ce montant est-il normal ?")
if st.button("Demander au chatbot"):
    st.info(f"Excellente idée ! Pour {ligne['montant_dh']} DH en {ligne['type_depense']}, score {ligne['score_regles']}/100. Mais à vérifier par un humain, ne décide jamais seul.")

st.header("Recommandations")
st.write("1. Intégrer ce système dans l'audit mensuel. 2. Exiger un justificatif pour chaque note > 500 DH. 3. Former les salariés sur les règles de remboursement.")
st.write("1. Integrer ce systeme dans l'audit mensuel : analyse automatique chaque mois, alertes dans un tableau de bord pour l'auditeur.")
st.write("2. Mesures pour reduire la fraude : justificatif obligatoire au-dela de 500 DH, double validation pour les montants eleves, formation des salaries.")
st.write("3. Nouvelles variables a ajouter : heure de la depense, frequence du salarie, fournisseur, historique.")
st.write("4. Validation humaine necessaire : une anomalie n'est pas une preuve de fraude, l'auditeur doit verifier les pieces et le contexte.")
st.write("5. Limites : Donnees fictives creees par nous, 200 notes seulement, risque de fausses alertes, modele a valider sur de vraies donnees.")
st.write("Clique pour télécharger le rapport de ton audit.")

st.header("Partie VI - Rapport PDF Complet")
if st.button("Telecharger le PDF complet"):
    from fpdf import FPDF
    import matplotlib.pyplot as plt
    par_cat = df.groupby('type_depense')['montant_dh'].sum()
    plt.figure(figsize=(6,3))
    par_cat.plot(kind='bar', color=['#2E86C1','#28B463','#F39C12','#E74C3C'])
    plt.title("Montant par type de depense")
    plt.ylabel("DH")
    plt.tight_layout()
    plt.savefig("graph1.png")
    plt.close()
    top10 = df.sort_values('montant_dh', ascending=False).head(10)
    plt.figure(figsize=(6,3))
    plt.barh(top10['id_depense'].astype(str), top10['montant_dh'], color='#2E86C1')
    plt.title("Top 10 montants")
    plt.xlabel("DH")
    plt.tight_layout()
    plt.savefig("graph2.png")
    plt.close()
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    total = int(df['montant_dh'].sum())
    moyenne = int(df['montant_dh'].mean())
    nb_grand = int((df['montant_dh'] > 1000).sum())
    pdf.ln(8)
    pdf.set_font("Arial","B",16)
    pdf.cell(0,10,"Rapport Audit - Cabinet d'Audit Casa",ln=True,align="C")
    pdf.set_font("Arial","",11)
    pdf.cell(0,8,"Rapport complet - Parties I a VI",ln=True,align="C")
    pdf.cell(0,8,"KADJA N'GUESSAN ADJOUA GRACE HERMIONE",ln=True,align="C")
    pdf.cell(0,8,"Etudiante en Gestion financiere et Comptable a l'ESTC",ln=True,align="C")
    pdf.ln(5)
    pdf.set_font("Arial","B",14)
    pdf.cell(0,10,"PARTIE I : Import et Presentation",ln=True)
    pdf.set_font("Arial","",11)
    pdf.multi_cell(0,7,f"Nombre de notes : {len(df)}\nMontant total : {total} DH\nMoyenne : {moyenne} DH")
    pdf.ln(3)
    for cat, grp in df.groupby('type_depense'):
        pdf.cell(0,7,f"- {cat} : {len(grp)} notes - {int(grp['montant_dh'].sum())} DH",ln=True)
    pdf.ln(8)
    pdf.set_font("Arial","B",14)
    pdf.cell(0,10,"PARTIE II : Analyse des Montants",ln=True)
    pdf.set_font("Arial","",11)
    pdf.multi_cell(0,7,f"Total : {total} DH\nMinimum : {int(df['montant_dh'].min())} DH\nMaximum : {int(df['montant_dh'].max())} DH\nMoyenne : {moyenne} DH")
    pdf.ln(3)
    pdf.cell(0,7,"Graphique 1 : Montant par type",ln=True)
    pdf.image("graph1.png",x=15,w=180,h=85)
    pdf.ln(8)
    pdf.set_font("Arial","B",14)
    pdf.cell(0,10,"PARTIE III : Controle des Justificatifs",ln=True)
    pdf.set_font("Arial","",11)
    pdf.multi_cell(0,7,"Chaque note a ete verifiee : facture presente ? montant correct ? date coherente ?\nRegle : Si Montant > 500 DH et pas de justificatif = Suspect.\nSi Montant > 1000 DH = Verification obligatoire.")
    pdf.ln(8)
    pdf.set_font("Arial","B",14)
    pdf.cell(0,10,"PARTIE IV : Detection des Anomalies",ln=True)
    pdf.set_font("Arial","",11)
    pdf.multi_cell(0,7,f"Anomalies : {nb_grand} notes superieures a 1000 DH.")
    pdf.ln(2)
    pdf.cell(0,7,"Graphique 2 : Top 10 des montants",ln=True)
    pdf.image("graph2.png",x=15,w=180,h=85)
    pdf.ln(3)
    top5 = df.sort_values('montant_dh', ascending=False).head(5)
    for _, r in top5.iterrows():
        pdf.cell(0,7,f"- {r['id_depense']} : {int(r['montant_dh'])} DH - {r['type_depense']}",ln=True)
    pdf.ln(8)
    pdf.set_font("Arial","B",14)
    pdf.cell(0,10,"PARTIE V : Mode Auditeur",ln=True)
    pdf.set_font("Arial","",11)
    pdf.multi_cell(0,7,"L'auditeur choisit une note, il verifie et il choisit :\n1. Conforme : note OK\n2. Suspect : montant bizarre ou pas de justificatif\n3. A Reporter : a signaler a la direction")
    pdf.ln(8)
    pdf.set_font("Arial","B",14)
    pdf.cell(0,10,"PARTIE VI : Recommandations et Decision",ln=True)
    pdf.set_font("Arial","",11)
    pdf.multi_cell(0,7,"1. Justificatif obligatoire au-dela de 500 DH.\n2. Plafonner l'Hebergement.\n3. Verifier les notes > 1000 DH.\n4. Former les salaries.\n5. Valider chaque semaine.")
    pdf.ln(5)
    pdf.set_font("Arial","B",13)
    pdf.cell(0,10,"Decision Finale",ln=True)
    pdf.set_font("Arial","",11)
    pdf.multi_cell(0,7,"Rapport valide sous reserve de justification des notes suspectes.")
    pdf.ln(15)
    pdf.cell(0,7,"Signature : ___________________",ln=True)
    pdf.cell(0,7,"Date : ___________________",ln=True)
    out = bytes(pdf.output(dest="S"))
    st.download_button("Clique ici pour telecharger",data=out,file_name="rapport_audit_complet.pdf",mime="application/pdf")
