
import streamlit as st
import math
from database import get_connection

st.set_page_config(
    page_title="Ismaili AI - Materialet",
    page_icon="🏗️",
    layout="wide"
)

# ==========================================
# LIDHJA ME DATABAZEN SQLITE
# ==========================================

def load_materials():
    conn = get_connection()

    try:
        rows = conn.execute(
            "SELECT * FROM materials"
        ).fetchall()

        return {
            row["name"]: {
                "produkt": row["product"],
                "konsum": row["consumption"],
                "paketim": row["package_size"],
                "cmimi": row["price_mkd"],
                "njesia": row["unit"],
                "furnizuesi": row["supplier"]
            }
            for row in rows
        }

    finally:
        conn.close()


def load_services():
    conn = get_connection()

    try:
        rows = conn.execute(
            "SELECT name, price_eur FROM services"
        ).fetchall()

        return {
            row["name"]: row["price_eur"]
            for row in rows
        }

    finally:
        conn.close()


def save_materials(materials):
    conn = get_connection()

    try:
        for emri, m in materials.items():

            conn.execute("""
                UPDATE materials
                SET consumption = ?,
                    package_size = ?,
                    price_mkd = ?
                WHERE name = ?
            """, (
                m["konsum"],
                m["paketim"],
                m["cmimi"],
                emri
            ))

        conn.commit()

    finally:
        conn.close()


# ==========================================
# LEXIMI I TE DHENAVE
# ==========================================

try:
    MATERIALS = load_materials()
    SERVICES = load_services()

    required_materials = {
        "Lepak", "Mrezh", "Podllog Glet",
        "Podllog Abrib", "Glet", "Abrib",
        "Ngjyre", "Mallter"
    }

    required_services = {
        "Glet", "Abrib", "Mallter - shtese"
    }

    if not required_materials.issubset(MATERIALS):
        raise ValueError(
            "Mungojne materiale ne databaze."
        )

    if not required_services.issubset(SERVICES):
        raise ValueError(
            "Mungojne tarifat ne databaze."
        )

except Exception as e:
    st.error(f"Gabim ne databaze: {e}")
    st.info("Ekzekuto fillimisht database.py")
    st.stop()


# ==========================================
# NDERFAQJA KRYESORE
# ==========================================

st.title("🏗️ ISMAILI AI")
st.subheader("Llogaritja e materialeve dhe kostove")

st.success("Databaza SQLite eshte lidhur me sukses!")

c1, c2 = st.columns(2)

c1.metric(
    "Materiale ne databaze",
    len(MATERIALS)
)

c2.metric(
    "Tarifa te regjistruara",
    len(SERVICES)
)


# ==========================================
# TE DHENAT E OBJEKTIT
# ==========================================

st.sidebar.header("Te dhenat e objektit")

siperfaqja = st.sidebar.number_input(
    "Siperfaqja bruto e mureve (m²)",
    min_value=0.0,
    value=150.0
)

plafoni = st.sidebar.number_input(
    "Siperfaqja e plafonit (m²)",
    min_value=0.0,
    value=0.0
)

objekti = st.sidebar.radio(
    "Lloji i objektit",
    ["I ri", "I vjeter"],
    index=1
)

perfundimi = st.sidebar.radio(
    "Lloji i perfundimit",
    ["Glet", "Abrib"]
)

mallter = st.sidebar.checkbox(
    f"Nevojitet mallter "
    f"(+{SERVICES['Mallter - shtese']:.2f} €/m²)"
)

numri_dritareve = st.sidebar.number_input(
    "Numri i dritareve",
    min_value=0,
    max_value=100,
    value=3,
    step=1
)

dritaret = []

for i in range(numri_dritareve):

    default = [2.0, 3.0, 5.0]

    vlera = st.sidebar.number_input(
        f"Dritarja {i + 1} (m²)",
        min_value=0.0,
        value=default[i] if i < 3 else 0.0,
        key=f"dritarja_{i}"
    )

    dritaret.append(vlera)

dyert = st.sidebar.number_input(
    "Siperfaqja totale e dyerve (m²)",
    min_value=0.0,
    value=2.0
)


# ==========================================
# KONTROLLI I TE DHENAVE
# ==========================================

if siperfaqja + plafoni <= 0:

    st.error("Vendos nje siperfaqe pozitive.")
    st.stop()

if sum(dritaret) + dyert > siperfaqja:

    st.error(
        "Dritaret dhe dyert tejkalojne "
        "siperfaqen e mureve."
    )

    st.stop()


# ==========================================
# LLOGARITJA E SIPERFAQEVE
# ==========================================

siperfaqja_bruto = siperfaqja + plafoni

# Siperfaqja reale per materiale:
# Zbriten te gjitha dritaret dhe dyert.

siperfaqja_reale = (
    siperfaqja_bruto
    - sum(dritaret)
    - dyert
)

# Siperfaqja per faturim:
# Zbriten vetem dritaret mbi 3 m².
# Dyert nuk zbriten.

dritaret_zbritje = sum(
    d for d in dritaret if d > 3
)

siperfaqja_faturimit = (
    siperfaqja_bruto
    - dritaret_zbritje
)


# ==========================================
# CMIMET E FIRMES NGA DATABAZA
# ==========================================

cmimi_m2 = SERVICES[perfundimi]

if mallter:

    cmimi_m2 += SERVICES["Mallter - shtese"]

oferta = siperfaqja_faturimit * cmimi_m2


# ==========================================
# PERZGJEDHJA AUTOMATIKE E MATERIALEVE
# ==========================================

materialet = []

if mallter:

    materialet.append("Mallter")

materialet.append("Lepak")

if objekti == "I vjeter":

    materialet.append("Mrezh")

if perfundimi == "Glet":

    materialet.extend([
        "Podllog Glet",
        "Glet"
    ])

else:

    materialet.extend([
        "Podllog Abrib",
        "Abrib"
    ])

materialet.append("Ngjyre")


# ==========================================
# MENAXHIMI I DATABAZES SE MATERIALEVE
# ==========================================

with st.expander("Menaxho databazen e materialeve"):

    st.caption(
        "Konsumi, paketimet dhe cmimet "
        "mund te ndryshohen dhe te ruhen "
        "pergjithmone ne databazen SQLite."
    )

    for emri, m in MATERIALS.items():

        st.markdown(
            f"### {emri} - {m['produkt']}"
        )

        st.caption(
            f"Furnizuesi: {m['furnizuesi']}"
        )

        a, b, c = st.columns(3)

        m["konsum"] = a.number_input(
            f"Konsumi ({m['njesia']}/m²)",
            min_value=0.0,
            value=float(m["konsum"]),
            format="%.3f",
            key=f"konsum_{emri}"
        )

        m["paketim"] = b.number_input(
            "Madhesia e paketimit",
            min_value=0.01,
            value=float(m["paketim"]),
            key=f"paketim_{emri}"
        )

        m["cmimi"] = c.number_input(
            "Cmimi i paketimit (MKD)",
            min_value=0.0,
            value=float(m["cmimi"]),
            key=f"cmimi_{emri}"
        )

        st.divider()

    if st.button(
        "Ruaj ndryshimet ne databaze",
        type="primary"
    ):

        try:

            save_materials(MATERIALS)

            st.success(
                "Ndryshimet u ruajten "
                "me sukses ne SQLite!"
            )

        except Exception as e:

            st.error(
                f"Gabim gjate ruajtjes: {e}"
            )


# ==========================================
# LLOGARITJA AUTOMATIKE E MATERIALEVE
# ==========================================

rezultatet = []
kosto_totale = 0

for emri in materialet:

    m = MATERIALS[emri]

    sasia = (
        siperfaqja_reale * m["konsum"]
    )

    paketimet = math.ceil(
        round(sasia / m["paketim"], 10)
    )

    kosto = paketimet * m["cmimi"]

    kosto_totale += kosto

    rezultatet.append({
        "Materiali": emri,
        "Produkti": m["produkt"],
        "Furnizuesi": m["furnizuesi"],
        "Sasia": round(sasia, 2),
        "Njesia": m["njesia"],
        "Paketimi": m["paketim"],
        "Paketime": paketimet,
        "Cmimi MKD": m["cmimi"],
        "Kosto MKD": round(kosto, 2)
    })


# ==========================================
# PARAQITJA E REZULTATEVE
# ==========================================

st.divider()

st.subheader("Permbledhja e objektit")

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Siperfaqja bruto",
    f"{siperfaqja_bruto:.2f} m²"
)

c2.metric(
    "Siperfaqja reale",
    f"{siperfaqja_reale:.2f} m²"
)

c3.metric(
    "Siperfaqja per faturim",
    f"{siperfaqja_faturimit:.2f} m²"
)

c4.metric(
    "Cmimi i punimit",
    f"{cmimi_m2:.2f} €/m²"
)


# ==========================================
# ANALIZA E DRITAREVE
# ==========================================

with st.expander("Analiza e dritareve dhe dyerve"):

    tabela_dritareve = []

    for i, d in enumerate(dritaret, start=1):

        tabela_dritareve.append({
            "Dritarja": i,
            "Siperfaqja (m²)": d,
            "Zbritet nga faturimi": (
                "Po" if d > 3 else "Jo"
            ),
            "Zbritja (m²)": d if d > 3 else 0
        })

    if tabela_dritareve:

        st.dataframe(
            tabela_dritareve,
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info("Nuk ka dritare te regjistruara.")

    st.metric(
        "Dritaret qe zbriten nga faturimi",
        f"{dritaret_zbritje:.2f} m²"
    )

    st.write(
        f"Siperfaqja e dyerve: {dyert:.2f} m²"
    )

    st.caption(
        "Dyert nuk zbriten nga faturimi. "
        "Vetem dritaret mbi 3 m² zbriten."
    )


# ==========================================
# LISTA E MATERIALEVE
# ==========================================

st.divider()

st.subheader("Lista automatike e materialeve")

st.dataframe(
    rezultatet,
    use_container_width=True,
    hide_index=True
)


# ==========================================
# ANALIZA E KOSTOVE
# ==========================================

st.divider()

st.subheader("Analiza financiare")

kursi = st.number_input(
    "Kursi i llogaritjes: 1 EUR = MKD",
    min_value=1.0,
    value=61.5,
    step=0.1
)

kosto_eur = kosto_totale / kursi

mbetja = oferta - kosto_eur

a, b, c = st.columns(3)

a.metric(
    "Kostoja e materialeve",
    f"{kosto_totale:,.2f} MKD"
)

b.metric(
    "Materialet ne euro",
    f"{kosto_eur:,.2f} €"
)

c.metric(
    "Oferta per klientin",
    f"{oferta:,.2f} €"
)

st.metric(
    "Mbetja pas kostos se materialeve",
    f"{mbetja:,.2f} €"
)

st.info(
    "Mbetja nuk eshte fitimi neto. "
    "Nga ajo duhet te zbriten pagat, "
    "transporti dhe shpenzimet e tjera."
)


# ==========================================
# REGJISTRIMI I KLIENTIT DHE OBJEKTIT
# ==========================================

st.divider()

st.subheader("Regjistrimi i klientit dhe objektit")

with st.form("save_project"):

    col1, col2 = st.columns(2)

    with col1:

        client_name = st.text_input(
            "Emri i klientit"
        )

        client_phone = st.text_input(
            "Numri i telefonit"
        )

        client_email = st.text_input(
            "Email"
        )

    with col2:

        project_name = st.text_input(
            "Emri i objektit"
        )

        client_address = st.text_input(
            "Adresa e objektit"
        )

    st.write(
        f"Siperfaqja per faturim: "
        f"{siperfaqja_faturimit:.2f} m²"
    )

    st.write(
        f"Oferta: {oferta:,.2f} €"
    )

    save_project = st.form_submit_button(
        "Ruaj klientin dhe objektin",
        type="primary"
    )


if save_project:

    if not client_name.strip():

        st.error("Vendos emrin e klientit.")

    elif not project_name.strip():

        st.error("Vendos emrin e objektit.")

    else:

        conn = get_connection()

        try:

            # Regjistrimi i klientit

            cursor = conn.execute("""
                INSERT INTO clients
                (name, phone, email, address)
                VALUES (?, ?, ?, ?)
            """, (
                client_name.strip(),
                client_phone.strip(),
                client_email.strip(),
                client_address.strip()
            ))

            client_id = cursor.lastrowid

            # Regjistrimi i objektit

            cursor = conn.execute("""
                INSERT INTO projects
                (
                    client_id,
                    name,
                    object_type,
                    finish_type,
                    gross_area,
                    actual_area,
                    billing_area,
                    ceiling_area,
                    needs_plaster
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                client_id,
                project_name.strip(),
                objekti,
                perfundimi,
                siperfaqja_bruto,
                siperfaqja_reale,
                siperfaqja_faturimit,
                plafoni,
                int(mallter)
            ))

            project_id = cursor.lastrowid

            # Ruajtja e materialeve te objektit

            for r in rezultatet:

                material = conn.execute("""
                    SELECT id FROM materials
                    WHERE name = ?
                """, (
                    r["Materiali"],
                )).fetchone()

                if material is None:

                    raise ValueError(
                        f"Materiali {r['Materiali']} "
                        "nuk u gjet ne databaze."
                    )

                conn.execute("""
                    INSERT INTO project_materials
                    (
                        project_id,
                        material_id,
                        quantity,
                        packages,
                        total_cost_mkd
                    )
                    VALUES (?, ?, ?, ?, ?)
                """, (
                    project_id,
                    material["id"],
                    r["Sasia"],
                    r["Paketime"],
                    r["Kosto MKD"]
                ))

            conn.commit()

            st.success(
                "Klienti, objekti dhe materialet "
                "u ruajten me sukses!"
            )

            st.info(
                f"ID e objektit: {project_id}"
            )

        except Exception as e:

            conn.rollback()

            st.error(
                f"Gabim gjate ruajtjes: {e}"
            )

        finally:

            conn.close()


# ==========================================
# OBJEKTET E REGJISTRUARA
# ==========================================

st.divider()

st.subheader("Objektet e regjistruara")

conn = get_connection()

try:

    projects = conn.execute("""
        SELECT
            projects.id AS ID,
            clients.name AS Klienti,
            projects.name AS Objekti,
            clients.address AS Adresa,
            projects.finish_type AS Perfundimi,
            projects.gross_area AS Siperfaqja_bruto,
            projects.actual_area AS Siperfaqja_reale,
            projects.billing_area AS Siperfaqja_faturimit,
            projects.status AS Statusi
        FROM projects
        LEFT JOIN clients
            ON projects.client_id = clients.id
        ORDER BY projects.id DESC
    """).fetchall()

    if projects:

        st.dataframe(
            [dict(p) for p in projects],
            use_container_width=True,
            hide_index=True
        )

        st.metric(
            "Objekte te regjistruara",
            len(projects)
        )

    else:

        st.info(
            "Ende nuk ka objekte te regjistruara."
        )

except Exception as e:

    st.error(
        f"Gabim gjate leximit te objekteve: {e}"
    )

finally:

    conn.close()


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "ISMAILI AI | SQLite Database | "
    "Moduli i materialeve dhe objekteve"
)

st.caption(
    "Version demonstrues. Cmimet dhe konsumi "
    "i produkteve jane referente. "
    "Matja nga fotografite, shtyllat dhe "
    "traret do te integrohen ne vazhdim. "
    "Plafoni ne kete version llogaritet "
    "me te njejtin sistem punimi si muret."
)
