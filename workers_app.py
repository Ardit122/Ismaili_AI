import math
import streamlit as st
from database import get_connection

st.set_page_config(
    page_title="Ismaili AI - Punetoret",
    page_icon="👷",
    layout="wide"
)


# ==========================================
# LEXIMI NGA DATABAZA
# ==========================================

def load_workers():
    conn = get_connection()

    try:
        rows = conn.execute(
            "SELECT w.*, EXISTS (SELECT 1 FROM project_workers pw JOIN projects p ON p.id = pw.project_id WHERE pw.worker_id = w.id AND p.status != 'Perfunduar') AS assigned_active FROM workers w ORDER BY w.id"
        ).fetchall()

        return [dict(row) | {"available": 0 if row["assigned_active"] else row["available"]} for row in rows]

    finally:
        conn.close()


def update_workers(workers):
    conn = get_connection()

    try:
        for w in workers:

            conn.execute("""
                UPDATE workers
                SET speed = ?,
                    quality = ?,
                    experience = ?,
                    available = ?
                WHERE id = ?
            """, (
                w["speed"],
                w["quality"],
                w["experience"],
                w["available"],
                w["id"]
            ))

        conn.commit()

    finally:
        conn.close()


def add_worker(name, speed, quality,
               experience, available):

    conn = get_connection()

    try:
        conn.execute("""
            INSERT INTO workers
            (name, speed, quality,
             experience, available)
            VALUES (?, ?, ?, ?, ?)
        """, (
            name,
            speed,
            quality,
            experience,
            available
        ))

        conn.commit()

    finally:
        conn.close()


# ==========================================
# METODA E REKOMANDIMIT
# ==========================================

WEIGHTS = {
    "Shpejtesi": {
        "speed": 0.70,
        "quality": 0.20,
        "experience": 0.10
    },
    "Cilesi": {
        "speed": 0.20,
        "quality": 0.70,
        "experience": 0.10
    },
    "Balance": {
        "speed": 0.45,
        "quality": 0.45,
        "experience": 0.10
    }
}


def calculate_score(worker, priority):

    weights = WEIGHTS[priority]

    speed = worker["speed"] / 5

    quality = worker["quality"] / 5

    experience = min(
        worker["experience"], 10
    ) / 10

    score = (
        speed * weights["speed"]
        + quality * weights["quality"]
        + experience * weights["experience"]
    ) * 100

    return round(score, 2)


def recommend_workers(workers, priority,
                      team_size):

    ranking = []

    for worker in workers:

        if worker["available"] != 1:
            continue

        if any(worker[key] is None for key in
               ("speed", "quality", "experience")):
            continue

        result = worker.copy()

        result["score"] = calculate_score(
            worker, priority
        )

        ranking.append(result)

    ranking.sort(
        key=lambda w: (
            -w["score"],
            -w["experience"],
            w["id"]
        )
    )

    team = ranking[:team_size]

    return team, ranking


# ==========================================
# PROCESET E PUNES DHE PRODUKTIVITETI
# ==========================================

DEFAULT_PROCESSES = {
    "Mallter": 20.0,
    "Lepak pa Mrezh": 40.0,
    "Lepak me Mrezh": 30.0,
    "Podllog": 100.0,
    "Glet": 25.0,
    "Abrib": 30.0,
    "Ngjyrosja": 60.0,
}
SPEED_FACTORS = {1: 0.6, 2: 0.8, 3: 1.0, 4: 1.2, 5: 1.4}


def init_work_processes():
    conn = get_connection()
    try:
        with conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS work_processes (
                    name TEXT PRIMARY KEY,
                    productivity_m2_day REAL NOT NULL
                        CHECK (productivity_m2_day > 0)
                )
            """)
            conn.executemany("""
                INSERT OR IGNORE INTO work_processes
                (name, productivity_m2_day) VALUES (?, ?)
            """, DEFAULT_PROCESSES.items())
    finally:
        conn.close()


def load_process_rates():
    conn = get_connection()
    try:
        return {r['name']: r['productivity_m2_day'] for r in
                conn.execute("SELECT name, productivity_m2_day FROM work_processes")}
    finally:
        conn.close()


def save_work_parameters(rates, wages):
    conn = get_connection()
    try:
        with conn:
            conn.executemany("""
                UPDATE work_processes SET productivity_m2_day = ?
                WHERE name = ?
            """, [(v, k) for k, v in rates.items()])
            conn.executemany("""
                UPDATE workers SET daily_cost_eur = ? WHERE id = ?
            """, [(v, k) for k, v in wages.items()])
    finally:
        conn.close()


def get_work_stages(job):
    if job['object_type'] not in ('I ri', 'I vjeter'):
        raise ValueError('Lloji i objektit nuk njihet.')
    if job['finish_type'] not in ('Glet', 'Abrib'):
        raise ValueError('Lloji i perfundimit nuk njihet.')
    stages = ['Mallter'] if job['needs_plaster'] else []
    stages.append('Lepak me Mrezh' if job['object_type'] == 'I vjeter' else 'Lepak pa Mrezh')
    stages.extend(['Podllog', job['finish_type'], 'Ngjyrosja'])
    return stages


def estimate_work(job, assigned_workers, rates, wages):
    area = float(job['actual_area'])
    if not math.isfinite(area) or area <= 0:
        raise ValueError('Siperfaqja reale duhet te jete pozitive.')
    if not assigned_workers:
        raise ValueError('Cakto fillimisht ekipin.')
    team_factor = sum(SPEED_FACTORS[w['speed']] for w in assigned_workers)
    daily_cost = sum(wages[w['id']] for w in assigned_workers)
    rows = []
    total_days = 0.0
    for stage in get_work_stages(job):
        rate = float(rates[stage])
        if not math.isfinite(rate) or rate <= 0:
            raise ValueError('Produktiviteti duhet te jete pozitiv.')
        capacity = rate * team_factor
        days = area / capacity
        total_days += days
        rows.append({'Procesi': stage,
                     'Siperfaqja (m²)': round(area, 2),
                     'm²/ditë per punetor': round(rate, 2),
                     'Kapaciteti i ekipit (m²/ditë)': round(capacity, 2),
                     'Ditë pune aktive': round(days, 2)})
    paid_days = math.ceil(round(total_days, 10))
    return rows, total_days, paid_days, daily_cost, round(paid_days * daily_cost, 2)


# ==========================================
# ANALIZA FINANCIARE DHE OFERTA DRAFT
# ==========================================

def load_project_finances(project_id):
    conn = get_connection()
    try:
        project = conn.execute("""
            SELECT billing_area, finish_type, needs_plaster
            FROM projects WHERE id = ?
        """, (project_id,)).fetchone()
        if project is None or project['billing_area'] is None:
            raise ValueError('Mungon siperfaqja e faturimit.')
        area = float(project['billing_area'])
        if not math.isfinite(area) or area <= 0:
            raise ValueError('Siperfaqja e faturimit duhet te jete pozitive.')
        costs = conn.execute("""
            SELECT total_cost_mkd FROM project_materials WHERE project_id = ?
        """, (project_id,)).fetchall()
        if not costs or any(r['total_cost_mkd'] is None for r in costs):
            raise ValueError('Mungojne kostot e materialeve te ruajtura per objektin.')
        values = [float(r['total_cost_mkd']) for r in costs]
        if any(not math.isfinite(v) or v < 0 for v in values):
            raise ValueError('Kostot e materialeve nuk jane te vlefshme.')
        names = [project['finish_type']]
        if project['needs_plaster']:
            names.append('Mallter - shtese')
        price = 0.0
        for name in names:
            row = conn.execute('SELECT price_eur FROM services WHERE name = ?', (name,)).fetchone()
            if row is None or row['price_eur'] is None:
                raise ValueError(f'Mungon tarifa per {name}.')
            rate = float(row['price_eur'])
            if not math.isfinite(rate) or rate < 0:
                raise ValueError(f'Tarifa per {name} nuk eshte e vlefshme.')
            price += rate
        return area, price, round(sum(values), 2)
    finally:
        conn.close()


def calculate_finances(billing_area, price_m2, material_mkd, fx, labor_cost, overhead):
    values = (billing_area, price_m2, material_mkd, fx, labor_cost, overhead)
    if any(not math.isfinite(v) or v < 0 for v in values) or fx <= 0 or billing_area <= 0:
        raise ValueError('Parametrat financiare nuk jane te vlefshem.')
    revenue = round(billing_area * price_m2, 2)
    material_eur = round(material_mkd / fx, 2)
    total_cost = round(material_eur + labor_cost + overhead, 2)
    result = round(revenue - total_cost, 2)
    margin = result / revenue * 100 if revenue > 0 else None
    return revenue, material_eur, total_cost, result, margin


def save_draft_offer(project_id, material_mkd, labor_cost, revenue, fx, overhead,
                     active_days, paid_days, price_m2):
    # Shtojme fusha pa fshire ose ndryshuar regjistrimet ekzistuese.
    conn = get_connection()
    try:
        conn.execute('BEGIN IMMEDIATE')
        fields = {r['name'] for r in conn.execute('PRAGMA table_info(offers)')}
        for name, kind in (
            ('exchange_rate', 'REAL'), ('overhead_eur', 'REAL'),
            ('active_days', 'REAL'), ('paid_days', 'INTEGER'), ('price_m2_eur', 'REAL')
        ):
            if name not in fields:
                conn.execute(f'ALTER TABLE offers ADD COLUMN {name} {kind}')
        cursor = conn.execute("""
            INSERT INTO offers (project_id, material_cost_mkd, labor_cost_eur,
                total_price_eur, status, exchange_rate, overhead_eur,
                active_days, paid_days, price_m2_eur)
            VALUES (?, ?, ?, ?, 'Draft', ?, ?, ?, ?, ?)
        """, (project_id, material_mkd, labor_cost, revenue, fx, overhead,
              active_days, paid_days, price_m2))
        conn.commit()
        return cursor.lastrowid
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


# ==========================================
# LIDHJA ME SQLITE
# ==========================================

try:

    init_work_processes()
    workers = load_workers()

except Exception as e:

    st.error(f"Gabim ne databaze: {e}")

    st.stop()


# ==========================================
# NDERFAQJA KRYESORE
# ==========================================

st.title("👷 ISMAILI AI")

st.subheader(
    "Sistemi i rekomandimit te punetoreve"
)

st.success(
    "Databaza SQLite eshte lidhur me sukses!"
)

available_workers = [
    w for w in workers
    if w["available"] == 1
]

c1, c2, c3 = st.columns(3)

c1.metric(
    "Punetore gjithsej",
    len(workers)
)

c2.metric(
    "Punetore te lire",
    len(available_workers)
)

c3.metric(
    "Punetore te zene",
    len(workers) - len(available_workers)
)


# ==========================================
# REGJISTRIMI I PUNETOREVE
# ==========================================

with st.expander("Regjistro nje punetor te ri"):

    with st.form("new_worker"):

        name = st.text_input("Emri")

        a, b, c = st.columns(3)

        speed = a.slider(
            "Shpejtesia", 1, 5, 3
        )

        quality = b.slider(
            "Cilesia", 1, 5, 3
        )

        experience = c.number_input(
            "Pervoja ne vite",
            min_value=0,
            value=1
        )

        available = st.checkbox(
            "Punetori eshte i lire",
            value=True
        )

        submitted = st.form_submit_button(
            "Regjistro punetorin"
        )

        if submitted:

            if not name.strip():

                st.error("Vendos emrin.")

            else:

                try:

                    add_worker(
                        name.strip(),
                        speed,
                        quality,
                        experience,
                        int(available)
                    )

                    st.rerun()

                except Exception as e:

                    st.error(
                        f"Regjistrimi deshtoi: {e}"
                    )


# ==========================================
# MENAXHIMI I PUNETOREVE
# ==========================================

with st.expander(
    "Menaxho databazen e punetoreve"
):

    edited_workers = []

    with st.form("edit_workers"):

        for worker in workers:

            st.markdown(
                f"### {worker['name']}"
            )

            a, b, c, d = st.columns(4)

            speed = a.slider(
                "Shpejtesia",
                1, 5,
                int(worker["speed"] or 3),
                key=f"speed_{worker['id']}"
            )

            quality = b.slider(
                "Cilesia",
                1, 5,
                int(worker["quality"] or 3),
                key=f"quality_{worker['id']}"
            )

            experience = c.number_input(
                "Pervoja ne vite",
                min_value=0,
                value=int(
                    worker["experience"] or 0
                ),
                key=f"exp_{worker['id']}"
            )

            available = d.checkbox(
                "I lire",
                value=bool(worker["available"]),
                disabled=bool(worker["assigned_active"]),
                key=f"available_{worker['id']}"
            )

            edited_workers.append({
                "id": worker["id"],
                "speed": speed,
                "quality": quality,
                "experience": experience,
                "available": int(available)
            })

            st.divider()

        save = st.form_submit_button(
            "Ruaj ndryshimet ne databaze"
        )

        if save:

            try:

                update_workers(edited_workers)

                st.rerun()

            except Exception as e:

                st.error(
                    f"Ruajtja deshtoi: {e}"
                )


# ==========================================
# TABELA E PUNETOREVE
# ==========================================

st.divider()

st.subheader("Databaza e punetoreve")

table = []

for w in workers:

    table.append({
        "Punetori": w["name"],
        "Shpejtesia": w["speed"],
        "Cilesia": w["quality"],
        "Pervoja (vite)": w["experience"],
        "Statusi": (
            "I lire"
            if w["available"]
            else "I zene"
        )
    })

st.dataframe(
    table,
    width="stretch",
    hide_index=True
)


# ==========================================
# KERKESAT E KLIENTIT
# ==========================================

st.sidebar.header("Kerkesat e klientit")

priority = st.sidebar.radio(
    "Cili eshte prioriteti?",
    [
        "Shpejtesi",
        "Cilesi",
        "Balance"
    ],
    index=2
)

team_size = st.sidebar.number_input(
    "Numri i punetoreve",
    min_value=1,
    max_value=max(1, len(workers)),
    value=min(2, max(1, len(workers))),
    step=1
)


# ==========================================
# REKOMANDIMI I EKIPIT
# ==========================================

team, ranking = recommend_workers(
    workers,
    priority,
    team_size
)

st.divider()

st.subheader("Analiza e kritereve")

weights = WEIGHTS[priority]

a, b, c = st.columns(3)

a.metric(
    "Shpejtesia",
    f"{weights['speed'] * 100:.0f}%"
)

b.metric(
    "Cilesia",
    f"{weights['quality'] * 100:.0f}%"
)

c.metric(
    "Pervoja",
    f"{weights['experience'] * 100:.0f}%"
)

st.divider()

st.subheader("Ekipi i rekomanduar")

if not team:

    st.warning(
        "Nuk ka punetore te lire "
        "me profil te plotesuar."
    )

else:

    if len(team) < team_size:

        st.warning(
            "Nuk ka mjaftueshem punetore "
            "te lire per ekipin e kerkuar."
        )

    for w in team:

        with st.container(border=True):

            a, b, c, d, e = st.columns(5)

            a.markdown(
                f"**{w['name']}**"
            )

            b.metric(
                "Shpejtesia",
                f"{w['speed']}/5"
            )

            c.metric(
                "Cilesia",
                f"{w['quality']}/5"
            )

            d.metric(
                "Pervoja",
                f"{w['experience']} vite"
            )

            e.metric(
                "Piket",
                f"{w['score']:.1f}/100"
            )

            st.progress(
                w["score"] / 100
            )

    average_score = sum(
        w["score"] for w in team
    ) / len(team)

    st.metric(
        "Vleresimi mesatar i ekipit",
        f"{average_score:.2f}/100"
    )


# ==========================================
# RENDITJA E PUNETOREVE
# ==========================================

st.divider()

st.subheader(
    "Renditja e punetoreve te lire"
)

ranking_table = []

for i, w in enumerate(ranking, 1):

    ranking_table.append({
        "Renditja": i,
        "Punetori": w["name"],
        "Piket": w["score"],
        "Rekomanduar": (
            "Po" if i <= team_size else "Jo"
        )
    })

st.dataframe(
    ranking_table,
    width="stretch",
    hide_index=True
)

st.info(
    "Rekomandimi bazohet ne metoden "
    "Weighted Scoring. Punetoret e zene "
    "perjashtohen automatikisht. "
    "Vendimin perfundimtar e merr "
    "sipermarresi."
)

st.caption(
    "ISMAILI AI | SQLite Database | "
    "Moduli i punetoreve"
)

st.caption(
    "Version demonstrues me te dhena "
    "testuese. Peshat e kritereve jane "
    "te percaktuara manualisht."
)

# ==========================================
# CAKTIMI I EKIPIT NE OBJEKT
# ==========================================

st.divider()
st.subheader("Caktimi i ekipit ne objekt")
conn = get_connection()
try:
    projects = conn.execute("""
        SELECT p.id, p.name, p.actual_area, c.name AS client_name
        FROM projects p LEFT JOIN clients c ON c.id = p.client_id
        WHERE p.status = 'Ne planifikim'
        ORDER BY p.id DESC
    """).fetchall()
finally:
    conn.close()

if not projects:
    st.info("Nuk ka objekte ne planifikim.")
else:
    options = {p['id']: p for p in projects}
    selected_id = st.selectbox(
        "Zgjidh objektin", list(options),
        format_func=lambda i: f"#{i} - {options[i]['name']} ({options[i]['client_name'] or '-'})"
    )
    st.write(f"Siperfaqja reale: {options[selected_id]['actual_area'] or 0:.2f} m²")
    conn = get_connection()
    try:
        assigned = conn.execute("""
            SELECT w.name FROM project_workers pw
            JOIN workers w ON w.id = pw.worker_id
            WHERE pw.project_id = ?
        """, (selected_id,)).fetchall()
    finally:
        conn.close()

    if assigned:
        st.info("Ekipi i caktuar: " + ", ".join(w['name'] for w in assigned))
    elif len(team) != team_size:
        st.warning("Nuk ka mjaftueshem punetore per ekipin e kerkuar.")
    else:
        st.write("Ekipi i propozuar: " + ", ".join(w['name'] for w in team))
        if st.button("Konfirmo ekipin per objektin", type="primary"):
            conn = get_connection()
            try:
                conn.execute("BEGIN IMMEDIATE")
                project = conn.execute("SELECT status FROM projects WHERE id = ?", (selected_id,)).fetchone()
                if not project or project['status'] != 'Ne planifikim':
                    raise ValueError("Objekti nuk eshte me ne planifikim.")
                if conn.execute("SELECT 1 FROM project_workers WHERE project_id = ?", (selected_id,)).fetchone():
                    raise ValueError("Objekti tashme ka nje ekip.")
                for w in team:
                    updated = conn.execute("UPDATE workers SET available = 0 WHERE id = ? AND available = 1 AND NOT EXISTS (SELECT 1 FROM project_workers pw JOIN projects p ON p.id = pw.project_id WHERE pw.worker_id = workers.id AND p.status != 'Perfunduar')", (w['id'],))
                    if updated.rowcount != 1:
                        raise ValueError(f"Punetori {w['name']} nuk eshte me i lire.")
                    conn.execute("INSERT INTO project_workers (project_id, worker_id) VALUES (?, ?)", (selected_id, w['id']))
                conn.commit()
                st.session_state['assignment_success'] = f"Ekipi u caktua me sukses ne objektin #{selected_id}!"
            except Exception as e:
                conn.rollback()
                st.error(f"Caktimi deshtoi: {e}")
            finally:
                conn.close()
            if 'assignment_success' in st.session_state:
                st.rerun()

if 'assignment_success' in st.session_state:
    st.success(st.session_state.pop('assignment_success'))

# ==========================================
# VLERESIMI I KOHES DHE KOSTOS SE PUNES
# ==========================================

st.divider()
st.subheader("Vleresimi i kohes dhe kostos se punes")
st.caption("Vlera demonstruese, te ndryshueshme. Nuk jane matje reale te produktivitetit.")

if projects:
    conn = get_connection()
    try:
        job = conn.execute("""
            SELECT actual_area, object_type, finish_type, needs_plaster
            FROM projects WHERE id = ?
        """, (selected_id,)).fetchone()
        assigned_workers = conn.execute("""
            SELECT w.id, w.name, w.speed, w.daily_cost_eur
            FROM project_workers pw JOIN workers w ON w.id = pw.worker_id
            WHERE pw.project_id = ? ORDER BY w.id
        """, (selected_id,)).fetchall()
    finally:
        conn.close()

    if not assigned_workers:
        st.info("Cakto fillimisht ekipin per objektin.")
    elif not job or not job['actual_area'] or job['actual_area'] <= 0:
        st.warning("Objekti duhet te kete siperfaqe reale pozitive.")
    elif job['object_type'] not in ('I ri', 'I vjeter'):
        st.warning('Lloji i objektit nuk njihet.')
    elif job['finish_type'] not in ('Glet', 'Abrib'):
        st.warning("Lloji i perfundimit nuk njihet.")
    elif any(w['speed'] not in (1, 2, 3, 4, 5) for w in assigned_workers):
        st.warning("Ploteso shpejtesine e secilit punetor.")
    else:
        stored_rates = load_process_rates()
        with st.expander("Parametrat e llogaritjes", expanded=True):
            st.caption("Produktiviteti bazë për një punëtor me shpejtësi 3/5.")
            rates = {}
            cols = st.columns(2)
            for i, name in enumerate(DEFAULT_PROCESSES):
                rates[name] = cols[i % 2].number_input(
                    f"{name} (m²/ditë)", min_value=0.1,
                    value=float(stored_rates[name]), step=1.0,
                    key=f"process_rate_{name}")
            wages = {}
            for w in assigned_workers:
                stored = w['daily_cost_eur']
                wages[w['id']] = st.number_input(
                    f"Paga ditore - {w['name']} (€)", min_value=0.0,
                    value=float(stored if stored is not None and stored >= 0 else 40.0),
                    key=f"wage_{selected_id}_{w['id']}")
            if st.button("Ruaj produktivitetin dhe pagat ne databaze", key='save_work_params'):
                try:
                    save_work_parameters(rates, wages)
                    st.success("Produktiviteti dhe pagat u ruajten ne SQLite.")
                except Exception as e:
                    st.error(f"Ruajtja deshtoi: {e}")

        rows, total_days, paid_days, daily_cost, labor_cost = estimate_work(
            job, assigned_workers, rates, wages)
        st.write("Ekipi i caktuar: " + ", ".join(w['name'] for w in assigned_workers))
        st.write(f"Siperfaqja reale: {job['actual_area']:.2f} m²")
        st.dataframe(rows, hide_index=True)
        a, b, c, d = st.columns(4)
        a.metric("Koha aktive e vleresuar", f"{total_days:.2f} dite")
        b.metric("Dite te paguara", paid_days)
        c.metric("Kostoja ditore e ekipit", f"{daily_cost:.2f} €")
        d.metric("Kostoja e punetoreve", f"{labor_cost:.2f} €")
        st.caption("Model demonstrues: fazat llogariten me radhe per siperfaqen reale; ekipi punon se bashku. Lepak dhe Mrezh llogariten si nje proces i vetem kur objekti eshte i vjeter. Ditet totale rrumbullakosen lart per pagesen e ekipit. Nuk perfshihen tharja, transporti ose vonesat. Vleresimi mund te ruhet si oferte Draft ne seksionin financiar me poshte.")


        # ==========================================
        # ANALIZA FINANCIARE E OBJEKTIT
        # ==========================================
        st.divider()
        st.subheader("Analiza financiare e objektit")
        try:
            billing_area, price_m2, material_mkd = load_project_finances(selected_id)
            st.caption("Materialet merren nga kostot e ruajtura per objektin. Oferta llogaritet me tarifat aktuale te sherbimeve ne SQLite.")
            st.write(f"Siperfaqja per faturim: {billing_area:.2f} m² | Tarifa: {price_m2:.2f} €/m²")
            f1, f2 = st.columns(2)
            fx = f1.number_input("Kursi orientues: 1 EUR = MKD", min_value=1.0,
                                 value=61.5, step=0.1, key=f"finance_fx_{selected_id}")
            overhead = f2.number_input("Shpenzime shtese (transport, etj.) (€)",
                                       min_value=0.0, value=0.0, step=10.0,
                                       key=f"finance_overhead_{selected_id}")
            revenue, material_eur, total_cost, result, margin = calculate_finances(
                billing_area, price_m2, material_mkd, fx, labor_cost, overhead)
            st.dataframe([
                {"Pershkrimi": "Oferta per klientin", "EUR": revenue},
                {"Pershkrimi": "Materialet", "EUR": material_eur},
                {"Pershkrimi": "Punetoret", "EUR": round(labor_cost, 2)},
                {"Pershkrimi": "Shpenzime shtese", "EUR": overhead},
                {"Pershkrimi": "Kostoja totale", "EUR": total_cost},
            ], hide_index=True)
            f1, f2, f3 = st.columns(3)
            f1.metric("Oferta per klientin", f"{revenue:,.2f} €")
            f2.metric("Rezultati i parashikuar", f"{result:,.2f} €")
            f3.metric("Marzhi i parashikuar", f"{margin:.2f}%" if margin is not None else "-")
            if result < 0:
                st.warning("Kostot e vleresuara tejkalojne cmimin e ofertes.")
            st.info("Rezultati eshte para tatimeve dhe shpenzimeve te tjera qe nuk jane perfshire. Nuk eshte fitim neto i verifikuar.")
            if st.button("Ruaj si oferte Draft", key=f"save_offer_{selected_id}", type="primary"):
                offer_id = save_draft_offer(selected_id, material_mkd, labor_cost,
                    revenue, fx, overhead, total_days, paid_days, price_m2)
                st.success(f"Oferta Draft #{offer_id} u ruajt me sukses!")
            st.caption("Cdo klikim krijon nje oferte te re Draft. Oferta nuk dergohet te klienti dhe PDF nuk gjenerohet ende.")
            conn = get_connection()
            try:
                saved_offers = conn.execute("""
                    SELECT id AS ID, total_price_eur AS Oferta_EUR,
                           labor_cost_eur AS Punetoret_EUR, status AS Statusi
                    FROM offers WHERE project_id = ? ORDER BY id DESC
                """, (selected_id,)).fetchall()
            finally:
                conn.close()
            if saved_offers:
                st.write("Ofertat e ruajtura per objektin")
                st.dataframe([dict(r) for r in saved_offers], hide_index=True)
        except Exception as e:
            st.error(f"Gabim ne analizen financiare: {e}")
