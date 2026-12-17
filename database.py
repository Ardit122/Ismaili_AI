import sqlite3
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent / "ismaili_ai.db"


def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_database():

    conn = get_connection()

    conn.executescript("""

    CREATE TABLE IF NOT EXISTS materials (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT UNIQUE NOT NULL,
        product TEXT NOT NULL,
        consumption REAL NOT NULL,
        package_size REAL NOT NULL,
        unit TEXT NOT NULL,
        price_mkd REAL NOT NULL,
        supplier TEXT,
        verified INTEGER DEFAULT 0
    );

    CREATE TABLE IF NOT EXISTS workers (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT UNIQUE NOT NULL,
        speed INTEGER CHECK(speed BETWEEN 1 AND 5),
        quality INTEGER CHECK(quality BETWEEN 1 AND 5),
        experience INTEGER,
        available INTEGER DEFAULT 1,
        daily_cost_eur REAL
    );

    CREATE TABLE IF NOT EXISTS services (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT UNIQUE NOT NULL,
        price_eur REAL NOT NULL,
        unit TEXT DEFAULT 'm2'
    );

    CREATE TABLE IF NOT EXISTS clients (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL,
        phone TEXT,
        email TEXT,
        address TEXT
    );

    CREATE TABLE IF NOT EXISTS projects (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        client_id INTEGER,
        name TEXT NOT NULL,
        object_type TEXT,
        finish_type TEXT,
        gross_area REAL,
        actual_area REAL,
        billing_area REAL,
        ceiling_area REAL,
        column_length REAL,
        beam_length REAL,
        needs_plaster INTEGER DEFAULT 0,
        status TEXT DEFAULT 'Ne planifikim',
        created_at TEXT DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY(client_id) REFERENCES clients(id)
    );

    CREATE TABLE IF NOT EXISTS project_photos (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        project_id INTEGER NOT NULL,
        photo_path TEXT NOT NULL,
        reference_length REAL,
        reference_unit TEXT DEFAULT 'm',
        FOREIGN KEY(project_id) REFERENCES projects(id)
    );

    CREATE TABLE IF NOT EXISTS project_materials (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        project_id INTEGER NOT NULL,
        material_id INTEGER NOT NULL,
        quantity REAL,
        packages INTEGER,
        total_cost_mkd REAL,
        FOREIGN KEY(project_id) REFERENCES projects(id),
        FOREIGN KEY(material_id) REFERENCES materials(id)
    );

    CREATE TABLE IF NOT EXISTS project_workers (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        project_id INTEGER NOT NULL,
        worker_id INTEGER NOT NULL,
        UNIQUE(project_id, worker_id),
        FOREIGN KEY(project_id) REFERENCES projects(id),
        FOREIGN KEY(worker_id) REFERENCES workers(id)
    );

    CREATE TABLE IF NOT EXISTS offers (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        project_id INTEGER NOT NULL,
        material_cost_mkd REAL,
        labor_cost_eur REAL,
        total_price_eur REAL,
        status TEXT DEFAULT 'Draft',
        pdf_path TEXT,
        created_at TEXT DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY(project_id) REFERENCES projects(id)
    );

    """)

    # Te dhenat fillestare te materialeve
    # Cmimet dhe konsumi jane referente, ende te paverifikuara

    materials = [
        ("Lepak", "THRAKON THC 404", 3.75, 25, "kg", 410, "Mega"),
        ("Mrezh", "Rrjete fasade 145g", 1.05, 1, "m2", 25, "Mega"),
        ("Podllog Glet", "JUB Akril Emulzija", 0.095, 5, "kg", 850, "Agnesa"),
        ("Podllog Abrib", "THRAKON GLX 494", 0.225, 25, "kg", 1850, "Baukon"),
        ("Glet", "JUBOGLET Classic", 1.25, 25, "kg", 545, "Agnesa"),
        ("Abrib", "THRAKON DEC 428", 2.5, 25, "kg", 1414, "Baukon"),
        ("Ngjyre", "JUPOL Classic", 0.17, 15, "L", 1360, "Agnesa"),
        ("Mallter", "Knauf MP 75 L", 10.0, 30, "kg", 618, "Knauf")
    ]

    conn.executemany("""
        INSERT OR IGNORE INTO materials
        (name, product, consumption, package_size,
         unit, price_mkd, supplier)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """, materials)

    # Te dhenat testuese te punetoreve
    # Emri, shpejtesia, cilesia, pervoja, disponueshmeria

    workers = [
        ("Ardit", 5, 4, 7, 1),
        ("Arian", 3, 5, 9, 0),
        ("Ardian", 4, 4, 6, 1),
        ("Erblin", 5, 3, 4, 1),
        ("Lorik", 3, 4, 3, 0),
        ("Enes", 4, 5, 8, 1)
    ]

    conn.executemany("""
        INSERT OR IGNORE INTO workers
        (name, speed, quality, experience, available)
        VALUES (?, ?, ?, ?, ?)
    """, workers)

    # Cmimet reale te firmes

    services = [
        ("Glet", 17, "m2"),
        ("Abrib", 16, "m2"),
        ("Mallter - shtese", 2, "m2")
    ]

    conn.executemany("""
        INSERT OR IGNORE INTO services
        (name, price_eur, unit)
        VALUES (?, ?, ?)
    """, services)

    conn.commit()

    print("=" * 45)
    print("ISMAILI AI - DATABASE")
    print("=" * 45)
    print("Databaza u krijua me sukses!")
    print(f"Lokacioni: {DB_PATH}")

    tables = [
        "materials",
        "workers",
        "services",
        "clients",
        "projects",
        "project_photos",
        "project_materials",
        "project_workers",
        "offers"
    ]

    for table in tables:
        count = conn.execute(
            f"SELECT COUNT(*) FROM {table}"
        ).fetchone()[0]

        print(f"{table}: {count} regjistrime")

    conn.close()


if __name__ == "__main__":
    init_database()