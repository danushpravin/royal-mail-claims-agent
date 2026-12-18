"""Synthetic parcel tracking database"""
import sqlite3
from pathlib import Path

DB_PATH = Path(__file__).resolve().parents[2] / "data" / "tracking.db"

def get_connection():
    """Create a connection to the SQLite database."""
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row  # Enable named column access
    connection.execute('PRAGMA foreign_keys=ON')
    return connection

def initialise_database():
    """Create tracking tables and insert synthetic records"""

    with get_connection() as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS tracking_records (
                tracking_reference TEXT PRIMARY KEY,
                posting_status TEXT NOT NULL,
                accepted_at TEXT,
                origin TEXT,
                destination TEXT
                )
            """)

        connection.execute("""
            CREATE TABLE IF NOT EXISTS tracking_events (
                event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                tracking_reference TEXT NOT NULL,
                event_type TEXT NOT NULL,
                event_location TEXT,
                event_time TEXT,
                FOREIGN KEY (tracking_reference)
                    REFERENCES tracking_records (tracking_reference)
                )
            """)

        records = [
            ("RM10001", "accepted", "2026-12-15 09:30", "London", "Manchester"),
            ("RM10002", "accepted", "2026-12-15 11:00", "Bristol", "London"),
            ("RM10003", "label_created", None, "London", "Leeds"),
            ("RM10004", "accepted", "2026-12-16 08:15", "Birmingham", "London"),
        ]

        connection.executemany("""
            INSERT OR IGNORE INTO tracking_records
            (tracking_reference, posting_status, accepted_at, origin, destination)
            VALUES (?, ?, ?, ?, ?)
        """, records)

        events = [
            ("RM10001", "Parcel accepted", "London", "2026-12-15 09:30"),
            ("RM10001", "Arrived at sorting centre", "London", "2026-12-15 14:00"),
            ("RM10001", "In transit", "Milton Keynes", "2026-12-16 02:00"),
            ("RM10002", "Parcel accepted", "Bristol", "2026-12-15 11:00"),
            ("RM10002", "In transit", "Reading", "2026-12-15 20:00"),
            ("RM10004", "Parcel accepted", "Birmingham", "2026-12-16 08:15"),
        ]

        connection.executemany("""
            INSERT INTO tracking_events
            (tracking_reference, event_type, event_location, event_time)
            SELECT ?,?,?,?
            WHERE NOT EXISTS (
                SELECT 1 FROM tracking_events
                WHERE tracking_reference = ?
                AND event_type = ?
                AND event_time = ?
            )
        """, [
            (*event, event[0], event[1], event[3])
            for event in events
         ])

def lookup_tracking(tracking_reference: str) -> dict | None:
    """Look up a tracking record and its events."""

    with get_connection() as connection:
        rows = connection.execute("""
            SELECT
                r.tracking_reference,
                r.posting_status,
                r.accepted_at,
                r.origin,
                r.destination,
                e.event_type,
                e.event_location,
                e.event_time
            FROM tracking_records AS r
            LEFT JOIN tracking_events AS e
                ON r.tracking_reference = e.tracking_reference
            WHERE r.tracking_reference = ?
            ORDER BY e.event_time
        """, (tracking_reference,)).fetchall()

    if not rows:
        return None

    first = rows[0]

    return {
        "tracking_reference": first["tracking_reference"],
        "posting_status": first["posting_status"],
        "accepted_at": first["accepted_at"],
        "origin": first["origin"],
        "destination": first["destination"],
        "posting_verified": first["posting_status"] == "accepted",
        "events": [
            {
                "event_type": row["event_type"],
                "location": row["event_location"],
                "time": row["event_time"],
            }
            for row in rows
            if row["event_type"] is not None
        ],
    }


if __name__ == "__main__":
    initialise_database()
    print("Synthetic tracking database initialised.")
    print(lookup_tracking("RM10001"))
