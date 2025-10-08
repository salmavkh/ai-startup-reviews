import os, sqlite3, json
from config import DB_PATH

def get_connection():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    first_time = not os.path.exists(DB_PATH)
    conn = sqlite3.connect(DB_PATH)
    if first_time:
        create_tables(conn)
    return conn

def create_tables(conn):
    with open('db/init_db.sql', 'r') as f:
        conn.executescript(f.read())
    conn.commit()

def insert_reviews(startup_id, platform_id, reviews):
    conn = get_connection()
    cur = conn.cursor()
    for r in reviews:
        cur.execute('''
            INSERT OR IGNORE INTO reviews (
                startup_id, platform_id, platform_review_id, rating_raw,
                title, body, username, country, language, created_at, source_url, raw_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            startup_id, platform_id, r.get('platform_review_id'),
            r.get('rating_raw'), r.get('title'), r.get('body'),
            r.get('username'), r.get('country'), r.get('language'),
            r.get('created_at'), r.get('source_url'),
            json.dumps(r, ensure_ascii=False)
        ))
    conn.commit()
    conn.close()
