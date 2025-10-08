-- Minimal, idempotent schema
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS startups(
  startup_id    INTEGER PRIMARY KEY AUTOINCREMENT,
  name          TEXT UNIQUE NOT NULL,
  website       TEXT,
  country       TEXT,
  cluster       INTEGER
);

CREATE TABLE IF NOT EXISTS platforms(
  platform_id   INTEGER PRIMARY KEY AUTOINCREMENT,
  name          TEXT UNIQUE NOT NULL
);

CREATE TABLE IF NOT EXISTS platform_identifiers(
  ident_id      INTEGER PRIMARY KEY AUTOINCREMENT,
  startup_id    INTEGER NOT NULL,
  platform_id   INTEGER NOT NULL,
  external_id   TEXT,
  url           TEXT,
  UNIQUE(startup_id, platform_id),
  FOREIGN KEY(startup_id) REFERENCES startups(startup_id),
  FOREIGN KEY(platform_id) REFERENCES platforms(platform_id)
);

CREATE TABLE IF NOT EXISTS reviews(
  review_pk         INTEGER PRIMARY KEY AUTOINCREMENT,
  review_id         TEXT UNIQUE,               -- stable per review (prefixed by platform)
  startup_id        INTEGER NOT NULL,
  platform_id       INTEGER NOT NULL,
  platform_review_id TEXT,                     -- raw review id on the platform
  title             TEXT,
  content           TEXT,
  rating_original   REAL,
  rating_scale_max  REAL,
  rating_norm01     REAL,
  review_date       TEXT,
  language          TEXT,
  country_code      TEXT,
  app_version       TEXT,
  reviewer_name     TEXT,
  reviewer_role     TEXT,
  review_url        TEXT,
  raw_json          TEXT,
  FOREIGN KEY(startup_id) REFERENCES startups(startup_id),
  FOREIGN KEY(platform_id) REFERENCES platforms(platform_id)
);

CREATE INDEX IF NOT EXISTS idx_reviews_startup  ON reviews(startup_id);
CREATE INDEX IF NOT EXISTS idx_reviews_platform ON reviews(platform_id);
CREATE INDEX IF NOT EXISTS idx_reviews_date     ON reviews(review_date);
