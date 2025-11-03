CSV_PATH = "data/startups_updated.csv"
DB_PATH = "db/reviews.sqlite"

# Defaults for all fetchers
DEFAULT_LIMIT = 2000
LANG = "en"
PREFER_COUNTRY = "CA"
FALLBACK_COUNTRY = "US"

# Platform names
GP_NAME = "google_play"
AS_NAME = "app_store"
G2_NAME = "g2"
TP_NAME = "trustpilot"

# Rating scale
RATING_SCALE_MAX = 5.0

# G2 via Apify
APIFY_ACTOR_ID = "4KGEKf1EUjmYW76dd"  # keep your existing actor if you have one

# Language filtering
ENGLISH_ONLY = True           # set False to keep all languages
ENABLE_LANGDETECT = False     # set True to use langdetect on text content
ENGLISH_DETECT_MIN_PROB = 0.80  # only used if ENABLE_LANGDETECT = True

# English storefronts you want to try, in order of preference after PREFER_COUNTRY
ENGLISH_STOREFRONTS = ["us", "gb", "au", "ie", "nz", "sg"]
