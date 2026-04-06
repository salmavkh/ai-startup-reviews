import pandas as pd

# === CONFIG ===
base_file = "data/startups.csv"
merge_file = "get_reviews/helper/ai_startup_chatgpt.csv"
output_file = "get_reviews/helper/startups_merged.csv"
# ===============

# Read both CSVs
startups = pd.read_csv(base_file)
ai = pd.read_csv(merge_file, sep=';')

# Normalize column names
ai.columns = ai.columns.str.strip().str.lower().str.replace(' ', '_')
startups.columns = startups.columns.str.strip().str.lower()

# Only take rows marked Available (case-insensitive, safe for NaN)
if "availability" in ai.columns:
    ai = ai[ai["availability"].astype(str).str.strip().str.lower() == "available"]

# Map from ai_startup_chatgpt.csv → startups.csv
mapping = {
    "startup_name": "name",
    "website": "website",
    "country": "country",
    "google_play_id": "google_play_store",
    "ios_id": "ios_store",
    "g2_id": "g2",
    "trustpilot_id": "trustpilot",
    "cluster": "cluster",  # <-- include cluster
}

merged = startups.copy()

updated_count = 0
added_count = 0

# Build a quick lookup for existing names to speed matching
merged["__key"] = merged["name"].astype(str).str.strip().str.lower()

for _, row in ai.iterrows():
    name_val = str(row.get("startup_name", "")).strip()
    if not name_val:
        continue

    key = name_val.lower()

    # Try to find a match by name (case-insensitive)
    match_idx = merged.index[merged["__key"] == key]

    if len(match_idx) > 0:
        idx = match_idx[0]
        changed = False

        # Fill only blank cells
        for src_col, dest_col in mapping.items():
            if src_col in ai.columns and dest_col in merged.columns:
                value = row.get(src_col, "")
                if pd.notna(value) and str(value).strip():
                    existing = merged.at[idx, dest_col] if dest_col in merged.columns else ""
                    if pd.isna(existing) or str(existing).strip() == "":
                        merged.at[idx, dest_col] = value
                        changed = True

        if changed:
            updated_count += 1
    else:
        # Create a new row with all target columns present
        new_row = {col: "" for col in merged.columns if col != "__key"}
        for src_col, dest_col in mapping.items():
            if src_col in ai.columns and dest_col in new_row:
                new_row[dest_col] = row.get(src_col, "")
        # Ensure name is set (primary key for our merge logic)
        new_row["name"] = new_row.get("name", name_val) or name_val

        # Append and set the key
        merged = pd.concat([merged.drop(columns=["__key"]), pd.DataFrame([new_row])], ignore_index=True)
        merged["__key"] = merged["name"].astype(str).str.strip().str.lower()
        added_count += 1

# Drop helper col and save
merged = merged.drop(columns=["__key"])
merged.to_csv(output_file, index=False)

print(f"✅ Saved to {output_file}")
print(f"Updated existing startups: {updated_count}")
print(f"Added new startups: {added_count}")
