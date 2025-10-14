import pandas as pd

# === CONFIG ===
base_file = "../data/startups.csv"
merge_file = "./ai_startup_chatgpt.csv"
output_file = "startups_merged.csv"
# ===============

# Read both CSVs
startups = pd.read_csv(base_file)
ai = pd.read_csv(merge_file, sep=';')

# Normalize column names
ai.columns = ai.columns.str.strip().str.lower().str.replace(' ', '_')
startups.columns = startups.columns.str.strip().str.lower()

# Define mapping from ai_startup_chatgpt.csv → startups.csv
mapping = {
    "startup_name": "name",
    "website": "website",
    "country": "country",
    "google_play_id": "google_play_store",
    "ios_id": "ios_store",
    "g2_id": "g2",
    "trustpilot_id": "trustpilot"
}

# Make a copy for output
merged = startups.copy()

# === STEP 1: Update existing rows ===
for _, row in ai.iterrows():
    name = str(row.get("startup_name", "")).strip()
    if not name:
        continue

    # Find matching startup by name (case-insensitive)
    match = merged["name"].str.lower().str.strip() == name.lower()
    if match.any():
        idx = merged[match].index[0]

        # Fill missing values in existing row
        for src_col, dest_col in mapping.items():
            if src_col in ai.columns and dest_col in merged.columns:
                value = row.get(src_col, "")
                if pd.notna(value) and str(value).strip():
                    if pd.isna(merged.at[idx, dest_col]) or str(merged.at[idx, dest_col]).strip() == "":
                        merged.at[idx, dest_col] = value
    else:
        # === STEP 2: Add as new row if not found ===
        new_row = {col: "" for col in merged.columns}
        for src_col, dest_col in mapping.items():
            if src_col in ai.columns and dest_col in merged.columns:
                new_row[dest_col] = row.get(src_col, "")
        merged = pd.concat([merged, pd.DataFrame([new_row])], ignore_index=True)

# === Save merged result ===
merged.to_csv(output_file, index=False)
print(f"✅ Merged and appended data saved to {output_file}")
