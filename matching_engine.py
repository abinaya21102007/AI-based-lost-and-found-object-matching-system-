"""
matching_engine.py
Implements a multimodal AI matching pipeline for Lost & Found items using
100% open-source libraries (scikit-learn, NumPy, Pandas, Pillow):
  1. Text Semantic Similarity: TF-IDF (unigrams + bigrams) cosine similarity on title, brand, color, and description.
  2. Visual Feature Similarity: Multi-channel HSV color histograms + spatial grid color moments + edge/aspect descriptors.
  3. Metadata & Geospatial Proximity: Category exact/soft alignment, Haversine distance decay, and date proximity.
"""

import os
from math import radians, sin, cos, sqrt, atan2
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from PIL import Image, ImageFilter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def haversine_meters(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Computes great-circle distance in meters between two GPS coordinates."""
    r = 6371000.0
    phi1, phi2 = radians(lat1), radians(lat2)
    dphi = radians(lat2 - lat1)
    dlambda = radians(lon2 - lon1)
    a = sin(dphi / 2.0) ** 2 + cos(phi1) * cos(phi2) * sin(dlambda / 2.0) ** 2
    return 2.0 * r * atan2(sqrt(a), sqrt(1.0 - a))


def extract_visual_embedding(image_input) -> np.ndarray:
    """
    Extracts a compact, L2-normalized 114-dimensional visual descriptor from an image
    (file path, file-like buffer, or PIL.Image):
      - 3x3 spatial grid HSV color histograms (9 cells x 12 bins = 108 dims)
      - Global edge/shape density signature (6 dims)
    """
    if isinstance(image_input, Image.Image):
        img = image_input.convert("RGB")
    else:
        img = Image.open(image_input).convert("RGB")

    img = img.resize((120, 120))
    hsv = np.asarray(img.convert("HSV"), dtype=np.float32)

    # 3x3 spatial color distribution (captures object body vs background & accent regions)
    grid_hists = []
    step = 40
    for r in range(3):
        for c in range(3):
            patch = hsv[r * step : (r + 1) * step, c * step : (c + 1) * step]
            h_hist, _ = np.histogram(patch[:, :, 0], bins=6, range=(0, 256))
            s_hist, _ = np.histogram(patch[:, :, 1], bins=3, range=(0, 256))
            v_hist, _ = np.histogram(patch[:, :, 2], bins=3, range=(0, 256))
            cell_vec = np.concatenate([h_hist, s_hist, v_hist]).astype(np.float32)
            cell_vec /= (np.linalg.norm(cell_vec) + 1e-6)
            grid_hists.append(cell_vec)

    # Global edge energy profile (captures object silhouette / structure)
    edges = np.asarray(img.convert("L").filter(ImageFilter.FIND_EDGES), dtype=np.float32)
    edge_hist, _ = np.histogram(edges, bins=6, range=(0, 256))
    edge_vec = edge_hist.astype(np.float32) / (np.linalg.norm(edge_hist) + 1e-6)

    feat = np.concatenate([np.concatenate(grid_hists), edge_vec])
    return feat / (np.linalg.norm(feat) + 1e-6)


class MultimodalLostFoundMatcher:
    """
    Ranks candidate Lost <-> Found pairs using weighted multimodal similarity:
      - Textual description & attribute TF-IDF similarity
      - Visual image embedding cosine similarity
      - Category, color, location proximity, and report date alignment
    """

    def __init__(self, csv_path: str = "data/lost_found_items.csv"):
        self.csv_path = csv_path
        self.df = pd.read_csv(csv_path)
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True)
        self.text_matrix = None
        self.visual_embeddings: Dict[str, np.ndarray] = {}
        self.rebuild_index()

    def _compose_text(self, row: pd.Series) -> str:
        return (
            f"{row['title']} {row['title']} "
            f"{row['category']} {row['color']} {row['color']} "
            f"{row.get('brand', '')} {row['description']} {row['location']}"
        )

    def rebuild_index(self):
        """Rebuilds TF-IDF text matrix and caches visual embeddings for all records."""
        corpus = [self._compose_text(row) for _, row in self.df.iterrows()]
        self.text_matrix = self.vectorizer.fit_transform(corpus)

        self.visual_embeddings = {}
        for _, row in self.df.iterrows():
            img_path = str(row.get("image_path", ""))
            if img_path and os.path.exists(img_path):
                try:
                    self.visual_embeddings[row["item_id"]] = extract_visual_embedding(img_path)
                except Exception:
                    pass

    def add_item(self, record: Dict, uploaded_image: Optional[Image.Image] = None) -> str:
        """Persists a new Lost or Found item (and optional image) and updates the search index."""
        prefix = "LST" if record["status"] == "Lost" else "FND"
        next_num = 100 + len(self.df) + 1
        item_id = f"{prefix}-{next_num}"
        record["item_id"] = item_id

        if uploaded_image is not None:
            os.makedirs("data/sample_images", exist_ok=True)
            save_path = f"data/sample_images/{item_id.lower()}.png"
            uploaded_image.convert("RGB").resize((240, 240)).save(save_path)
            record["image_path"] = save_path
        else:
            record["image_path"] = ""

        self.df = pd.concat([self.df, pd.DataFrame([record])], ignore_index=True)
        self.df.to_csv(self.csv_path, index=False)
        self.rebuild_index()
        return item_id

    def find_matches_for_item(
        self,
        query_item_id: str,
        weights: Tuple[float, float, float] = (0.45, 0.35, 0.20),
        top_k: int = 5,
    ) -> pd.DataFrame:
        """
        Matches a selected item against all items of the opposite status (Lost <-> Found).
        weights = (w_text, w_visual, w_context)
        """
        q_idx_list = self.df.index[self.df["item_id"] == query_item_id].tolist()
        if not q_idx_list:
            return pd.DataFrame()

        q_idx = q_idx_list[0]
        q_row = self.df.iloc[q_idx]
        target_status = "Found" if q_row["status"] == "Lost" else "Lost"

        candidate_indices = self.df.index[self.df["status"] == target_status].tolist()
        if not candidate_indices:
            return pd.DataFrame()

        w_text, w_vis, w_ctx = weights
        q_text_vec = self.text_matrix[q_idx]
        text_sims = cosine_similarity(q_text_vec, self.text_matrix[candidate_indices]).flatten()
        q_vis_vec = self.visual_embeddings.get(query_item_id)

        results = []
        for pos, c_idx in enumerate(candidate_indices):
            c_row = self.df.iloc[c_idx]
            t_score = float(text_sims[pos])

            # Visual similarity (falls back gracefully if one item lacks an image)
            c_vis_vec = self.visual_embeddings.get(c_row["item_id"])
            if q_vis_vec is not None and c_vis_vec is not None:
                v_score = float(np.clip(np.dot(q_vis_vec, c_vis_vec), 0.0, 1.0))
                eff_w_text, eff_w_vis, eff_w_ctx = w_text, w_vis, w_ctx
            else:
                v_score = 0.0
                total_non_vis = (w_text + w_ctx) or 1.0
                eff_w_text = w_text / total_non_vis
                eff_w_vis = 0.0
                eff_w_ctx = w_ctx / total_non_vis

            # Contextual metadata score (category + color + GPS proximity + date proximity)
            cat_match = 1.0 if str(q_row["category"]) == str(c_row["category"]) else 0.0
            color_match = 1.0 if str(q_row["color"]).lower() == str(c_row["color"]).lower() else 0.0

            dist_m = haversine_meters(
                float(q_row["lat"]), float(q_row["lon"]),
                float(c_row["lat"]), float(c_row["lon"]),
            )
            geo_score = float(np.exp(-dist_m / 600.0))  # ~1.0 within 50m, decays smoothly over 600m

            day_diff = abs((pd.to_datetime(q_row["date_reported"]) - pd.to_datetime(c_row["date_reported"])).days)
            time_score = float(np.exp(-day_diff / 7.0))

            ctx_score = 0.40 * cat_match + 0.25 * color_match + 0.20 * geo_score + 0.15 * time_score
            hybrid_score = eff_w_text * t_score + eff_w_vis * v_score + eff_w_ctx * ctx_score

            results.append({
                "match_item_id": c_row["item_id"],
                "title": c_row["title"],
                "category": c_row["category"],
                "color": c_row["color"],
                "brand": c_row.get("brand", ""),
                "location": c_row["location"],
                "date_reported": c_row["date_reported"],
                "distance_m": round(dist_m, 1),
                "hybrid_score": round(hybrid_score * 100, 1),
                "text_score": round(t_score * 100, 1),
                "visual_score": round(v_score * 100, 1),
                "context_score": round(ctx_score * 100, 1),
                "description": c_row["description"],
                "contact_name": c_row["contact_name"],
                "contact_email": c_row["contact_email"],
                "image_path": c_row.get("image_path", ""),
            })

        res_df = pd.DataFrame(results).sort_values(by="hybrid_score", ascending=False).head(top_k)
        return res_df.reset_index(drop=True)

    def search_by_ad_hoc_query(
        self,
        query_text: str,
        target_status: str = "Found",
        query_image: Optional[Image.Image] = None,
        top_k: int = 5,
    ) -> pd.DataFrame:
        """Allows instant search using free-text description and/or an uploaded photo without saving a record."""
        subset_indices = self.df.index[self.df["status"] == target_status].tolist()
        if not subset_indices:
            return pd.DataFrame()

        has_text = bool(query_text.strip())
        has_img = query_image is not None

        if has_text:
            q_vec = self.vectorizer.transform([query_text])
            t_sims = cosine_similarity(q_vec, self.text_matrix[subset_indices]).flatten()
        else:
            t_sims = np.zeros(len(subset_indices))

        q_vis = extract_visual_embedding(query_image) if has_img else None

        rows = []
        for pos, idx in enumerate(subset_indices):
            row = self.df.iloc[idx]
            t_score = float(t_sims[pos])
            c_vis = self.visual_embeddings.get(row["item_id"])
            v_score = float(np.clip(np.dot(q_vis, c_vis), 0.0, 1.0)) if (q_vis is not None and c_vis is not None) else 0.0

            if has_text and has_img:
                overall = 0.55 * t_score + 0.45 * v_score
            elif has_img:
                overall = v_score
            else:
                overall = t_score

            rows.append({
                "item_id": row["item_id"],
                "title": row["title"],
                "category": row["category"],
                "color": row["color"],
                "location": row["location"],
                "date_reported": row["date_reported"],
                "match_score": round(overall * 100, 1),
                "text_score": round(t_score * 100, 1),
                "visual_score": round(v_score * 100, 1),
                "description": row["description"],
                "contact_name": row["contact_name"],
                "contact_email": row["contact_email"],
                "image_path": row.get("image_path", ""),
            })

        return pd.DataFrame(rows).sort_values(by="match_score", ascending=False).head(top_k).reset_index(drop=True)
