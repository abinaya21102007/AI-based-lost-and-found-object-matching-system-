# ReclaimAI — AI-Based Lost & Found Object Matching System

An end-to-end multimodal AI matching system that automatically pairs **Lost** and **Found** item reports by combining **natural language text similarity**, **spatial visual image embeddings**, and **geospatial/temporal proximity scoring**. Built with 100% free, open-source Python libraries and zero external API dependencies.

## Overview

Traditional lost-and-found logs rely on manual keyword searches that fail when two people describe the same object differently (for example, *"Navy Blue Laptop Backpack"* vs. *"Blue Padded Laptop Bag"*). ReclaimAI solves this by computing a weighted hybrid similarity score across three modalities:

1. **Text Semantics (`scikit-learn` TF-IDF):** Unigram and bigram cosine similarity across item titles, descriptions, brands, colors, and locations.
2. **Visual Embeddings (`Pillow` + `NumPy`):** A 114-dimensional spatial 3x3 grid HSV color histogram and edge-energy descriptor that compares uploaded object photos without requiring heavy GPU models.
3. **Contextual & Geospatial Proximity:** Category alignment, Haversine GPS distance decay, and report timestamp proximity.

## Key Features

- **Automated Lost ↔ Found Pair Matcher:** Select any Lost or Found report to rank top candidate matches with adjustable modality weights and side-by-side photo/attribute verification cards.
- **Instant Text & Photo Search:** Query the inventory on the fly using free-text descriptions, an uploaded photo, or both combined.
- **Live Item Intake & Indexing:** Submit new Lost or Found reports with optional image uploads—records are persisted to CSV and indexed immediately.
- **Ready-to-Run Multimodal Dataset:** Includes 14 realistic Lost and Found records (`data/lost_found_items.csv`) paired with 14 sample item images (`data/sample_images/`).

## Tech Stack

- **Frontend / UI:** Streamlit, Plotly
- **Machine Learning & NLP:** scikit-learn (`TfidfVectorizer`, `cosine_similarity`), NumPy
- **Computer Vision & Image Processing:** Pillow (PIL)
- **Data Storage:** Pandas, CSV

## Project Structure

```text
ai_lost_and_found_matcher/
├── app.py                        # Main Streamlit web application & side-by-side matcher UI
├── matching_engine.py            # Multimodal text + visual + geospatial matching engine
├── requirements.txt              # Open-source Python dependencies
├── README.md                     # Project documentation
└── data/
    ├── lost_found_items.csv      # Sample Lost & Found records with GPS & metadata
    └── sample_images/            # Paired sample object images for visual matching
```

## Setup & Run Instructions

1. **Extract the archive and navigate into the project folder:**
   ```bash
   unzip ai_lost_and_found_matcher.zip
   cd ai_lost_and_found_matcher
   ```

2. **Create a virtual environment (recommended) and install dependencies:**
   ```bash
   python -m venv venv
   source venv/bin/activate        # On Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```

3. **Launch the Streamlit application:**
   ```bash
   streamlit run app.py
   ```

4. Open the local URL displayed in your terminal (typically `http://localhost:8501`).
