import os
import joblib
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

import pandas as pd
import numpy as np
from pymongo import MongoClient
from datetime import datetime

# ==========================================
# FASTAPI APP
# ==========================================

app = FastAPI(
    title="AURA Valuation System"
)

# ==========================================
# MONGODB CONNECTION
# ==========================================

client = MongoClient(
    "mongodb://localhost:27017/"
)

db = client["housing_app"]

collection = db["prediction"]
# ==========================================
# LOAD ML MODEL FILES
# ==========================================

rf_model = joblib.load(
    "models/deployment_model.pkl"
)

scaler = joblib.load(
    "models/deployment_scaler.pkl"
)

deployment_columns = joblib.load(
    "models/deployment_columns.pkl"
)


# ==========================================
# LOAD INTERNATIONAL DATASET
# ==========================================

def load_recommendations():

    path = "data/world_real_estate.csv"

    if not os.path.exists(path):

        return pd.DataFrame()

    df = pd.read_csv(path)

    df = df[
        [
            "country",
            "location",
            "apartment_bedrooms",
            "apartment_bathrooms",
            "apartment_total_area",
            "price_in_USD",
            "title"
        ]
    ]

    # CLEAN AREA COLUMN
    df["apartment_total_area"] = (
        df["apartment_total_area"]
        .astype(str)
        .str.replace(" m²", "", regex=False)
    )

    df["apartment_total_area"] = pd.to_numeric(
        df["apartment_total_area"],
        errors="coerce"
    )

    # REMOVE NULLS
    df = df.dropna().reset_index(drop=True)

    return df


recommend_df = load_recommendations()


# ==========================================
# INPUT MODEL
# ==========================================

class PropertyInput(BaseModel):

    total_space: float

    bedrooms: int

    bathrooms: int

    garage_cars: int

    year_built: int


# ==========================================
# SERVE HTML
# ==========================================

@app.get("/", response_class=HTMLResponse)
async def serve_user_interface():

    with open("index.html", "r") as f:

        return f.read()


# ==========================================
# PROPERTY EVALUATION API
# ==========================================

@app.post("/api/evaluate")
async def evaluate_property(payload: PropertyInput):


    # ==========================================
    # CREATE INPUT DATA
    # ==========================================

    input_data = pd.DataFrame({

        "Gr Liv Area": [payload.total_space],

        "Bedroom AbvGr": [payload.bedrooms],

        "Full Bath": [payload.bathrooms],

        "Garage Cars": [payload.garage_cars],

        "Year Built": [payload.year_built]

    })


    # ==========================================
    # ADD MISSING COLUMNS
    # ==========================================

    for column in deployment_columns:

        if column not in input_data.columns:

            input_data[column] = 0


    # ==========================================
    # REORDER COLUMNS
    # ==========================================

    input_data = input_data[
        deployment_columns
    ]


    # ==========================================
    # SCALE INPUT
    # ==========================================

    input_scaled = scaler.transform(
        input_data
    )


    # ==========================================
    # PREDICT
    # ==========================================

    prediction_log = rf_model.predict(
        input_scaled
    )[0]


    # ==========================================
    # REVERSE LOG
    # ==========================================

    prediction_price = float(
        np.expm1(prediction_log)
    )


    # ==========================================
    # FIND GLOBAL RECOMMENDATIONS
    # ==========================================

    recommendations_list = []

    if not recommend_df.empty:

        df = recommend_df.copy()

        df["distance_score"] = (

            abs(
                df["price_in_USD"] - prediction_price
            )

            +

            abs(
                df["apartment_bedrooms"] - payload.bedrooms
            ) * 35000

            +

            abs(
                df["apartment_bathrooms"] - payload.bathrooms
            ) * 20000

            +

            abs(
                df["apartment_total_area"] -
                (payload.total_space * 0.0929)
            ) * 400

        )


        top_matches = df.sort_values(
            "distance_score"
        ).head(4)


        for _, row in top_matches.iterrows():

            recommendations_list.append({

                "title": row["title"],

                "country": row["country"],

                "location": row["location"],

                "bedrooms": int(
                    row["apartment_bedrooms"]
                ),

                "bathrooms": float(
                    row["apartment_bathrooms"]
                ),

                "area": float(
                    row["apartment_total_area"]
                ),

                "price": float(
                    row["price_in_USD"]
                ),

                "search_link":
                f"https://www.google.com/search?q={row['title'].replace(' ', '+')}"

            })


    # ==========================================
    # MARKET TIER
    # ==========================================

    if prediction_price > 400000:

        market_tier = "Ultra Luxury Portfolio"

    elif prediction_price > 250000:

        market_tier = "Premium Luxury Portfolio"

    elif prediction_price > 150000:

        market_tier = "Standard Investment Grade"

    else:

        market_tier = "Affordable Smart Housing"


    # ==========================================
    # RETURN RESPONSE
    # ==========================================
        # ==========================================
    # SAVE TO MONGODB
    # ==========================================

    prediction_document = {

        "total_space": payload.total_space,

        "bedrooms": payload.bedrooms,

        "bathrooms": payload.bathrooms,

        "garage_cars": payload.garage_cars,

        "year_built": payload.year_built,

        "predicted_price": prediction_price,

        "market_tier": market_tier,

        "recommendations_count": len(
            recommendations_list
        ),

        "created_at": datetime.now()

    }

    collection.insert_one(
        prediction_document
    )
    return {

        "predicted_price": prediction_price,

        "market_tier": market_tier,

        "recommendations": recommendations_list

    }