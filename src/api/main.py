# src/api/main.py

"""

Local transaction-replay scoring API.

 

Run from the project root:

    python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000

 

No training or threshold selection happens here.

"""


from contextlib import asynccontextmanager

from pathlib import Path

from typing import Any

import hashlib

import json

import os

import pickle

import time


import redis

from fastapi import FastAPI, HTTPException

from pydantic import BaseModel, ConfigDict


from src.features.online_preprocessing import (

    OnlinePreprocessor,

    HISTORICAL_FEATURES,

)

from src.features.redis_features import RedisFeatureEngine


ROOT = Path(__file__).resolve().parents[2]


# Bind a transaction ID to its complete raw model-input payload.

# Executed atomically inside Redis.

RAW_PAYLOAD_GUARD = """

local existing = redis.call("HGET", KEYS[1], ARGV[1])

 

if existing and existing ~= ARGV[2] then

    return redis.error_reply("RAW_PAYLOAD_MISMATCH")

end

 

if not existing then

    redis.call("HSET", KEYS[1], ARGV[1], ARGV[2])

end

 

return 1

"""


class PredictionRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    # Null values are allowed inside this dictionary.

    transaction: dict[str, Any]


@asynccontextmanager
async def lifespan(app: FastAPI):

    processor = OnlinePreprocessor()

    with open(

        ROOT / "outputs/models/lightgbm_selected.pkl",

        "rb",

    ) as file:

        artifact = pickle.load(file)

    with open(

        ROOT / "outputs/metrics/lightgbm_operating_point.json",

        "r",

        encoding="utf-8",

    ) as file:

        operating_point = json.load(file)

    if artifact["feature_cols"] != processor.feature_cols:

        raise RuntimeError("Model and preprocessing schemas differ.")

    namespace = os.environ.get(

        "FRAUD_REDIS_NAMESPACE",

        "fraud_api_demo_v1",

    )

    engine = RedisFeatureEngine(namespace=namespace)

    if not engine.ping():

        raise RuntimeError("Redis is unavailable.")

    app.state.processor = processor

    app.state.artifact = artifact

    app.state.threshold = float(operating_point["threshold"])

    app.state.engine = engine

    app.state.raw_guard = engine.client.register_script(

        RAW_PAYLOAD_GUARD

    )

    yield

    engine.client.close()


app = FastAPI(

    title="IEEE-CIS Fraud Replay API",

    version="0.1.0",

    lifespan=lifespan,

)


@app.get("/health")
def health():

    try:

        connected = app.state.engine.ping()

    except redis.exceptions.RedisError:

        raise HTTPException(

            status_code=503,

            detail="Redis is unavailable.",

        )

    return {

        "status": "ok" if connected else "unavailable",

        "model": "selected_lightgbm",

        "best_iteration": int(

            app.state.artifact["best_iteration"]

        ),

        "threshold": app.state.threshold,

        "mode": "local_chronological_replay",

    }


@app.post("/predict")
def predict(request: PredictionRequest):

    started = time.perf_counter()

    processor = app.state.processor

    artifact = app.state.artifact

    engine = app.state.engine

    raw = request.transaction

    # Do not accept labels or client-calculated features.

    unexpected = set(raw).difference(processor.raw_cols)

    if unexpected:

        raise HTTPException(

            status_code=422,

            detail={

                "message": "Unexpected transaction fields.",

                "fields": sorted(unexpected),

            },

        )

    try:

        prepared = processor.prepare(raw)

        # Validate model-row assembly before mutating Redis.

        # These placeholder values are NOT used for prediction.

        processor.assemble_model_row(

            prepared,

            {name: 0.0 for name in HISTORICAL_FEATURES},

        )

        serialized = json.dumps(

            raw,

            sort_keys=True,

            separators=(",", ":"),

            allow_nan=False,

        )

    except (ValueError, TypeError, OverflowError) as error:

        raise HTTPException(

            status_code=422,

            detail=str(error),

        )

    fingerprint = hashlib.sha256(

        serialized.encode("utf-8")

    ).hexdigest()

    transaction_id = prepared[

        "redis_request"

    ]["transaction_id"]

    try:

        # Reject changed raw inputs for an existing transaction ID.

        app.state.raw_guard(

            keys=[f"{engine.namespace}:raw_payloads"],

            args=[transaction_id, fingerprint],

        )

        historical = engine.process(

            **prepared["redis_request"]

        )

    except redis.exceptions.ResponseError as error:

        message = str(error)

        if (

            "RAW_PAYLOAD_MISMATCH" in message

            or "TRANSACTION_ID_PAYLOAD_MISMATCH" in message

        ):

            raise HTTPException(

                status_code=409,

                detail="Transaction ID was reused with changed inputs.",

            )

        if "OUT_OF_ORDER_TRANSACTION" in message:

            raise HTTPException(

                status_code=409,

                detail="New transactions must arrive chronologically.",

            )

        raise HTTPException(

            status_code=503,

            detail="Redis feature calculation failed.",

        )

    except redis.exceptions.RedisError:

        raise HTTPException(

            status_code=503,

            detail=(

                "Redis request failed. Retry the identical transaction; "

                "do not change its ID or payload."

            ),

        )

    try:

        X = processor.assemble_model_row(

            prepared,

            historical,

        )

        score = float(

            artifact["model"].predict_proba(

                X,

                num_iteration=artifact["best_iteration"],

            )[0, 1]

        )

    except Exception:

        # Redis may already have recorded this transaction.

        # An identical retry retrieves its original historical features.

        raise HTTPException(

            status_code=500,

            detail=(

                "Model scoring failed. Historical state may already "

                "be updated; retry only with identical inputs."

            ),

        )

    return {

        "transaction_id": transaction_id,

        "model_score": score,

        "alert": score >= app.state.threshold,

        "threshold": app.state.threshold,

        "scores_calibrated": False,

        "model": "selected_lightgbm",

        "historical_features": historical,

        "processing_ms": (

            time.perf_counter() - started

        ) * 1000,

    }
