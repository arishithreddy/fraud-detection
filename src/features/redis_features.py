# src/features/redis_features.py

"""

Atomic Redis historical-feature engine.

 

Designed for a local, single Redis instance.

Not a Redis Cluster implementation.

 

Rules:

    - Read history before adding current transaction.

    - Process new transactions chronologically.

    - Equal timestamps follow arrival order.

    - Exact retries return the originally calculated features.

    - Cumulative profiles do not expire.

"""


import hashlib

import json

import math

import re


import redis


LUA_SCRIPT = r"""

local payload = cjson.decode(ARGV[1])

local fingerprint = ARGV[2]

local tx_id = payload.transaction_id

local ts = payload.timestamp

local amount = payload.amount

 

-- All keys used here belong to this experiment namespace.

 

-- 1. Handle exact retries before checking chronological order.

local existing = redis.call("HGET", KEYS[1], tx_id)

 

if existing then

    local cached = cjson.decode(existing)

 

    if cached.fingerprint ~= fingerprint then

        return redis.error_reply("TRANSACTION_ID_PAYLOAD_MISMATCH")

    end

 

    return cached.response

end

 

-- 2. Reject new events older than the latest processed event.

local latest = redis.call("GET", KEYS[2])

 

if latest and ts < tonumber(latest) then

    return redis.error_reply("OUT_OF_ORDER_TRANSACTION")

end

 

-- 3. Read previous UID profile.

local profile = redis.call(

    "HMGET", KEYS[5], "count", "mean", "m2", "last_timestamp"

)

 

local previous_count = tonumber(profile[1]) or 0

local previous_mean = tonumber(profile[2]) or 0

local previous_m2 = tonumber(profile[3]) or 0

local last_timestamp = tonumber(profile[4])

 

-- 4. Read recent history before adding this transaction.

local count_1h = redis.call(

    "ZCOUNT", KEYS[3], ts - 3600, ts

)

 

local history_7d = redis.call(

    "ZRANGEBYSCORE", KEYS[3], ts - 604800, ts, "WITHSCORES"

)

 

local count_24h = 0

local count_7d = 0

local sum_24h = 0

local sum_7d = 0

 

for i = 1, #history_7d, 2 do

    local previous_id = history_7d[i]

    local previous_ts = tonumber(history_7d[i + 1])

    local previous_amount = tonumber(

        redis.call("HGET", KEYS[4], previous_id)

    )

 

    if not previous_amount then

        return redis.error_reply("HISTORY_AMOUNT_MISSING")

    end

 

    count_7d = count_7d + 1

    sum_7d = sum_7d + previous_amount

 

    if previous_ts >= ts - 86400 then

        count_24h = count_24h + 1

        sum_24h = sum_24h + previous_amount

    end

end

 

local ratio_24h = 1.0

 

if count_24h > 0 and sum_24h > 0 then

    ratio_24h = amount / (sum_24h / count_24h)

end

 

local historical_mean = -999

local historical_std = -999

local profile_ratio = -999

local seconds_since_last = -999

 

if previous_count > 0 then

    historical_mean = previous_mean

 

    if previous_mean > 0 then

        profile_ratio = amount / previous_mean

    end

end

 

if previous_count > 1 then

    historical_std = math.sqrt(

        math.max(previous_m2 / (previous_count - 1), 0)

    )

end

 

if last_timestamp then

    seconds_since_last = ts - last_timestamp

end

 

-- 5. Read previous category occurrence counts.

local card_frequency = tonumber(

    redis.call("HGET", KEYS[6], payload.card1)

) or 0

 

local address_frequency = tonumber(

    redis.call("HGET", KEYS[7], payload.addr1)

) or 0

 

local email_frequency = tonumber(

    redis.call("HGET", KEYS[8], payload.email_code)

) or 0

 

local device_frequency = tonumber(

    redis.call("HGET", KEYS[9], payload.device_code)

) or 0

 

local features = {

    uid_cnt_1h = count_1h,

    uid_cnt_24h = count_24h,

    uid_sum_24h = sum_24h,

    uid_cnt_7d = count_7d,

    uid_sum_7d = sum_7d,

    uid_amt_vs_avg_24h = ratio_24h,

    uid_secs_since_last = seconds_since_last,

 

    card1_freq = card_frequency,

    addr1_freq = address_frequency,

    P_emaildomain_freq = email_frequency,

    DeviceInfo_freq = device_frequency,

    uid_freq = previous_count,

 

    uid_amt_mean = historical_mean,

    uid_amt_std = historical_std,

    amt_vs_uid_mean = profile_ratio

}

 

-- 6. Update cumulative UID profile with Welford's algorithm.

local new_count = previous_count + 1

local delta = amount - previous_mean

local new_mean = previous_mean + delta / new_count

local delta_after_update = amount - new_mean

local new_m2 = previous_m2 + delta * delta_after_update

 

redis.call(

    "HSET", KEYS[5],

    "count", new_count,

    "mean", new_mean,

    "m2", new_m2,

    "last_timestamp", ts

)

 

-- 7. Update category frequencies.

redis.call("HINCRBY", KEYS[6], payload.card1, 1)

redis.call("HINCRBY", KEYS[7], payload.addr1, 1)

redis.call("HINCRBY", KEYS[8], payload.email_code, 1)

redis.call("HINCRBY", KEYS[9], payload.device_code, 1)

 

-- 8. Trim entries strictly older than the seven-day boundary.

local cutoff = ts - 604800

local expired = redis.call(

    "ZRANGEBYSCORE", KEYS[3], "-inf", "(" .. tostring(cutoff)

)

 

for _, expired_id in ipairs(expired) do

    redis.call("HDEL", KEYS[4], expired_id)

end

 

redis.call(

    "ZREMRANGEBYSCORE", KEYS[3], "-inf", "(" .. tostring(cutoff)

)

 

-- 9. Store current transaction for subsequent requests.

redis.call("ZADD", KEYS[3], ts, tx_id)

redis.call("HSET", KEYS[4], tx_id, amount)

redis.call("SET", KEYS[2], ts)

 

-- 10. Cache original features for idempotent retries.

local response = cjson.encode(features)

 

redis.call(

    "HSET", KEYS[1], tx_id,

    cjson.encode({

        fingerprint = fingerprint,

        response = response

    })

)

 

return response

"""


class RedisFeatureEngine:

    def __init__(self, namespace="fraud_demo", client=None):

        if not re.fullmatch(r"[A-Za-z0-9_-]+", namespace):

            raise ValueError(

                "Namespace must contain only letters, numbers, "

                "underscores or hyphens."

            )

        self.namespace = namespace

        self.client = client or redis.Redis(

            host="127.0.0.1",

            port=6379,

            decode_responses=True,

            socket_connect_timeout=5,

            socket_timeout=30,

        )

        self.script = self.client.register_script(LUA_SCRIPT)

    def ping(self):

        return bool(self.client.ping())

    def process(

        self,

        *,

        transaction_id,

        timestamp,

        amount,

        uid,

        card1,

        addr1,

        email_code,

        device_code,

    ):
        """

        Inputs must already match the offline representation.



        In Step 10C, we will build these inputs from dataset rows

        using the saved training preprocessing.

        """

        transaction_id = str(transaction_id)

        uid = str(uid)

        if not transaction_id or not uid:

            raise ValueError("Transaction ID and UID cannot be empty.")

        timestamp_float = float(timestamp)

        amount = float(amount)

        if (

            not math.isfinite(timestamp_float)

            or not timestamp_float.is_integer()

        ):

            raise ValueError("Timestamp must be integer seconds.")

        if not math.isfinite(amount) or amount < 0:

            raise ValueError("Amount must be finite and non-negative.")

        payload = {

            "transaction_id": transaction_id,

            "timestamp": int(timestamp_float),

            "amount": amount,

            "uid": uid,

            "card1": str(card1),

            "addr1": str(addr1),

            "email_code": str(email_code),

            "device_code": str(device_code),

        }

        serialized = json.dumps(

            payload,

            sort_keys=True,

            separators=(",", ":"),

            allow_nan=False,

        )

        fingerprint = hashlib.sha256(

            serialized.encode("utf-8")

        ).hexdigest()

        # Hash the UID to avoid putting its components in key names.

        # This is not anonymization of the underlying Redis state.

        uid_hash = hashlib.sha256(

            uid.encode("utf-8")

        ).hexdigest()

        prefix = self.namespace

        keys = [

            f"{prefix}:processed",

            f"{prefix}:latest_timestamp",

            f"{prefix}:uid:{uid_hash}:recent",

            f"{prefix}:uid:{uid_hash}:amounts",

            f"{prefix}:uid:{uid_hash}:profile",

            f"{prefix}:frequency:card1",

            f"{prefix}:frequency:addr1",

            f"{prefix}:frequency:email",

            f"{prefix}:frequency:device",

        ]

        response = self.script(

            keys=keys,

            args=[serialized, fingerprint],

        )

        return json.loads(response)
