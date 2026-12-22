# src/features/test_redis_features.py


import math

import uuid


import numpy as np

import redis


from redis_features import RedisFeatureEngine


def main():

    namespace = "test_" + uuid.uuid4().hex

    engine = RedisFeatureEngine(namespace=namespace)

    if not engine.ping():

        raise RuntimeError("Redis connection failed.")

    def send(tx_id, timestamp, amount):

        return engine.process(

            transaction_id=tx_id,

            timestamp=timestamp,

            amount=amount,

            uid="A",

            card1="1",

            addr1="10",

            email_code="2",

            device_code="3",

        )

    try:

        first = send("tx1", 10, 50)

        second = send("tx2", 20, 100)

        third = send("tx3", 30, 150)

        fourth = send("tx4", 40, 400)

        np.testing.assert_allclose(

            [

                first["uid_freq"],

                second["uid_freq"],

                third["uid_freq"],

                fourth["uid_freq"],

            ],

            [0, 1, 2, 3],

        )

        np.testing.assert_allclose(

            [

                first["uid_amt_mean"],

                second["uid_amt_mean"],

                third["uid_amt_mean"],

                fourth["uid_amt_mean"],

            ],

            [-999, 50, 75, 100],

        )

        np.testing.assert_allclose(

            third["uid_amt_std"],

            math.sqrt(1250),

            rtol=1e-6,

        )

        np.testing.assert_allclose(

            fourth["uid_amt_std"],

            50,

            rtol=1e-6,

        )

        assert fourth["uid_cnt_24h"] == 3

        assert fourth["uid_sum_24h"] == 300

        assert fourth["amt_vs_uid_mean"] == 4

        print("Historical profile and velocity checks passed.")

        # Exact retry must return the original features.

        retry = send("tx4", 40, 400)

        assert retry == fourth

        fifth = send("tx5", 50, 200)

        # Retry must not increase the previous transaction count.

        assert fifth["uid_freq"] == 4

        assert fifth["card1_freq"] == 4

        print("Duplicate-request check passed.")

        # Reusing a transaction ID with different data must fail.

        try:

            send("tx4", 40, 999)

        except redis.exceptions.ResponseError as error:

            assert "TRANSACTION_ID_PAYLOAD_MISMATCH" in str(error)

        else:

            raise AssertionError("Changed duplicate was accepted.")

        print("Changed-payload rejection passed.")

        # A new transaction arriving out of order must fail.

        try:

            send("old_tx", 45, 10)

        except redis.exceptions.ResponseError as error:

            assert "OUT_OF_ORDER_TRANSACTION" in str(error)

        else:

            raise AssertionError("Out-of-order event was accepted.")

        print("Out-of-order rejection passed.")

        # The first transaction is exactly one hour earlier.

        boundary = send("boundary", 3610, 25)

        assert boundary["uid_cnt_1h"] == 5

        # Same timestamp: the earlier arrival is included.

        tied = send("tied", 3610, 30)

        assert tied["uid_cnt_1h"] == 6

        assert tied["uid_secs_since_last"] == 0

        print("Window boundary and equal-timestamp checks passed.")

        # First user's last timestamp/profile survive a long gap.

        late = send("late", 700000, 60)

        assert late["uid_cnt_7d"] == 0

        assert late["uid_freq"] == 7

        assert late["uid_secs_since_last"] == 700000 - 3610

        print("Long-gap cumulative-history check passed.")

        # Different UID: no previous personal history.

        other = engine.process(

            transaction_id="other_user",

            timestamp=700001,

            amount=10,

            uid="B",

            card1="1",

            addr1="10",

            email_code="2",

            device_code="3",

        )

        assert other["uid_freq"] == 0

        assert other["uid_cnt_24h"] == 0

        # Shared card frequency remains global within the namespace.

        assert other["card1_freq"] == 8

        print("UID separation and shared-category checks passed.")

        print("\nFirst transaction features:")

        print(first)

        print("\nFourth transaction features:")

        print(fourth)

        print("\nSTEP 10B TESTS PASSED")

    finally:

        # Delete only this test's unique namespace.

        keys = list(

            engine.client.scan_iter(

                match=f"{namespace}:*"

            )

        )

        if keys:

            engine.client.delete(*keys)


if __name__ == "__main__":

    main()
