import math


# Calculate a paper trading fee in the trade currency.
def calculate_fee(trade_value: float, fee_rate: float) -> float:

    if not math.isfinite(trade_value) or not math.isfinite(fee_rate) or trade_value < 0 or not 0 <= fee_rate < 1:
        raise ValueError("Trade value and fee rate must be finite and valid.")

    return trade_value * fee_rate
