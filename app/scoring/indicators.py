import pandas as pd


class RiskIndicatorExtractor:
    """Derives partial risk indicators from available columns.

    Missing indicators are treated as neutral/zero to keep the prototype robust for heterogeneous datasets.
    """

    def _norm_amount(self, amount: float, max_amount: float) -> float:
        if max_amount <= 0:
            return 0.0
        return max(0.0, min(1.0, float(amount) / max_amount))

    def extract_row(self, row: pd.Series, max_amount: float | None = None) -> dict[str, float]:
        max_amount = max_amount or 1.0
        amount = float(row.get("amount", 0) or 0)
        transaction = self._norm_amount(amount, max_amount)
        if str(row.get("merchant_category", "")).lower() in {"transfer", "crypto", "cash_out"}:
            transaction = max(transaction, 0.7)

        hour = row.get("hour", None)
        unusual_time = 0.0
        if hour is not None and not (pd.isna(hour)):
            h = int(hour)
            unusual_time = 1.0 if h < 6 or h > 23 else 0.0
        behavior = max(
            unusual_time,
            1.0 if bool(row.get("new_device", False)) else 0.0,
            min(1.0, float(row.get("login_to_payment_seconds", 9999) or 9999) < 60),
        )

        context = 0.0
        if str(row.get("payment_channel", "")).lower() in {"card_online", "bank_transfer", "cnp"}:
            context = max(context, 0.5)
        if bool(row.get("geo_mismatch", False)):
            context = max(context, 1.0)
        if bool(row.get("ip_risk", False)):
            context = max(context, 0.8)

        network = 0.0
        if bool(row.get("new_beneficiary", False)):
            network = max(network, 0.6)
        if str(row.get("transfer_chain_flag", "")).lower() in {"1", "true", "yes"}:
            network = max(network, 0.9)

        return {
            "transaction": transaction,
            "behavior": behavior,
            "context": context,
            "network": network,
        }

    def extract(self, frame: pd.DataFrame) -> pd.DataFrame:
        max_amount = float(frame["amount"].max()) if "amount" in frame.columns else 1.0
        rows = [self.extract_row(row, max_amount=max_amount) for _, row in frame.iterrows()]
        return pd.DataFrame(rows, index=frame.index)
