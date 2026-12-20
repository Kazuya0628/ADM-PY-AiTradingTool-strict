"""Broker integration modules.

Saxo is the default broker (2026-12-20) and is standard-library only.
Legacy OANDA / Twelve Data clients pull heavy dependencies, so they are
imported lazily: `from src.brokers.saxo_client import SaxoClient` must work
on a bare Python install for the realtime engine.
"""

from src.brokers.saxo_client import SaxoClient

__all__ = ["SaxoClient", "OandaClient", "TwelveDataClient"]


def __getattr__(name: str):
    if name == "OandaClient":
        from src.brokers.oanda_client import OandaClient
        return OandaClient
    if name == "TwelveDataClient":
        from src.brokers.twelvedata_client import TwelveDataClient
        return TwelveDataClient
    raise AttributeError(name)
