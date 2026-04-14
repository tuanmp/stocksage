"""
StockSage AI — Data Service
Primary source: yfinance (free, no key required)
Optional:       Finnhub (set FINNHUB_API_KEY env var — free tier: 60 req/min)
"""

import os
from datetime import datetime, timedelta
from typing import Optional

import httpx
import numpy as np
import pandas as pd
import yfinance as yf

FINNHUB_BASE = "https://finnhub.io/api/v1"


class StockDataService:

    def __init__(self):
        self.finnhub_key = os.getenv("FINNHUB_API_KEY", "").strip()
        self._http = httpx.Client(timeout=12.0)   # sync client for Finnhub calls

    # ── Public API ────────────────────────────────────────────────────────────

    def get_quote(self, symbol: str) -> dict:
        ticker = yf.Ticker(symbol)
        info   = ticker.info

        if not info or info.get("quoteType") is None:
            raise ValueError(f"Symbol '{symbol}' not found.")

        hist = ticker.history(period="5d")
        if hist.empty:
            raise ValueError(f"No price data for '{symbol}'.")

        current_price = float(hist["Close"].iloc[-1])
        prev_close    = float(hist["Close"].iloc[-2]) if len(hist) > 1 else current_price
        change        = current_price - prev_close
        change_pct    = (change / prev_close * 100) if prev_close else 0

        return {
            "symbol":       symbol,
            "name":         info.get("longName") or info.get("shortName", symbol),
            "current_price":round(current_price, 2),
            "change":       round(change, 2),
            "change_pct":   round(change_pct, 2),
            "volume":       info.get("volume"),
            "avg_volume":   info.get("averageVolume"),
            "week_52_high": info.get("fiftyTwoWeekHigh"),
            "week_52_low":  info.get("fiftyTwoWeekLow"),
            "market_cap":   info.get("marketCap"),
            "sector":       info.get("sector", "N/A"),
            "industry":     info.get("industry", "N/A"),
            "currency":     info.get("currency", "USD"),
            "exchange":     info.get("exchange", "N/A"),
            "quote_type":   info.get("quoteType", "EQUITY"),
        }

    def get_chart_data(self, symbol: str, period: str = "6mo") -> dict:
        interval_map = {"1mo": "1d", "3mo": "1d", "6mo": "1d", "1y": "1d", "2y": "1wk"}
        interval     = interval_map.get(period, "1d")

        hist = yf.Ticker(symbol).history(period=period, interval=interval)
        if hist.empty:
            raise ValueError(f"No chart data for '{symbol}'.")

        close = hist["Close"]
        ma50  = close.rolling(50).mean()
        ma200 = close.rolling(200).mean()

        bb_mid   = close.rolling(20).mean()
        bb_std   = close.rolling(20).std()
        bb_upper = bb_mid + 2 * bb_std
        bb_lower = bb_mid - 2 * bb_std

        rsi                          = self._rsi(close)
        macd_line, signal_line, hist_bar = self._macd(close)

        def to_list(s):
            return [None if (v is None or (isinstance(v, float) and np.isnan(v)))
                    else round(float(v), 4) for v in s]

        dates = [d.strftime("%Y-%m-%d") if hasattr(d, "strftime") else str(d)
                 for d in hist.index]

        latest = self._latest(close, rsi, macd_line, signal_line,
                               ma50, ma200, bb_upper, bb_lower, bb_mid)

        return {
            "symbol":  symbol,
            "period":  period,
            "dates":   dates,
            "ohlcv": {
                "open":   to_list(hist["Open"]),
                "high":   to_list(hist["High"]),
                "low":    to_list(hist["Low"]),
                "close":  to_list(hist["Close"]),
                "volume": to_list(hist["Volume"]),
            },
            "indicators": {
                "ma50":           to_list(ma50),
                "ma200":          to_list(ma200),
                "bb_upper":       to_list(bb_upper),
                "bb_middle":      to_list(bb_mid),
                "bb_lower":       to_list(bb_lower),
                "rsi":            to_list(rsi),
                "macd_line":      to_list(macd_line),
                "macd_signal":    to_list(signal_line),
                "macd_histogram": to_list(hist_bar),
            },
            "latest": latest,
        }

    def get_fundamentals(self, symbol: str) -> dict:
        info = yf.Ticker(symbol).info

        def pct(v):
            return round(v * 100, 2) if v is not None else None

        return {
            "pe_ratio":         info.get("trailingPE"),
            "forward_pe":       info.get("forwardPE"),
            "price_to_book":    info.get("priceToBook"),
            "price_to_sales":   info.get("priceToSalesTrailing12Months"),
            "ev_to_ebitda":     info.get("enterpriseToEbitda"),
            "eps":              info.get("trailingEps"),
            "forward_eps":      info.get("forwardEps"),
            "earnings_growth":  pct(info.get("earningsGrowth")),
            "revenue_growth":   pct(info.get("revenueGrowth")),
            "total_revenue":    info.get("totalRevenue"),
            "profit_margin":    pct(info.get("profitMargins")),
            "gross_margin":     pct(info.get("grossMargins")),
            "operating_margin": pct(info.get("operatingMargins")),
            "roe":              pct(info.get("returnOnEquity")),
            "roa":              pct(info.get("returnOnAssets")),
            "free_cashflow":    info.get("freeCashflow"),
            "beta":             info.get("beta"),
            "debt_to_equity":   info.get("debtToEquity"),
            "dividend_yield":   pct(info.get("dividendYield")),
            "payout_ratio":     pct(info.get("payoutRatio")),
            "analyst_target":   info.get("targetMeanPrice"),
            "analyst_low":      info.get("targetLowPrice"),
            "analyst_high":     info.get("targetHighPrice"),
            "analyst_rec":      info.get("recommendationKey"),
            "num_analyst_opinions": info.get("numberOfAnalystOpinions"),
        }

    def get_news(self, symbol: str) -> list:
        """
        Returns news from Finnhub if configured, otherwise yfinance.
        Each item includes a 'data_source' field: 'finnhub' | 'yfinance'.
        """
        if self.finnhub_key:
            items = self._get_finnhub_news(symbol)
            if items:
                return items
        return self._get_yfinance_news(symbol)

    def get_sentiment(self, symbol: str) -> Optional[dict]:
        """
        Finnhub news sentiment gauge (requires API key; may need paid plan).
        Returns None if unavailable — the endpoint returns {"available": false}.
        """
        if not self.finnhub_key:
            return None
        try:
            r = self._http.get(
                f"{FINNHUB_BASE}/news-sentiment",
                params={"symbol": symbol, "token": self.finnhub_key},
            )
            if r.status_code != 200:
                return None
            data = r.json()
            if not data or "sentiment" not in data:
                return None
            sent = data.get("sentiment", {})
            buzz = data.get("buzz", {})
            return {
                "available":          True,
                "bullish_pct":        round(sent.get("bullishPercent", 0) * 100, 1),
                "bearish_pct":        round(sent.get("bearishPercent", 0) * 100, 1),
                "company_news_score": round(data.get("companyNewsScore", 0), 3),
                "sector_avg_score":   round(data.get("sectorAverageNewsScore", 0), 3),
                "buzz_score":         round(buzz.get("buzz", 0), 3),
                "articles_last_week": buzz.get("articlesInLastWeek", 0),
                "data_source":        "finnhub",
            }
        except Exception:
            return None

    # ── News sources ──────────────────────────────────────────────────────────

    def _get_finnhub_news(self, symbol: str) -> list:
        to_date   = datetime.now().strftime("%Y-%m-%d")
        from_date = (datetime.now() - timedelta(days=30)).strftime("%Y-%m-%d")
        try:
            r = self._http.get(
                f"{FINNHUB_BASE}/company-news",
                params={"symbol": symbol, "from": from_date, "to": to_date,
                        "token": self.finnhub_key},
            )
            if r.status_code != 200:
                return []
            raw = r.json()
            if not isinstance(raw, list):
                return []
            return [
                {
                    "title":       item.get("headline", ""),
                    "link":        item.get("url", ""),
                    "publisher":   item.get("source", ""),
                    "published_at":item.get("datetime", ""),  # Unix timestamp
                    "summary":     item.get("summary", ""),
                    "image":       item.get("image", ""),
                    "data_source": "finnhub",
                }
                for item in raw[:12]
                if item.get("headline")
            ]
        except Exception:
            return []

    def _get_yfinance_news(self, symbol: str) -> list:
        try:
            raw = yf.Ticker(symbol).news or []
        except Exception:
            return []

        results = []
        for item in raw[:10]:
            content = item.get("content", {}) if isinstance(item.get("content"), dict) else {}
            title   = content.get("title") or item.get("title", "")
            link    = (content.get("canonicalUrl") or {}).get("url") or item.get("link", "")
            pub     = (content.get("provider") or {}).get("displayName") or item.get("publisher", "")
            ts      = content.get("pubDate") or item.get("providerPublishTime", "")
            summary = content.get("summary", "")
            if title:
                results.append({
                    "title":       title,
                    "link":        link,
                    "publisher":   pub,
                    "published_at":ts,
                    "summary":     summary,
                    "image":       "",
                    "data_source": "yfinance",
                })
        return results

    # ── Technical indicators ──────────────────────────────────────────────────

    @staticmethod
    def _rsi(prices: pd.Series, period: int = 14) -> pd.Series:
        delta    = prices.diff()
        gain     = delta.clip(lower=0)
        loss     = (-delta).clip(lower=0)
        avg_gain = gain.ewm(com=period - 1, min_periods=period).mean()
        avg_loss = loss.ewm(com=period - 1, min_periods=period).mean()
        rs  = avg_gain / avg_loss.replace(0, np.nan)
        return 100 - (100 / (1 + rs))

    @staticmethod
    def _macd(prices: pd.Series, fast=12, slow=26, signal=9):
        ema_f  = prices.ewm(span=fast,   adjust=False).mean()
        ema_s  = prices.ewm(span=slow,   adjust=False).mean()
        macd   = ema_f - ema_s
        sig    = macd.ewm(span=signal, adjust=False).mean()
        return macd, sig, macd - sig

    @staticmethod
    def _latest(close, rsi, macd_line, signal_line,
                ma50, ma200, bb_upper, bb_lower, bb_mid) -> dict:
        def val(s):
            v = s.iloc[-1]
            return None if (v is None or (isinstance(v, float) and np.isnan(v))) else round(float(v), 4)

        price    = float(close.iloc[-1])
        rsi_v    = val(rsi)
        macd_v   = val(macd_line)
        sig_v    = val(signal_line)
        ma50_v   = val(ma50)
        ma200_v  = val(ma200)
        bbu_v    = val(bb_upper)
        bbl_v    = val(bb_lower)

        rsi_signal  = ("Overbought" if rsi_v and rsi_v > 70 else
                       "Oversold"   if rsi_v and rsi_v < 30 else "Neutral")
        macd_signal = ("Bullish" if (macd_v and sig_v and macd_v > sig_v) else "Bearish")

        ma_signal = "N/A"
        if ma50_v and ma200_v:
            if price > ma50_v and price > ma200_v:
                ma_signal = "Above both MAs (bullish)"
            elif price < ma50_v and price < ma200_v:
                ma_signal = "Below both MAs (bearish)"
            elif price > ma200_v:
                ma_signal = "Above MA200, below MA50 (mixed)"
            else:
                ma_signal = "Below MA200 (bearish)"

        bb_pos = "N/A"
        if bbu_v and bbl_v:
            bb_pos = ("Near upper band (overbought zone)" if price > bbu_v * 0.98 else
                      "Near lower band (oversold zone)"   if price < bbl_v * 1.02 else
                      "Mid-range (neutral)")

        return {
            "rsi":          rsi_v,
            "rsi_signal":   rsi_signal,
            "macd":         macd_v,
            "macd_signal_val": sig_v,
            "macd_signal":  macd_signal,
            "ma50":         ma50_v,
            "ma200":        ma200_v,
            "bb_upper":     bbu_v,
            "bb_lower":     bbl_v,
            "bb_mid":       val(bb_mid),
            "bb_position":  bb_pos,
            "ma_signal":    ma_signal,
            "vs_ma50_pct":  round((price / ma50_v  - 1) * 100, 2) if ma50_v  else None,
            "vs_ma200_pct": round((price / ma200_v - 1) * 100, 2) if ma200_v else None,
        }
