"""
StockSage AI — LLM Service
Streams tokens from Ollama via its HTTP API, then parses the JSON result.
Falls back to rule-based scoring when Ollama is unavailable.

Setup:
  1. Download Ollama from https://ollama.com
  2. ollama pull mistral          # 4 GB — good for all Macs
     or: ollama pull llama3.2     # 2 GB — faster on Intel / older hardware
  3. Ollama starts as a background service automatically.

Override model/URL via OLLAMA_MODEL / OLLAMA_URL env vars.
"""

import json
import os

import httpx

OLLAMA_URL    = os.getenv("OLLAMA_URL",    "http://localhost:11434/api/generate")
DEFAULT_MODEL = os.getenv("OLLAMA_MODEL",  "mistral")


class LLMService:

    def __init__(self):
        self.model   = DEFAULT_MODEL
        self._client = httpx.AsyncClient(timeout=180.0)

    # ── Public ────────────────────────────────────────────────────────────────

    async def check_health(self) -> bool:
        try:
            r = await self._client.get("http://localhost:11434/api/tags", timeout=3.0)
            return r.status_code == 200
        except Exception:
            return False

    async def stream_tokens(self, symbol: str, quote: dict, fundamentals: dict,
                             chart_data: dict, news: list):
        """
        Async generator — yields raw text tokens from Ollama's streaming API.
        Stops silently if Ollama is unreachable (caller falls back to rule-based).
        """
        prompt = self._build_prompt(
            symbol, quote, fundamentals, chart_data.get("latest", {}), news
        )
        try:
            async with self._client.stream(
                "POST",
                OLLAMA_URL,
                json={
                    "model":  self.model,
                    "prompt": prompt,
                    "stream": True,
                    "options": {"temperature": 0.1, "top_p": 0.9, "num_predict": 1024},
                },
            ) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line:
                        continue
                    try:
                        chunk = json.loads(line)
                        if chunk.get("done"):
                            break
                        token = chunk.get("response", "")
                        if token:
                            yield token
                    except json.JSONDecodeError:
                        continue
        except (httpx.ConnectError, httpx.ReadTimeout, httpx.RemoteProtocolError):
            return   # Ollama not running → caller uses rule-based
        except Exception:
            return

    async def analyze(self, symbol: str, quote: dict, fundamentals: dict,
                      chart_data: dict, news: list) -> dict:
        """
        Non-streaming fallback (used by the /analyze endpoint).
        Collects the full stream internally, then parses it.
        """
        full_text  = ""
        got_tokens = False

        async for token in self.stream_tokens(symbol, quote, fundamentals, chart_data, news):
            got_tokens = True
            full_text += token

        if got_tokens and full_text:
            parsed = self._extract_json(full_text)
            if "error" not in parsed:
                parsed["source"] = "ollama"
                parsed["model"]  = self.model
                return parsed

        result = self._rule_based(symbol, quote, fundamentals,
                                  chart_data.get("latest", {}))
        result["source"] = "rule-based (Ollama unavailable)"
        return result

    # ── Prompt ────────────────────────────────────────────────────────────────

    @staticmethod
    def _build_prompt(symbol: str, quote: dict, fundamentals: dict,
                      latest: dict, news: list) -> str:
        price    = quote.get("current_price", 0)
        chg_pct  = quote.get("change_pct", 0)
        rsi      = latest.get("rsi")
        rsi_sig  = latest.get("rsi_signal", "N/A")
        macd_sig = latest.get("macd_signal", "N/A")
        ma_sig   = latest.get("ma_signal", "N/A")
        bb_pos   = latest.get("bb_position", "N/A")
        ma50     = latest.get("ma50")
        ma200    = latest.get("ma200")
        vs50     = latest.get("vs_ma50_pct")
        vs200    = latest.get("vs_ma200_pct")

        def f(v, d=2):   return f"{v:.{d}f}"   if v is not None else "N/A"
        def fp(v):       return f"{v:.1f}%"     if v is not None else "N/A"
        def fl(v):
            if v is None: return "N/A"
            if v >= 1e12: return f"${v/1e12:.2f}T"
            if v >= 1e9:  return f"${v/1e9:.2f}B"
            if v >= 1e6:  return f"${v/1e6:.2f}M"
            return f"${v:.2f}"

        news_lines = "\n".join(f"  - {n['title']}" for n in news[:6]) or "  No recent news."

        return f"""You are a professional stock analyst. Analyse the data and respond ONLY with valid JSON — no extra text.

STOCK: {symbol} — {quote.get('name', symbol)}
Sector: {quote.get('sector','N/A')} | Industry: {quote.get('industry','N/A')}

PRICE:
  Current: ${f(price)} ({chg_pct:+.2f}% today)
  52-Week: ${f(quote.get('week_52_low'))} – ${f(quote.get('week_52_high'))}

TECHNICALS:
  RSI (14): {f(rsi,1)} → {rsi_sig}
  MACD: {macd_sig}
  Bollinger position: {bb_pos}
  50-day MA: ${f(ma50)} (price is {fp(vs50)} away)
  200-day MA: ${f(ma200)} (price is {fp(vs200)} away)
  MA signal: {ma_sig}

FUNDAMENTALS:
  Market Cap: {fl(quote.get('market_cap'))}
  P/E (trailing): {f(fundamentals.get('pe_ratio'))}
  P/E (forward):  {f(fundamentals.get('forward_pe'))}
  EPS: ${f(fundamentals.get('eps'))}
  Revenue Growth (YoY): {fp(fundamentals.get('revenue_growth'))}
  Earnings Growth (YoY): {fp(fundamentals.get('earnings_growth'))}
  Profit Margin: {fp(fundamentals.get('profit_margin'))}
  ROE: {fp(fundamentals.get('roe'))}
  Beta: {f(fundamentals.get('beta'))}
  Debt/Equity: {f(fundamentals.get('debt_to_equity'))}
  Dividend Yield: {fp(fundamentals.get('dividend_yield'))}

ANALYST CONSENSUS ({fundamentals.get('num_analyst_opinions','N/A')} analysts):
  Rating: {(fundamentals.get('analyst_rec') or 'N/A').upper()}
  Target: ${f(fundamentals.get('analyst_target'))} (${f(fundamentals.get('analyst_low'))}–${f(fundamentals.get('analyst_high'))})

NEWS:
{news_lines}

JSON format (fill every field, no nulls):
{{
  "recommendation": "BUY",
  "confidence": "MEDIUM",
  "summary": "2-3 sentence overall assessment.",
  "bull_factors": ["reason 1", "reason 2", "reason 3"],
  "bear_factors": ["risk 1", "risk 2", "risk 3"],
  "target_price": {{"bear": 0.00, "base": 0.00, "bull": 0.00, "timeframe": "12 months"}},
  "educational_insight": {{
    "term": "most relevant concept from this analysis",
    "explanation": "3-4 sentences plain English, for a first-time investor, explaining the concept and how it applies to {symbol} right now."
  }}
}}"""

    # ── JSON extraction ───────────────────────────────────────────────────────

    @staticmethod
    def _extract_json(text: str) -> dict:
        start = text.find("{")
        if start == -1:
            return {"error": "No JSON found", "raw": text[:200]}
        depth = 0
        for i, ch in enumerate(text[start:], start=start):
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start: i + 1])
                    except json.JSONDecodeError as e:
                        return {"error": f"JSON parse: {e}", "raw": text[start: i + 1][:200]}
        return {"error": "Incomplete JSON", "raw": text[:200]}

    # ── Rule-based fallback ───────────────────────────────────────────────────

    @staticmethod
    def _rule_based(symbol: str, quote: dict, fundamentals: dict,
                    latest: dict) -> dict:
        score = 0
        notes = []
        risks = []

        rsi       = latest.get("rsi", 50)
        macd_sig  = latest.get("macd_signal", "")
        vs50      = latest.get("vs_ma50_pct",  0) or 0
        vs200     = latest.get("vs_ma200_pct", 0) or 0
        pe        = fundamentals.get("pe_ratio")
        rev_g     = fundamentals.get("revenue_growth")
        margin    = fundamentals.get("profit_margin")
        beta      = fundamentals.get("beta", 1)

        if rsi and rsi < 35:
            score += 1
            notes.append(f"RSI at {rsi:.1f} — oversold territory, potential recovery candidate")
        elif rsi and rsi > 65:
            score -= 1
            risks.append(f"RSI at {rsi:.1f} — overbought; momentum may be fading")
        else:
            notes.append(f"RSI at {rsi:.1f} — neutral momentum, no extreme reading")

        if macd_sig == "Bullish":
            score += 1
            notes.append("MACD above signal line — bullish momentum confirmed")
        else:
            score -= 1
            risks.append("MACD below signal line — bearish momentum in place")

        if vs50 > 0 and vs200 > 0:
            score += 1
            notes.append("Price above both 50-day and 200-day moving averages — uptrend intact")
        elif vs50 < 0 and vs200 < 0:
            score -= 1
            risks.append("Price below both key moving averages — downtrend in force")

        if pe and pe < 18:
            score += 1
            notes.append(f"P/E of {pe:.1f}x is modest relative to the broader market")
        elif pe and pe > 40:
            score -= 1
            risks.append(f"P/E of {pe:.1f}x is elevated — high growth expectations priced in")

        if rev_g and rev_g > 10:
            score += 1
            notes.append(f"Revenue growing at {rev_g:.1f}% YoY — solid top-line momentum")
        elif rev_g is not None and rev_g < 0:
            score -= 1
            risks.append(f"Revenue contracting ({rev_g:.1f}% YoY) — headwinds to growth")

        if margin and margin > 15:
            notes.append(f"Strong net margin of {margin:.1f}%")
        elif margin is not None and margin < 0:
            risks.append(f"Negative net margin ({margin:.1f}%) — unprofitable")

        if beta and beta > 1.5:
            risks.append(f"Beta {beta:.2f} — significantly more volatile than the market")

        notes = (notes + ["Review sector trends",
                          "Monitor upcoming earnings release",
                          "Check for insider buying/selling activity"])[:3]
        risks = (risks + ["Macro/interest-rate uncertainty",
                          "Always verify with latest company filings",
                          "Past performance ≠ future results"])[:3]

        if score >= 2:
            rec, conf = "BUY",  "MEDIUM"
        elif score <= -2:
            rec, conf = "SELL", "MEDIUM"
        else:
            rec, conf = "HOLD", "LOW"

        price  = quote.get("current_price", 0)
        target = fundamentals.get("analyst_target")

        return {
            "recommendation": rec,
            "confidence":     conf,
            "summary": (
                f"Rule-based signal analysis for {symbol} ({quote.get('name', symbol)}). "
                f"Composite score: {score:+d} across 5 signals (RSI, MACD, moving averages, "
                f"valuation, revenue growth). Install Ollama for AI narrative analysis."
            ),
            "bull_factors": notes,
            "bear_factors": risks,
            "target_price": {
                "bear":      round(price * 0.85, 2),
                "base":      round(target if target else price * 1.10, 2),
                "bull":      round(price * 1.25, 2),
                "timeframe": "12 months (estimated)",
            },
            "educational_insight": {
                "term": "RSI — Relative Strength Index",
                "explanation": (
                    f"RSI measures how fast a stock's price has been moving, on a scale from 0 to 100. "
                    f"A reading above 70 is considered 'overbought' — the stock may have risen too far "
                    f"too fast, increasing the chance of a pullback. Below 30 is 'oversold' — it may "
                    f"have fallen too far. {symbol}'s RSI of "
                    f"{rsi:.1f if rsi else 'N/A'} places it in "
                    f"{'overbought' if rsi and rsi > 70 else 'oversold' if rsi and rsi < 30 else 'neutral'} territory."
                ),
            },
        }
