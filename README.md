# StockSage AI

AI-powered stock analysis tool with interactive charts, technical indicators, and plain-English educational explanations.

**Stack:** FastAPI · yfinance · Plotly.js · Ollama (Mistral 7B)
**Cost:** $0 — no paid APIs required

---

## Features (MVP)

- Interactive candlestick chart with Bollinger Bands, MA50, MA200 overlay
- RSI, MACD, and Volume sub-charts
- Key fundamentals panel (P/E, EPS, margins, growth, beta, etc.)
- Analyst consensus with upside/downside %
- AI-generated Buy / Hold / Sell recommendation via Ollama
- Bear/Bull case price targets
- Educational jargon tooltips (hover any ℹ icon)
- Recent news feed
- Supports US stocks, international stocks, and ETFs

---

## Quick Start

### 1. Install Python dependencies

```bash
cd stock-analyzer
pip install -r requirements.txt
```

### 2. Set up Ollama (for AI analysis)

Download Ollama from https://ollama.com and install it. Then pull a model:

```bash
# Recommended for Apple Silicon Macs (fast, 4 GB):
ollama pull mistral

# Alternative — smaller/faster on older/Intel hardware (2 GB):
ollama pull llama3.2
```

Ollama runs as a background service automatically after installation.

> **Note:** The app works without Ollama — it falls back to rule-based analysis
> using technical and fundamental signals. The AI analysis panel will show
> "(Ollama offline)" if it can't connect.

### 3. Run the server

```bash
uvicorn main:app --reload --port 8000
```

Then open **http://localhost:8000** in your browser.

---

## Configuration

You can override settings via environment variables:

| Variable       | Default                          | Description                  |
|----------------|----------------------------------|------------------------------|
| `OLLAMA_URL`   | `http://localhost:11434/api/generate` | Ollama endpoint         |
| `OLLAMA_MODEL` | `mistral`                        | Model to use for analysis    |

Example using a different model:

```bash
OLLAMA_MODEL=llama3.2 uvicorn main:app --reload --port 8000
```

---

## API Reference

The backend exposes a clean REST API — useful if you want to build a different frontend or integrate with other tools.

| Method | Endpoint                              | Description                        |
|--------|---------------------------------------|------------------------------------|
| GET    | `/api/stock/{symbol}/quote`           | Price, change, market cap, 52W range |
| GET    | `/api/stock/{symbol}/chart?period=6mo`| OHLCV + BB, RSI, MACD, MAs         |
| GET    | `/api/stock/{symbol}/fundamentals`    | P/E, EPS, margins, analyst targets  |
| GET    | `/api/stock/{symbol}/news`            | Recent news headlines               |
| POST   | `/api/stock/{symbol}/analyze`         | AI analysis (Ollama or rule-based)  |
| GET    | `/api/health`                         | Health check + Ollama status        |

`period` options: `1mo`, `3mo`, `6mo`, `1y`, `2y`

---

## Project Structure

```
stock-analyzer/
├── main.py           # FastAPI app, routes
├── data.py           # yfinance wrapper + technical indicators (RSI, MACD, BB)
├── llm.py            # Ollama integration + rule-based fallback
├── requirements.txt
├── static/
│   └── index.html    # Full single-page app (HTML + CSS + JS + Plotly.js)
└── README.md
```

---

## How It Works

### Data (data.py)
Uses **yfinance** (free, no API key) to fetch:
- OHLCV price history
- Company info (fundamentals, sector, market cap)
- Recent news headlines

Technical indicators are calculated in pure pandas/numpy — no extra libraries:
- **RSI**: Wilder-smoothed 14-period Relative Strength Index
- **MACD**: Standard (12, 26, 9) exponential moving average convergence
- **Bollinger Bands**: 20-period SMA ± 2 standard deviations
- **MA50 / MA200**: Simple moving averages

### AI Analysis (llm.py)
Builds a structured prompt from all the fetched data and sends it to Ollama's
REST API. The prompt requests a JSON response with:
- Buy / Hold / Sell recommendation with confidence level
- Bullish and bearish factors (3 each)
- Bear / Base / Bull 12-month price targets
- An educational insight explaining a key concept in plain English

If Ollama is unavailable, a deterministic rule-based scorer runs instead
(RSI, MACD, MA position, P/E, revenue growth).

### Frontend (static/index.html)
Pure vanilla JS — no build step, no framework.
- Fetches data from the FastAPI backend via the Fetch API
- Renders charts with **Plotly.js** (loaded from CDN)
- Jargon tooltip dictionary built into the JS — hover any ℹ icon

---

## Roadmap Ideas

- [ ] Stock screener (filter by P/E, RSI zone, sector, market cap)
- [ ] Watchlist with localStorage persistence
- [ ] Portfolio tracker
- [ ] Comparable stocks panel
- [ ] Sentiment gauge from news headlines
- [ ] Price alerts (WebSocket notifications)
- [ ] Export analysis as PDF

---

## Disclaimers

This tool is for **educational and research purposes only**. Nothing here
constitutes financial advice. Always do your own research (DYOR) before
making investment decisions. Past performance does not guarantee future results.
