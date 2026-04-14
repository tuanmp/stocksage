"""
StockSage AI — FastAPI Backend
Run with: uvicorn main:app --reload --port 8000
"""

import json as jsonlib
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv
import uvicorn

from data import StockDataService
from llm import LLMService

load_dotenv()  # picks up .env if present

app = FastAPI(title="StockSage AI", version="0.2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

data_service = StockDataService()
llm_service  = LLMService()

app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
async def serve_index():
    return FileResponse("static/index.html")


# ── Stock data ────────────────────────────────────────────────────

@app.get("/api/stock/{symbol}/quote")
async def get_quote(symbol: str):
    try:
        return data_service.get_quote(symbol.upper())
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Data error: {e}")


@app.get("/api/stock/{symbol}/chart")
async def get_chart(symbol: str, period: str = "6mo"):
    valid = {"1mo", "3mo", "6mo", "1y", "2y"}
    if period not in valid:
        raise HTTPException(status_code=400, detail=f"period must be one of {valid}")
    try:
        return data_service.get_chart_data(symbol.upper(), period)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Chart error: {e}")


@app.get("/api/stock/{symbol}/fundamentals")
async def get_fundamentals(symbol: str):
    try:
        return data_service.get_fundamentals(symbol.upper())
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Fundamentals error: {e}")


@app.get("/api/stock/{symbol}/news")
async def get_news(symbol: str):
    try:
        return data_service.get_news(symbol.upper())
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"News error: {e}")


@app.get("/api/stock/{symbol}/sentiment")
async def get_sentiment(symbol: str):
    """
    Finnhub news sentiment gauge.
    Returns {"available": false} when no Finnhub key is configured or the
    symbol isn't covered by the free tier sentiment endpoint.
    """
    try:
        result = data_service.get_sentiment(symbol.upper())
        return result if result else {"available": False}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── AI analysis ───────────────────────────────────────────────────

@app.post("/api/stock/{symbol}/analyze")
async def analyze_stock(symbol: str):
    """Non-streaming analysis (used as fallback)."""
    try:
        quote        = data_service.get_quote(symbol.upper())
        fundamentals = data_service.get_fundamentals(symbol.upper())
        chart_data   = data_service.get_chart_data(symbol.upper(), "6mo")
        news         = data_service.get_news(symbol.upper())
        return await llm_service.analyze(symbol.upper(), quote, fundamentals, chart_data, news)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Analysis error: {e}")


@app.post("/api/stock/{symbol}/analyze/stream")
async def analyze_stock_stream(symbol: str):
    """
    Streaming analysis via Server-Sent Events.
    Sends token chunks as Ollama generates them, then a final 'result' event
    with the parsed JSON. Falls back to rule-based if Ollama is unavailable.
    """
    # Fetch all data BEFORE opening the stream so errors surface as HTTP errors
    try:
        quote        = data_service.get_quote(symbol.upper())
        fundamentals = data_service.get_fundamentals(symbol.upper())
        chart_data   = data_service.get_chart_data(symbol.upper(), "6mo")
        news         = data_service.get_news(symbol.upper())
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Data error: {e}")

    async def event_stream():
        full_text  = ""
        got_tokens = False

        async for token in llm_service.stream_tokens(
            symbol.upper(), quote, fundamentals, chart_data, news
        ):
            got_tokens = True
            full_text  += token
            yield f"data: {jsonlib.dumps({'token': token})}\n\n"

        # Parse accumulated text → structured result
        if got_tokens and full_text:
            parsed = llm_service._extract_json(full_text)
            if "error" not in parsed:
                parsed["source"] = "ollama"
                parsed["model"]  = llm_service.model
            else:
                parsed = llm_service._rule_based(
                    symbol.upper(), quote, fundamentals, chart_data.get("latest", {})
                )
                parsed["source"] = "rule-based (JSON parse error)"
        else:
            parsed = llm_service._rule_based(
                symbol.upper(), quote, fundamentals, chart_data.get("latest", {})
            )
            parsed["source"] = "rule-based (Ollama unavailable)"

        yield f"data: {jsonlib.dumps({'result': parsed})}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection":    "keep-alive",
        },
    )


# ── Health ────────────────────────────────────────────────────────

@app.get("/api/health")
async def health():
    ollama_ok = await llm_service.check_health()
    return {
        "status":   "ok",
        "ollama":   "connected" if ollama_ok else "not available (rule-based fallback active)",
        "model":    llm_service.model,
        "finnhub":  "configured" if data_service.finnhub_key else "not configured (set FINNHUB_API_KEY)",
    }


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
