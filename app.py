# ============================================================
# QuantDesk Elite — Flask Backend Server
# Author: Darshan Pipada
# ============================================================

from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
import yfinance as yf
from indicators import compute_all_indicators

app = Flask(__name__)
CORS(app, origins="*")

TICKER_INFO = {
    "AAPL":       {"name": "Apple Inc.",               "market": "US", "cur": "USD"},
    "MSFT":       {"name": "Microsoft Corporation",    "market": "US", "cur": "USD"},
    "GOOGL":      {"name": "Alphabet Inc.",            "market": "US", "cur": "USD"},
    "TSLA":       {"name": "Tesla Inc.",               "market": "US", "cur": "USD"},
    "NVDA":       {"name": "NVIDIA Corporation",       "market": "US", "cur": "USD"},
    "AMZN":       {"name": "Amazon.com Inc.",          "market": "US", "cur": "USD"},
    "META":       {"name": "Meta Platforms Inc.",      "market": "US", "cur": "USD"},
    "JPM":        {"name": "JPMorgan Chase & Co.",     "market": "US", "cur": "USD"},
    "RELIANCE":   {"name": "Reliance Industries",      "market": "IN", "cur": "INR", "yf": "RELIANCE.NS"},
    "TCS":        {"name": "Tata Consultancy",         "market": "IN", "cur": "INR", "yf": "TCS.NS"},
    "INFY":       {"name": "Infosys Limited",          "market": "IN", "cur": "INR", "yf": "INFY.NS"},
    "HDFCBANK":   {"name": "HDFC Bank Limited",        "market": "IN", "cur": "INR", "yf": "HDFCBANK.NS"},
    "WIPRO":      {"name": "Wipro Limited",            "market": "IN", "cur": "INR", "yf": "WIPRO.NS"},
    "BAJFINANCE": {"name": "Bajaj Finance Ltd",        "market": "IN", "cur": "INR", "yf": "BAJFINANCE.NS"},
    "ADANIENT":   {"name": "Adani Enterprises",        "market": "IN", "cur": "INR", "yf": "ADANIENT.NS"},
    "ICICIBANK":  {"name": "ICICI Bank Limited",       "market": "IN", "cur": "INR", "yf": "ICICIBANK.NS"},
    "TATAMOTORS": {"name": "Tata Motors Limited",      "market": "IN", "cur": "INR", "yf": "TATAMOTORS.NS"},
    "NIFTY50":    {"name": "Nifty 50 Index",           "market": "IN", "cur": "INR", "yf": "^NSEI"},
}

@app.route("/")
def index():
    response = send_from_directory('.', 'index.html')
    response.headers['Content-Security-Policy'] = "default-src * 'unsafe-inline' 'unsafe-eval' data: blob:;"
    return response

@app.route("/api/scan")
def scan():
    ticker = request.args.get("ticker", "").upper().strip()

    if not ticker:
        return jsonify({"error": "No ticker provided"}), 400

    info = TICKER_INFO.get(ticker)
    yf_symbol = info["yf"] if info and "yf" in info else ticker

    try:
        print(f"[QuantDesk] Fetching {ticker} ({yf_symbol})...")

        stock = yf.Ticker(yf_symbol)
        hist = stock.history(period="1y")

        if hist.empty:
            return jsonify({"error": f"No data found for {ticker}"}), 404

        prev_close = float(hist["Close"].iloc[-2])
        curr_close = float(hist["Close"].iloc[-1])
        chg = round(curr_close - prev_close, 2)
        chg_pct = round((chg / prev_close) * 100, 2)

        result = compute_all_indicators(ticker, hist)
        result["chg"] = chg
        result["chg_pct"] = chg_pct
        result["market"] = info["market"] if info else "US"
        result["cur"] = info["cur"] if info else "USD"
        result["name"] = info["name"] if info else ticker
        result["live"] = True

        print(f"[QuantDesk] {ticker} → Score:{result['total']} Signal:{result['overall'].upper()}")
        return jsonify(result)

    except Exception as e:
        print(f"[QuantDesk] Error: {e}")
        return jsonify({"error": str(e)}), 500

@app.route("/api/tickers")
def tickers():
    return jsonify({
        "us":    [t for t, v in TICKER_INFO.items() if v["market"] == "US"],
        "india": [t for t, v in TICKER_INFO.items() if v["market"] == "IN"],
    })

if __name__ == "__main__":
    print("=" * 50)
    print("  QuantDesk Elite — by Darshan Pipada")
    print("  http://localhost:5000")
    print("=" * 50)
    if __name__ == "__main__":
    print("=" * 50)
    print("  QuantDesk Elite — by Darshan Pipada")
    print("  http://localhost:5000")
    print("=" * 50)
    from waitress import serve
    serve(app, host='0.0.0.0', port=5000)
