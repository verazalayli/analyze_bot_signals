#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import os
import math
from datetime import datetime, timedelta

import psycopg2
from psycopg2 import sql
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages


# ---------- CLI ----------

def parse_args():
    p = argparse.ArgumentParser(description="Draw indicator charts from trends_* tables")
    p.add_argument("--symbol", required=True, help="e.g. BTC")
    p.add_argument("--days", type=int, default=30, help="Lookback window in days (default: 30)")
    p.add_argument("--max-points", type=int, default=4000, help="Downsample to at most this many points per chart")
    p.add_argument("--intervals", default="1,5,15,30,60,240,720,1440",
                   help="Comma-separated minutes list (default: 1,5,15,30,60,240,720,1440)")
    p.add_argument("--outdir", default="charts", help="Output directory (default: charts)")

    # DB creds (твои дефолты)
    p.add_argument("--host", default=os.getenv("PGHOST", "localhost"))
    p.add_argument("--port", type=int, default=int(os.getenv("PGPORT", "5432")))
    p.add_argument("--user", default=os.getenv("PGUSER", "gobot"))
    p.add_argument("--password", default=os.getenv("PGPASSWORD", "gobot"))
    p.add_argument("--database", default=os.getenv("PGDATABASE", "gobot"))
    p.add_argument("--schema", default=os.getenv("PGSCHEMA", "public"))

    return p.parse_args()


# ---------- DB ----------

def get_conn(args):
    dsn = (
        f"host={args.host} port={args.port} user={args.user} "
        f"password={args.password} dbname={args.database} sslmode=disable"
    )
    return psycopg2.connect(dsn)


# minutes -> table name and interval value in table
def table_name_for_minutes(m):
    return f"trends_{m}m"


def interval_value_for_minutes(m):
    # столбец interval в БД хранит строки вида "1min", "5min", ...
    return f"{m}min"


def fetch_trends(conn, schema, table, symbol, iv_value, start_ts, limit=None):
    """
    Под твою схему колонок:
      id | symbol | interval | "timestamp" | open | high | low | close | volume |
      ema_7 | ema_14 | ema_28 | rsi_7 | rsi_14 | rsi_28 |
      atr_7 | atr_14 | atr_28 | sar | sto_k | sto_d |
      macd_line | macd_signal | macd_hist | trend | trend_start_time
    """
    with conn.cursor() as cur:
        base_q = sql.SQL("""
                    SELECT
                        "timestamp"          AS ts,
                        open, high, low, close, volume,
                        ema_7                AS ema7,
                        ema_14               AS ema14,
                        ema_28               AS ema28,
                        sar,
                        macd_line            AS macd_l,
                        macd_signal          AS macd_s,
                        macd_hist            AS macd_h,
                        atr_14               AS atr14,
                        sto_k, sto_d,
                        rsi_7                AS rsi7,
                        rsi_14               AS rsi14,
                        rsi_28               AS rsi28,
                        trend
                    FROM {}.{}
                    WHERE symbol = %(symbol)s
                      AND interval = %(iv)s
                      AND "timestamp" >= %(start_ts)s
                    ORDER BY "timestamp" ASC
                """).format(sql.Identifier(schema), sql.Identifier(table))

        if limit:
            q = sql.SQL("{} LIMIT {}").format(base_q, sql.Literal(limit))
        else:
            q = base_q

        cur.execute(q, {"symbol": symbol, "iv": iv_value, "start_ts": start_ts})
        rows = cur.fetchall()

        cols = [
            "ts", "open", "high", "low", "close", "volume",
            "ema7", "ema14", "ema28", "sar",
            "macd_l", "macd_s", "macd_h",
            "atr14", "sto_k", "sto_d", "rsi7", "rsi14", "rsi28", "trend"
        ]
        df = pd.DataFrame(rows, columns=cols)
        if not df.empty:
            df["ts"] = pd.to_datetime(df["ts"], utc=True)
        return df


# ---------- Utils ----------

def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def downsample_df(df, max_points):
    if df is None or df.empty or len(df) <= max_points:
        return df
    step = math.ceil(len(df) / max_points)
    return df.iloc[::step, :].reset_index(drop=True)


# ---------- Plotting ----------

def make_big_chart(df, symbol, minutes, out_png):
    """
    Большой много-панельный график:
      1) Цена + EMA7/14/28 + SAR
      2) Объём
      3) MACD (line, signal) + hist
      4) STO_K / STO_D
      5) ATR14
      6) RSI14
    """
    if df is None or df.empty:
        print(f"[{symbol} {minutes}m] no data to plot")
        return

    fig = plt.figure(figsize=(16, 18))
    fig.suptitle(f"{symbol} – {minutes}m", fontsize=16)

    # Панель 1: Цена + EMA + SAR
    ax1 = fig.add_subplot(6, 1, 1)
    ax1.plot(df["ts"], df["close"], label="Close")
    if "ema7" in df and df["ema7"].notna().any():
        ax1.plot(df["ts"], df["ema7"], label="EMA7")
    if "ema14" in df and df["ema14"].notna().any():
        ax1.plot(df["ts"], df["ema14"], label="EMA14")
    if "ema28" in df and df["ema28"].notna().any():
        ax1.plot(df["ts"], df["ema28"], label="EMA28")
    if "sar" in df and df["sar"].notna().any():
        ax1.scatter(df["ts"], df["sar"], s=6, alpha=0.6, label="SAR")
    ax1.set_ylabel("Price")
    ax1.grid(True, alpha=0.2)
    ax1.legend(loc="upper left", ncol=4, fontsize=8)

    # Панель 2: Volume
    ax2 = fig.add_subplot(6, 1, 2, sharex=ax1)
    ax2.bar(df["ts"], df["volume"].fillna(0), width=0.005, align="center")
    ax2.set_ylabel("Volume")
    ax2.grid(True, axis="y", alpha=0.2)

    # Панель 3: MACD
    ax3 = fig.add_subplot(6, 1, 3, sharex=ax1)
    if "macd_l" in df and "macd_s" in df:
        ax3.plot(df["ts"], df["macd_l"], label="MACD line")
        ax3.plot(df["ts"], df["macd_s"], label="MACD signal")
        if "macd_h" in df:
            ax3.bar(df["ts"], df["macd_h"].fillna(0), width=0.005, alpha=0.5, label="MACD hist")
    ax3.axhline(0, linewidth=1)
    ax3.set_ylabel("MACD")
    ax3.grid(True, alpha=0.2)
    ax3.legend(loc="upper left", ncol=3, fontsize=8)

    # Панель 4: STO_K / STO_D
    ax4 = fig.add_subplot(6, 1, 4, sharex=ax1)
    if "sto_k" in df:
        ax4.plot(df["ts"], df["sto_k"], label="STO_K")
    if "sto_d" in df:
        ax4.plot(df["ts"], df["sto_d"], label="STO_D")
    ax4.axhline(80, linewidth=1, linestyle="--")
    ax4.axhline(20, linewidth=1, linestyle="--")
    ax4.set_ylabel("STO")
    ax4.grid(True, alpha=0.2)
    ax4.legend(loc="upper left", ncol=2, fontsize=8)

    # Панель 5: ATR14
    ax5 = fig.add_subplot(6, 1, 5, sharex=ax1)
    if "atr14" in df:
        ax5.plot(df["ts"], df["atr14"], label="ATR14")
    ax5.set_ylabel("ATR")
    ax5.grid(True, alpha=0.2)
    ax5.legend(loc="upper left", fontsize=8)

    # Панель 6: RSI14
    # Панель 6: RSI7 / RSI14 / RSI28
    ax6 = fig.add_subplot(6, 1, 6, sharex=ax1)
    plotted = False
    if "rsi7" in df and df["rsi7"].notna().any():
        ax6.plot(df["ts"], df["rsi7"], label="RSI7");
        plotted = True
    if "rsi14" in df and df["rsi14"].notna().any():
        ax6.plot(df["ts"], df["rsi14"], label="RSI14");
        plotted = True
    if "rsi28" in df and df["rsi28"].notna().any():
        ax6.plot(df["ts"], df["rsi28"], label="RSI28");
        plotted = True
    ax6.axhline(70, linewidth=1, linestyle="--")
    ax6.axhline(30, linewidth=1, linestyle="--")
    ax6.set_ylabel("RSI")
    ax6.grid(True, alpha=0.2)
    ax6.legend(loc="upper left", ncol=3, fontsize=8)

    plt.tight_layout(rect=[0, 0.03, 1, 0.97])
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


# ---------- Main ----------

def main():
    args = parse_args()
    ensure_dir(args.outdir)

    minutes_list = [int(x.strip()) for x in args.intervals.split(",") if x.strip()]
    start_ts = datetime.utcnow() - timedelta(days=args.days)

    all_saved = []

    with get_conn(args) as conn:
        for m in minutes_list:
            table = table_name_for_minutes(m)    # trends_XXm
            iv_val = interval_value_for_minutes(m)  # "XXmin"

            print(f"[{args.symbol} {m}m] querying {args.schema}.{table} from {start_ts.isoformat()} ...")
            df = fetch_trends(conn, args.schema, table, args.symbol, iv_val, start_ts)

            if df is None or df.empty:
                print(f"[{args.symbol} {m}m] no rows")
                continue

            df = downsample_df(df, args.max_points)
            out_png = os.path.join(args.outdir, f"{args.symbol}_{m}m.png")
            make_big_chart(df, args.symbol, m, out_png)
            all_saved.append(out_png)
            print(f"[{args.symbol} {m}m] saved -> {out_png}")

    # Сшиваем все PNG в один многостраничный PDF
    if all_saved:
        pdf_path = os.path.join(args.outdir, f"{args.symbol}_all_intervals.pdf")
        with PdfPages(pdf_path) as pdf:
            for p in all_saved:
                img = plt.imread(p)
                fig = plt.figure(figsize=(16, 18))
                ax = fig.add_subplot(1, 1, 1)
                ax.imshow(img)
                ax.axis("off")
                pdf.savefig(fig)
                plt.close(fig)
        print(f"PDF saved -> {pdf_path}")
    else:
        print("Nothing plotted. Check data/filters.")


if __name__ == "__main__":
    main()
