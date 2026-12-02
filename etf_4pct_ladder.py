#!/usr/bin/env python3
import argparse
import json
import os
import sys
from collections import defaultdict
from datetime import date, datetime, timedelta
from http.client import HTTPConnection, HTTPSConnection
from urllib.parse import urlsplit

DEFAULT_HUB = "http://127.0.0.1:3425/mcp/magpie/hub"
BUY = "买入"
SELL = "卖出"


class HubError(RuntimeError):
    pass


class Hub:
    def __init__(self, url: str) -> None:
        parts = urlsplit(url)
        if parts.scheme not in {"http", "https"}:
            raise HubError(f"unsupported scheme: {parts.scheme}")
        self._conn = HTTPSConnection if parts.scheme == "https" else HTTPConnection
        self._host = parts.hostname or "127.0.0.1"
        self._port = parts.port or (443 if parts.scheme == "https" else 80)
        self._path = parts.path or "/"
        if parts.query:
            self._path += "?" + parts.query
        self._session = ""
        self._id = 0

    def _post(self, payload: dict) -> dict | None:
        body = json.dumps(payload).encode()
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        if self._session:
            headers["Mcp-Session-Id"] = self._session
        conn = self._conn(self._host, self._port, timeout=30)
        try:
            conn.request("POST", self._path, body, headers)
            resp = conn.getresponse()
            raw = resp.read().decode()
            session = resp.getheader("Mcp-Session-Id")
            status = resp.status
        finally:
            conn.close()
        if session:
            self._session = session
        if status >= 400:
            raise HubError(f"HTTP {status}: {raw[:200]}")
        if not raw:
            return None
        stripped = raw.lstrip()
        if stripped.startswith(("event:", "data:")):
            data = [line[5:].strip() for line in raw.splitlines() if line.startswith("data:")]
            raw = data[-1] if data else ""
            if not raw:
                return None
        return json.loads(raw)

    def initialize(self) -> None:
        self._post(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "etf-4pct-ladder", "version": "0.1"},
                },
            }
        )
        self._post({"jsonrpc": "2.0", "method": "notifications/initialized"})

    def call(self, name: str, arguments: dict) -> dict:
        self._id += 1
        reply = self._post(
            {
                "jsonrpc": "2.0",
                "id": self._id,
                "method": "tools/call",
                "params": {"name": name, "arguments": arguments},
            }
        )
        if reply is None:
            raise HubError(f"{name}: empty reply")
        if "error" in reply:
            raise HubError(f"{name}: {reply['error']}")
        content = reply.get("result", {}).get("content", [])
        text = next((item.get("text", "") for item in content if item.get("type") == "text"), "")
        if not text:
            raise HubError(f"{name}: no text content")
        try:
            return json.loads(text)
        except json.JSONDecodeError as exc:
            raise HubError(f"{name}: non-JSON reply: {text[:200]}") from exc


def account_ids(hub: Hub) -> tuple[str, str, str]:
    data = hub.call("tzzb__promptAccountSelection", {"scope": "all"})

    def join(key: str) -> str:
        return ",".join(str(item["id"]) for item in data.get(key) or [])

    return join("fund_key"), join("rzrq_fund_key"), join("manual_id")


def funded_ids(hub: Hub, ids: list[str], rzrq: str, manual: str) -> list[str]:
    funded: list[str] = []
    for account in ids:
        data = hub.call(
            "tzzb__queryStockPosition",
            {"fundKey": account, "rzrqFundKey": rzrq, "manualId": manual},
        )
        if float(data.get("totalAsset") or 0) > 0 or data.get("holdings"):
            funded.append(account)
    return funded or ids


def fetch_trades(hub: Hub, fund: str, rzrq: str, manual: str, days: int) -> list[dict]:
    end = date.today()
    start = end - timedelta(days=days)
    rows: list[dict] = []
    page = 1
    while True:
        data = hub.call(
            "tzzb__queryMoneyHistory",
            {
                "page": str(page),
                "count": "200",
                "startDate": start.strftime("%Y%m%d"),
                "endDate": end.strftime("%Y%m%d"),
                "fundKey": fund,
                "rzrqFundKey": rzrq,
                "manualId": manual,
            },
        )
        rows.extend(data.get("list") or [])
        max_page = int(data.get("maxPage") or 1)
        if page >= max_page:
            break
        page += 1
    return list(reversed(rows))


def dedupe(rows: list[dict]) -> list[dict]:
    seen: set[tuple] = set()
    out: list[dict] = []
    for row in rows:
        key = (
            row.get("entryDate"),
            row.get("stockCode"),
            row.get("opName"),
            row.get("entryPrice"),
            row.get("entryCount"),
            row.get("entryMoney"),
        )
        if key in seen:
            continue
        seen.add(key)
        out.append(row)
    return out


def cycle_buys(trades: list[dict]) -> list[dict]:
    held = 0.0
    reset = -1
    for index, trade in enumerate(trades):
        qty = float(trade.get("entryCount") or 0)
        op = trade.get("opName")
        if op == BUY:
            held += qty
        elif op == SELL:
            held = max(0.0, held - qty)
            if held <= 1e-9:
                reset = index
    return [trade for trade in trades[reset + 1 :] if trade.get("opName") == BUY]


def trade_quantity(trades: list[dict]) -> float:
    total = 0.0
    for trade in trades:
        qty = float(trade.get("entryCount") or 0)
        if trade.get("opName") == BUY:
            total += qty
        elif trade.get("opName") == SELL:
            total -= qty
    return total


def short_date(value: str) -> str:
    return value[5:] if value[:4] == str(date.today().year) else value


def build_rows(holdings: list[dict], by_code: dict[str, list[dict]]) -> list[dict]:
    rows: list[dict] = []
    for holding in holdings:
        if float(holding.get("marketValue") or 0) <= 0:
            continue
        code = str(holding.get("stockCode") or "")
        price = float(holding.get("currentPrice") or 0)
        qty = float(holding.get("holdQuantity") or 0)
        trades = by_code.get(code, [])
        buys = cycle_buys(trades)
        row = {
            "code": code,
            "name": str(holding.get("stockName") or ""),
            "price": price,
            "quantity": qty,
            "cost": float(holding.get("costPrice") or 0),
            "anchor": None,
            "anchor_date": "",
            "next": None,
            "next2": None,
            "distance": None,
            "note": "",
        }
        if not buys:
            row["note"] = "无买入流水"
            rows.append(row)
            continue
        low = min(buys, key=lambda trade: float(trade["entryPrice"]))
        anchor = float(low["entryPrice"])
        last = max(buys, key=lambda trade: str(trade.get("entryDate") or ""))
        row["anchor"] = anchor
        row["anchor_date"] = str(low.get("entryDate") or "")
        row["next"] = round(anchor * 0.96, 3)
        row["next2"] = round(row["next"] * 0.96, 3)
        row["distance"] = row["next"] / price - 1 if price else None
        notes: list[str] = []
        if (last.get("entryDate"), last.get("entryPrice")) != (
            low.get("entryDate"),
            low.get("entryPrice"),
        ):
            notes.append(
                f"锚点早于末次买入 {short_date(str(last.get('entryDate') or ''))} "
                f"{float(last.get('entryPrice') or 0):.3f}"
            )
        held = trade_quantity(trades)
        if abs(held - qty) > 1:
            notes.append(f"流水{held:,.0f}/持仓{qty:,.0f}")
        row["note"] = "；".join(notes)
        rows.append(row)
    rows.sort(key=lambda row: (row["distance"] is None, -(row["distance"] or 0)))
    return rows


def print_markdown(rows: list[dict]) -> None:
    print(f"# 4% 阶梯买点 · {datetime.now():%Y-%m-%d %H:%M}")
    print()
    print("| 代码 | 名称 | 现价 | 持仓 | 成本 | 锚点 | 下个买点 | 距现价 | 再下一档 | 备注 |")
    print("|---|---|---:|---:|---:|---|---:|---:|---:|---|")
    for row in rows:
        anchor = (
            f"{row['anchor']:.3f} ({short_date(row['anchor_date'])})"
            if row["anchor"] is not None
            else "-"
        )
        nxt = f"**{row['next']:.3f}**" if row["next"] is not None else "-"
        nxt2 = f"{row['next2']:.3f}" if row["next2"] is not None else "-"
        dist = f"{row['distance'] * 100:+.1f}%" if row["distance"] is not None else "-"
        print(
            f"| {row['code']} | {row['name']} | {row['price']:.3f} | {row['quantity']:,.0f} | "
            f"{row['cost']:.3f} | {anchor} | {nxt} | {dist} | {nxt2} | {row['note']} |"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="按 4% 定投法从投资账本流水计算 ETF 下一档买点")
    parser.add_argument("--hub", default=os.environ.get("MAGPIE_HUB_URL", DEFAULT_HUB))
    parser.add_argument("--days", type=int, default=1095)
    parser.add_argument("--fund-key", help="只查指定 fundKey（逗号分隔），默认全部股票账户")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    try:
        hub = Hub(args.hub)
        hub.initialize()
        if args.fund_key:
            fund, rzrq, manual = args.fund_key, "", ""
        else:
            fund, rzrq, manual = account_ids(hub)
            checks = funded_ids(hub, [item for item in fund.split(",") if item], rzrq, manual)
            fund = ",".join(checks)
        if not fund:
            raise HubError("没有找到股票账户")
        positions = hub.call(
            "tzzb__queryStockPosition",
            {"fundKey": fund, "rzrqFundKey": rzrq, "manualId": manual},
        )
        trades = dedupe(fetch_trades(hub, fund, rzrq, manual, args.days))
        by_code: dict[str, list[dict]] = defaultdict(list)
        for trade in trades:
            if trade.get("opName") in {BUY, SELL}:
                by_code[str(trade.get("stockCode") or "")].append(trade)
        result = build_rows(positions.get("holdings") or [], by_code)
        if args.json:
            print(json.dumps(result, ensure_ascii=False, indent=2))
        else:
            print_markdown(result)
        return 0
    except HubError as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"无法连接 {args.hub}: {exc}", file=sys.stderr)
        print(
            "检查 magpie 是否运行、tzzb 是否在 Library 里给 omp 开启，或用 --hub 指定。",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    sys.exit(main())
