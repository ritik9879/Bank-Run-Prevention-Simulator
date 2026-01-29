"""
Bank Run Prevention Simulator (Project 1C) — Single-file MVP reference implementation

Educational simulator demonstrating:
- Bank balance sheet & liquidity tracking
- Panic dynamics: confidence, news shocks, herd effect
- Deposit insurance & lender-of-last-resort (LoLR) interventions
- Simple contagion across a small interbank network
- Visualizations (matplotlib) for runs and bank health

NOTE: Keep repository PRIVATE per project confidentiality notice.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Tuple
import math
import random
import numpy as np
import matplotlib.pyplot as plt

# -------------------------
# Utilities
# -------------------------
def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))

@dataclass
class BalanceSheet:
    cash: float
    securities: float
    loans: float
    deposits: float
    wholesale_funding: float
    equity: float

    def assets(self) -> float:
        return self.cash + self.securities + self.loans

    def liabilities(self) -> float:
        return self.deposits + self.wholesale_funding

    def capital_ratio(self) -> float:
        a = self.assets()
        return (self.equity / a) if a > 0 else 0.0

    def liquidity_ratio(self) -> float:
        # simple liquidity: cash + liquid fraction of securities
        liquid_assets = self.cash + 0.9 * self.securities
        return liquid_assets / max(self.deposits, 1e-9)

@dataclass
class Bank:
    name: str
    bs: BalanceSheet
    insured_limit: float = 250_000.0  # educational (FDIC-like)
    deposit_rate: float = 0.02        # annualized, simplified
    alive: bool = True

    # state variables
    confidence: float = 0.85          # [0,1]
    queued_withdrawals: float = 0.0

    def apply_market_shock(self, sec_mtm_pct: float, loan_loss_pct: float):
        """Mark-to-market securities and apply loan losses (reduces equity)."""
        if not self.alive: 
            return
        sec_loss = max(0.0, -sec_mtm_pct) * self.bs.securities
        loan_loss = max(0.0, loan_loss_pct) * self.bs.loans
        self.bs.securities *= (1.0 + sec_mtm_pct)
        self.bs.loans *= (1.0 - loan_loss_pct)
        self.bs.equity -= (sec_loss + loan_loss)
        if self.bs.equity < 0:
            self.alive = False

    def withdrawal_probability(self, news: float, other_withdrawals_frac: float) -> float:
        """
        Panic dynamics (simplified): probability depositor withdraws.
        Reference form in brief:
        P(withdraw)=Sigmoid(beta0 + b1*capital + b2*liquidity + b3*news + b4*other + eps)
        """
        if not self.alive:
            return 1.0
        cap = self.bs.capital_ratio() * 100.0      # percentage points
        liq = self.bs.liquidity_ratio() * 100.0
        # coefficients (tunable)
        beta0 = -2.0
        b1 = -0.10
        b2 = -0.08
        b3 = 0.60     # bad news -> higher withdrawals if news < 0
        b4 = 3.50     # herd effect
        eps = random.gauss(0, 0.25)
        x = beta0 + b1*cap + b2*liq + b3*(-news) + b4*other_withdrawals_frac + eps
        return sigmoid(x)

    def process_withdrawals(self, requested: float, fire_sale_discount: float) -> float:
        """Pay as much withdrawals as possible using cash, then securities sale, then fail if needed."""
        if not self.alive:
            return 0.0
        paid = 0.0
        # use cash
        cash_pay = min(self.bs.cash, requested)
        self.bs.cash -= cash_pay
        paid += cash_pay
        requested -= cash_pay

        # sell securities (fire sale)
        if requested > 0 and self.bs.securities > 0:
            # need requested cash -> sell requested/(1-discount) face value capped by holdings
            effective_price = max(1e-6, 1.0 - fire_sale_discount)
            face_to_sell = min(self.bs.securities, requested / effective_price)
            cash_from_sale = face_to_sell * effective_price
            self.bs.securities -= face_to_sell
            self.bs.equity -= (face_to_sell - cash_from_sale)  # loss from discount
            pay2 = min(cash_from_sale, requested)
            paid += pay2
            requested -= pay2

        # if still requested > 0 => illiquid -> fail
        if requested > 1e-6:
            self.alive = False
            self.queued_withdrawals += requested
        return paid

    def borrow_lolr(self, amount: float, penalty_rate: float = 0.06):
        """Lender of last resort: increase cash and wholesale funding (collateral assumed)."""
        if not self.alive:
            return
        self.bs.cash += amount
        self.bs.wholesale_funding += amount
        # cost reflected as slightly lower confidence (penalty stigma) - educational
        self.confidence = max(0.0, self.confidence - 0.01)

    def apply_deposit_insurance_announcement(self, boost: float = 0.10):
        """Insurance guarantee can restore confidence (educational)."""
        if not self.alive:
            return
        self.confidence = min(1.0, self.confidence + boost)

@dataclass
class Scenario:
    name: str
    days: int = 30
    base_withdraw_rate: float = 0.01
    news_vol: float = 0.7
    fire_sale_discount: float = 0.30  # 30% discount in panic
    sec_mtm_vol: float = 0.01
    loan_loss_shock: float = 0.00
    lolr_enabled: bool = True
    insurance_enabled: bool = True

def run_simulation(seed: int = 7):
    random.seed(seed)
    np.random.seed(seed)

    # simple 3-bank system
    banks = [
        Bank("Bank A", BalanceSheet(cash=90, securities=220, loans=690, deposits=850, wholesale_funding=100, equity=50)),
        Bank("Bank B", BalanceSheet(cash=70, securities=260, loans=670, deposits=860, wholesale_funding=80,  equity=60)),
        Bank("Bank C", BalanceSheet(cash=80, securities=240, loans=680, deposits=840, wholesale_funding=90,  equity=70)),
    ]

    # interbank network (educational)
    edges = [("Bank A","Bank B"), ("Bank B","Bank C"), ("Bank C","Bank A")]
    name_to_idx = {b.name:i for i,b in enumerate(banks)}

    scenario = Scenario(name="Rumor + Liquidity Stress", days=30, loan_loss_shock=0.02)

    T = scenario.days
    # metrics
    hist = {b.name: {"deposits":[], "cash":[], "securities":[], "equity":[], "confidence":[], "alive":[]} for b in banks}
    news_series = []
    system_withdrawals = []

    # initial confidences
    for b in banks:
        b.confidence = 0.85

    for t in range(T):
        # news shock (negative is bad)
        news = random.gauss(0.0, scenario.news_vol)
        news_series.append(news)

        # market mark-to-market (e.g., rate shock hits securities) and loan losses in early days
        sec_mtm = random.gauss(0.0, scenario.sec_mtm_vol)
        loan_loss = scenario.loan_loss_shock if (t in [3,4,5]) else 0.0

        # first pass: update bank fundamentals and confidence
        for b in banks:
            if not b.alive:
                continue
            b.apply_market_shock(sec_mtm_pct=sec_mtm, loan_loss_pct=loan_loss)
            # confidence update: bad news & low capital/liquidity reduce confidence
            cap = b.bs.capital_ratio()
            liq = b.bs.liquidity_ratio()
            b.confidence = np.clip(b.confidence + 0.05*news + 0.10*(cap-0.05) + 0.05*(liq-0.15), 0.0, 1.0)

        # herd effect computed as yesterday withdrawal intensity (use last system withdrawals)
        last_withdraw = system_withdrawals[-1] if system_withdrawals else 0.0
        herd = min(1.0, last_withdraw/50.0)  # scaled

        # compute withdrawals per bank
        total_withdraw_today = 0.0
        for b in banks:
            if not b.alive:
                # dead bank has max withdrawal pressure (everyone wants funds)
                w = 0.20 * b.bs.deposits
                total_withdraw_today += w
                continue
            p = b.withdrawal_probability(news=news, other_withdrawals_frac=herd)  # [0,1]
            # withdrawal fraction grows when confidence is low
            frac = scenario.base_withdraw_rate + (1.0 - b.confidence)*0.10 + p*0.05
            frac = np.clip(frac, 0.0, 0.30)
            w = frac * b.bs.deposits
            # reduce deposits by withdrawals requested (even if not fully paid, deposit base leaves / queued)
            b.bs.deposits -= w
            total_withdraw_today += w

            # policy: deposit insurance announcement once panic crosses threshold
            if scenario.insurance_enabled and herd > 0.35 and t == 6:
                b.apply_deposit_insurance_announcement(boost=0.12)

            # policy: LoLR if cash is too low vs requested today
            if scenario.lolr_enabled:
                if b.bs.cash < 0.40*w and b.alive:
                    b.borrow_lolr(amount=0.50*w, penalty_rate=0.06)

            # pay withdrawals (cash + securities fire sale)
            b.process_withdrawals(requested=w, fire_sale_discount=scenario.fire_sale_discount)

        system_withdrawals.append(total_withdraw_today)

        # contagion: if a bank fails, counterparties lose some interbank funding confidence
        failed = [b for b in banks if not b.alive]
        if failed:
            failed_names = set(b.name for b in failed)
            for (u,v) in edges:
                if u in failed_names:
                    banks[name_to_idx[v]].confidence = max(0.0, banks[name_to_idx[v]].confidence - 0.08)

        # record history
        for b in banks:
            hist[b.name]["deposits"].append(b.bs.deposits)
            hist[b.name]["cash"].append(b.bs.cash)
            hist[b.name]["securities"].append(b.bs.securities)
            hist[b.name]["equity"].append(b.bs.equity)
            hist[b.name]["confidence"].append(b.confidence)
            hist[b.name]["alive"].append(1 if b.alive else 0)

    return hist, news_series, system_withdrawals, edges

def make_plots(hist, news, sys_wd, edges, out_prefix="bankrun"):
    # Plot 1: System withdrawals
    plt.figure()
    plt.plot(sys_wd)
    plt.title("System Withdrawals per Day")
    plt.xlabel("Day")
    plt.ylabel("Withdrawals (arbitrary units)")
    plt.tight_layout()
    plt.savefig(f"{out_prefix}_system_withdrawals.png", dpi=200)
    plt.close()

    # Plot 2: Confidence lines
    plt.figure()
    for name, d in hist.items():
        plt.plot(d["confidence"], label=name)
    plt.title("Bank Confidence Index")
    plt.xlabel("Day"); plt.ylabel("Confidence (0-1)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{out_prefix}_confidence.png", dpi=200)
    plt.close()

    # Plot 3: Liquidity (cash) over time
    plt.figure()
    for name, d in hist.items():
        plt.plot(d["cash"], label=name)
    plt.title("Cash / Liquidity Position Over Time")
    plt.xlabel("Day"); plt.ylabel("Cash")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{out_prefix}_cash.png", dpi=200)
    plt.close()

    # Plot 4: Balance sheet snapshot (stacked bar) for day 0 vs last day for Bank A
    bankA = hist["Bank A"]
    d0 = 0
    dL = len(bankA["cash"])-1

    assets0 = [bankA["cash"][d0], bankA["securities"][d0], 1000 - (bankA["cash"][d0]+bankA["securities"][d0])]  # loans approx
    assetsL = [bankA["cash"][dL], bankA["securities"][dL], 1000 - (bankA["cash"][dL]+bankA["securities"][dL])]
    # NOTE: loans not recorded directly in hist for compactness; we show approximate decomposition for visualization
    labels = ["Cash","Securities","Loans (approx)"]
    x = np.arange(2)
    bottom = np.zeros(2)
    plt.figure()
    for i,lab in enumerate(labels):
        vals = [assets0[i], assetsL[i]]
        plt.bar(x, vals, bottom=bottom, label=lab)
        bottom += vals
    plt.xticks(x, ["Day 0","Day Last"])
    plt.title("Bank A Assets Snapshot (Illustrative)")
    plt.ylabel("Amount")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{out_prefix}_balancesheet_assets.png", dpi=200)
    plt.close()

    # Plot 5: Interbank network (contagion channels)
    import networkx as nx
    G = nx.DiGraph()
    G.add_edges_from(edges)
    pos = nx.circular_layout(G)
    plt.figure()
    nx.draw(G, pos, with_labels=True, node_size=1800, arrows=True)
    plt.title("Interbank Network (Contagion Channels)")
    plt.tight_layout()
    plt.savefig(f"{out_prefix}_network.png", dpi=200)
    plt.close()

def main():
    hist, news, sys_wd, edges = run_simulation()
    make_plots(hist, news, sys_wd, edges, out_prefix="bankrun")
    print("Generated plots: bankrun_*.png")
    # quick view
    # plt.show()

if __name__ == "__main__":
    main()
