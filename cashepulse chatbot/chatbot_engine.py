import os
import re
import sqlite3
from datetime import datetime, timedelta
from typing import Dict, Any, Optional, Tuple
import joblib
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL_PATH = os.path.join(BASE_DIR, "models", "chatbot_intent_model.joblib")

ROMAN_URDU_MARKERS = {
    "mera", "meri", "mere", "kitna", "kitne", "kitny", "kaise", "kesy", "kya", "kiya",
    "karun", "karna", "krna", "krny", "kroo", "kro", "karo", "batao", "btao", "btaoo",
    "bata", "dikhao", "kharcha", "kharchay", "mahine", "mahina", "din", "paise", "paisa",
    "agar", "agr", "rakhun", "rakhna", "hoga", "hogi", "nahi", "nhi", "bhai", "shukriya",
    "salam", "assalam", "alaikum", "assalamualaikum", "aoa", "nuksan", "faida", "bachat",
    "banda", "bande", "tankhwa", "aamdani", "kahan", "kyun", "behtar", "bachane", "barhega",
    "nikal", "hata", "kam", "zyada", "aik", "ek", "mjy", "mujhe", "apna", "apny", "wala",
    "wali", "wale", "toh", "mein", "haan", "hun", "hain", "rha", "rhi", "raha", "rahi"
}

REMOVE_WORDS = {"remove", "rmove", "remov", "fire", "firing", "layoff", "lay", "nikal", "hata", "dismiss", "terminate", "downsize", "let go"}
HIRE_WORDS = {"hire", "hiring", "add", "recruit", "rakh", "rakhun", "rakhna", "new", "naya", "naye"}
STAFF_WORDS = {"employee", "employe", "employees", "staff", "worker", "workers", "developer", "developers", "engineer", "accountant", "manager", "banda", "bande", "log", "team", "payroll"}
CUT_WORDS = {"cut", "reduce", "decrease", "lower", "trim", "kam", "ghata", "save", "bacha"}
REVENUE_WORDS = {"revenue", "sales", "income", "aamdani", "earning", "earnings"}

def preprocess_text(text: str) -> str:
    text = str(text).lower().strip()
    text = re.sub(r"\b\d+(?:,\d+)*(?:\.\d+)?\s*(?:k|lakh|lac|m|million)?\b", " <AMOUNT> ", text)
    text = re.sub(r"[^a-z0-9<>\s\-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def is_roman_urdu(text: str) -> bool:
    words = set(re.findall(r"[a-z]+", text.lower()))
    return len(words.intersection(ROMAN_URDU_MARKERS)) >= 1

def extract_entities(text: str) -> Dict[str, Any]:
    """Extracts PKR amount, employee count, duration (months), and percentage."""
    t = text.lower().replace(",", "")
    entities = {"amount": None, "count": 1, "months": 3, "percent": None}

    pct_m = re.search(r"(\d+(?:\.\d+)?)\s*(?:%|percent)", t)
    if pct_m:
        entities["percent"] = float(pct_m.group(1))

    dur_m = re.search(r"(\d+)\s*(?:month|months|mahine|mahina|mo)\b", t)
    if dur_m:
        entities["months"] = max(1, int(dur_m.group(1)))

    cnt_m = re.search(
        r"\b(\d+)\s*(?:new\s+)?(?:employee|employe|employees|staff|developer|developers|worker|workers|engineer|engineers|sales|people|log|bande|banda|accountant|manager)\b",
        t
    )
    if cnt_m:
        entities["count"] = max(1, int(cnt_m.group(1)))

    lakh_m = re.search(r"(\d+(?:\.\d+)?)\s*(?:lakh|lac|lacs|lakhs)\b", t)
    k_m = re.search(r"(\d+(?:\.\d+)?)\s*k\b", t)
    mill_m = re.search(r"(\d+(?:\.\d+)?)\s*(?:m|million)\b", t)
    plain_m = re.findall(r"\b(\d{4,9}(?:\.\d+)?)\b", t)

    if lakh_m:
        entities["amount"] = float(lakh_m.group(1)) * 100000.0
    elif mill_m:
        entities["amount"] = float(mill_m.group(1)) * 1000000.0
    elif k_m:
        entities["amount"] = float(k_m.group(1)) * 1000.0
    elif plain_m:
        entities["amount"] = float(plain_m[0])

    return entities

def fmt_pkr(amount: float) -> str:
    return f"PKR {round(float(amount)):,}"

def load_user_financial_profile(
    db_path: Optional[str] = None,
    user_id: Optional[int] = None,
    user_name: Optional[str] = None,
    fallback_profile: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """
    Loads the logged-in user's real name & real-time financial metrics from SQLite DB.
    Never hardcodes a specific person's name.
    """
    resolved_name = (user_name or "").strip()

    if db_path and user_id is not None and os.path.exists(db_path):
        conn = sqlite3.connect(db_path)
        conn.row_factory = sqlite3.Row
        if not resolved_name:
            u_row = conn.execute("SELECT name FROM users WHERE id = ?", (user_id,)).fetchone()
            if u_row and u_row["name"]:
                resolved_name = str(u_row["name"]).strip()
        rows = conn.execute(
            "SELECT * FROM transactions WHERE user_id = ? ORDER BY transaction_date ASC, id ASC",
            (user_id,)
        ).fetchall()
        conn.close()

        if rows:
            df = pd.DataFrame([dict(r) for r in rows])
            df["date"] = pd.to_datetime(df["transaction_date"], errors="coerce")
            df["ym"] = df["date"].dt.to_period("M").astype(str)
            monthly = df.groupby(["ym", "transaction_type"])["amount"].sum().unstack(fill_value=0.0)
            avg_inc = float(monthly.get("income", pd.Series([0])).tail(3).mean())
            avg_exp = float(monthly.get("expense", pd.Series([0])).tail(3).mean())
            cur_bal = float(df["balance"].iloc[-1]) if (df["balance"] > 0).any() else max(0.0, avg_inc - avg_exp)
            net_monthly = avg_inc - avg_exp
            runway_days = min(365, max(1, int(round(cur_bal / max(avg_exp / 30.0, 1.0)))))
            exp_df = df[df["transaction_type"] == "expense"]
            tot_exp = float(exp_df["amount"].sum()) or 1.0
            top_cats = [
                {"category": str(c), "amount": round(float(v), 2), "percent": round(float(v) / tot_exp * 100, 1)}
                for c, v in exp_df.groupby("category")["amount"].sum().sort_values(ascending=False).head(4).items()
            ]
            return {
                "user_name": resolved_name,
                "current_balance": round(cur_bal, 2),
                "monthly_income": round(avg_inc, 2),
                "monthly_expense": round(avg_exp, 2),
                "net_monthly_cashflow": round(net_monthly, 2),
                "daily_burn": round(avg_exp / 30.0, 2),
                "runway_days": runway_days,
                "zero_date": (datetime.today() + timedelta(days=runway_days)).strftime("%d %b %Y"),
                "forecast_30d": round(max(0.0, cur_bal + net_monthly), 2),
                "forecast_60d": round(max(0.0, cur_bal + net_monthly * 2), 2),
                "forecast_90d": round(max(0.0, cur_bal + net_monthly * 3), 2),
                "top_categories": top_cats
            }

    if fallback_profile:
        prof = dict(fallback_profile)
        if resolved_name:
            prof["user_name"] = resolved_name
        elif "user_name" not in prof:
            prof["user_name"] = ""
        return prof

    return {
        "user_name": resolved_name,  # Empty string if guest -> no hardcoded student name!
        "current_balance": 1976000.0,
        "monthly_income": 1560000.0,
        "monthly_expense": 1480000.0,
        "net_monthly_cashflow": 80000.0,
        "daily_burn": 49333.0,
        "runway_days": 40,
        "zero_date": (datetime.today() + timedelta(days=40)).strftime("%d %b %Y"),
        "forecast_30d": 2056000.0,
        "forecast_60d": 2136000.0,
        "forecast_90d": 2216000.0,
        "top_categories": [
            {"category": "Salary", "amount": 520000.0, "percent": 35.1},
            {"category": "Supplier", "amount": 380000.0, "percent": 25.7},
            {"category": "Rent", "amount": 180000.0, "percent": 12.2},
            {"category": "Utilities", "amount": 115000.0, "percent": 7.8}
        ]
    }


class CashPulseChatbot:
    def __init__(self, model_path: str = DEFAULT_MODEL_PATH):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Trained chatbot model not found at {model_path}. Run train_chatbot.py first.")
        self.model = joblib.load(model_path)

    def predict_intent(self, message: str) -> Tuple[str, float]:
        cleaned = preprocess_text(message)
        probs = self.model.predict_proba([cleaned])[0]
        idx = int(np.argmax(probs))
        intent = str(self.model.classes_[idx])
        conf = round(float(probs[idx]), 4)

        # Semantic action disambiguation guardrail (prevents opposite-action confusion on heavy typos)
        words = set(re.findall(r"[a-z]+", message.lower()))
        has_staff = bool(words.intersection(STAFF_WORDS))
        has_remove = bool(words.intersection(REMOVE_WORDS)) or ("kam" in words and has_staff)
        has_hire = bool(words.intersection(HIRE_WORDS))

        if has_staff and has_remove and not has_hire:
            return "remove_employee_simulation", max(conf, 0.90)
        if has_staff and has_hire and not has_remove:
            return "hire_employee_simulation", max(conf, 0.90)

        return intent, conf

    def respond(
        self,
        message: str,
        user_name: Optional[str] = None,
        user_profile: Optional[Dict[str, Any]] = None,
        db_path: Optional[str] = None,
        user_id: Optional[int] = None
    ) -> Dict[str, Any]:
        intent, confidence = self.predict_intent(message)
        entities = extract_entities(message)
        urdu = is_roman_urdu(message)
        p = load_user_financial_profile(
            db_path=db_path, user_id=user_id, user_name=user_name, fallback_profile=user_profile
        )

        # Higher confidence threshold prevents forcing unrelated questions into wrong templates
        if confidence < 0.45 or intent == "out_of_scope":
            reply = (
                "Main sirf **CashPulse Financial Intelligence** aur aap ke account data mein madad kar sakta hun. "
                "Aap mujh se yeh pooch sakte hain:\n"
                "• Bank statement upload, transactions edit, ya PDF/Excel report download guide\n"
                "• Mera current balance, profit/loss, burn rate, ya Cash Runway\n"
                "• 90-day AI forecast aur top expenses\n"
                "• Employee hire ya remove karne ka profit/loss impact (e.g., '80k salary wala employee remove karun to kitna faida hoga?')"
                if urdu else
                "I'm specialized in **CashPulse Financial Intelligence** and your account data. You can ask me about:\n"
                "• Uploading bank statements, managing transactions, or downloading PDF/Excel reports\n"
                "• Your live balance, monthly profit/loss, burn rate, or Cash Runway\n"
                "• Your 90-day AI forecast & top expense categories\n"
                "• Hiring or removing employees, cutting costs, or What-If scenarios (e.g., 'What if I remove 1 employee at 80k?')"
            )
            return {
                "intent": "out_of_scope" if intent == "out_of_scope" else "low_confidence_fallback",
                "confidence": confidence,
                "language": "Roman Urdu" if urdu else "English",
                "entities": entities,
                "reply": reply
            }

        reply = self._generate_response(intent, message, entities, p, urdu)
        return {
            "intent": intent,
            "confidence": confidence,
            "language": "Roman Urdu" if urdu else "English",
            "entities": entities,
            "reply": reply
        }

    def _generate_response(self, intent: str, raw_msg: str, ent: Dict[str, Any], p: Dict[str, Any], urdu: bool) -> str:
        bal = p["current_balance"]
        inc = p["monthly_income"]
        exp = p["monthly_expense"]
        net = inc - exp
        runway = p["runway_days"]
        name_part = f" {p['user_name']}" if p.get("user_name") else ""

        if intent == "greeting":
            return (
                f"Assalam-o-Alaikum{name_part}! Main CashPulse AI Assistant hun. "
                "Aap mujh se web app guide, bank statement upload, cash runway, 90-day forecast, ya employee hire/remove karne ka profit/loss pooch sakte hain."
                if urdu else
                f"Hello{name_part}! I'm your CashPulse AI Financial Assistant. "
                "Ask me about using the platform, uploading statements, your Cash Runway, 90-day forecast, or simulating hiring/removing staff."
            )

        if intent == "goodbye":
            return (
                f"Allah Hafiz{name_part}! Jab bhi financial guidance ya CashPulse help chahiye ho, zaroor poochiye ga."
                if urdu else
                f"Goodbye{name_part}! Reach out anytime you need liquidity insights or help with CashPulse."
            )

        if intent == "app_upload_help":
            return (
                "Bank statement upload karne ka tarika:\n"
                "1. Left sidebar mein **Upload Statement** kholein.\n"
                "2. Apna bank select karein (**HBL, Meezan Bank, Bank Alfalah, ya UBL**).\n"
                "3. File drop karein: **CSV, Excel (.xlsx), Text PDF, ya clear Scanned Image (JPG/PNG)**.\n"
                "4. **Upload, Parse & Categorize with AI** click karein.\n"
                "*Tip:* Agar scan dhundla ho aur OCR fail ho to bank app se CSV/Excel export kar ke upload karein."
                if urdu else
                "How to upload your bank statement:\n"
                "1. Open **Upload Statement** from the left sidebar.\n"
                "2. Choose your bank (**HBL, Meezan Bank, Bank Alfalah, or UBL**).\n"
                "3. Drop your file (**CSV, Excel .xlsx, Text PDF, or clear JPG/PNG**).\n"
                "4. Click **Upload, Parse & Categorize with AI**.\n"
                "*Tip:* If a blurry photo fails OCR, upload the bank's native CSV/Excel export."
            )

        if intent == "transaction_management_help":
            return (
                "Transactions manage karne ka tarika:\n"
                "• **View / Search:** Sidebar mein **Transactions** tab kholein aur search bar, date, type (Income/Expense), ya category filter use karein.\n"
                "• **Add Manual Entry:** Upar **Add Transaction** button click karein (category khali chhor dein to AI khud categorize kar dega).\n"
                "• **Edit / Delete:** Har row ke right side par **Pencil (Edit)** aur **Trash (Delete)** buttons maujood hain.\n"
                "• **Export:** **Export CSV** button se poora ledger Excel mein save kar lein."
                if urdu else
                "How to manage your transactions in CashPulse:\n"
                "• **Search & Filter:** Go to **Transactions** in the sidebar and filter by keyword, date, type, or category.\n"
                "• **Add Entry:** Click **Add Transaction** (leave category blank for automatic AI categorization).\n"
                "• **Edit or Delete:** Use the **Pencil** or **Trash** icons on the right side of any row.\n"
                "• **Export:** Click **Export CSV** to download your full ledger."
            )

        if intent == "report_export_help":
            return (
                "CA-style PDF ya Excel report download karne ka tarika:\n"
                "1. Sidebar mein **Reports & Export** tab par jayein.\n"
                "2. **Report Type** select karein (Statement Summary, 90-Day Forecast, Income & Expense, Liquidity, ya Cash Runway).\n"
                "3. **Export Format** mein **PDF (.pdf)** ya **Excel (.xlsx)** choose karein.\n"
                "4. **Generate & Save Report** par click karein — neeche history list mein **Download** button aa jayega."
                if urdu else
                "How to generate and download CA-style reports:\n"
                "1. Open **Reports & Export** from the sidebar.\n"
                "2. Pick a **Report Type** (Statement Summary, 90-Day Forecast, Income & Expense, Liquidity, or Cash Runway).\n"
                "3. Select **PDF (.pdf)** or **Excel (.xlsx)**.\n"
                "4. Click **Generate & Save Report**, then hit **Download** from your report history."
            )

        if intent == "app_navigation_help":
            return (
                "CashPulse Web App ka quick guide:\n"
                "• **Dashboard:** Live balance, Cash Runway clock, aur monthly charts.\n"
                "• **Upload Statement:** Apni bank statement upload karein (pehle upload karne par hi dashboard populate hoga).\n"
                "• **Transactions:** Manual entries add/edit/delete aur filter karein.\n"
                "• **90-Day Forecast & Cash Runway:** Agle 90 din ki AI prediction aur survival timer.\n"
                "• **What-If Simulator:** Hiring, expense cuts, ya revenue changes test karein.\n"
                "• **Reports & Export:** PDF aur Excel reports download karein."
                if urdu else
                "Quick guide to CashPulse:\n"
                "• **Dashboard:** Live balance, Cash Runway clock, and monthly analytics.\n"
                "• **Upload Statement:** Import your bank statement first to populate all charts.\n"
                "• **Transactions:** Search, add, edit, or delete entries.\n"
                "• **90-Day Forecast & Cash Runway:** AI projections and survival timer.\n"
                "• **What-If Simulator:** Test hiring, cost cuts, or revenue changes.\n"
                "• **Reports & Export:** Download CA-style PDF and Excel reports."
            )

        if intent == "check_balance_summary":
            status_word = "PROFIT" if net >= 0 else "LOSS"
            return (
                f"Aap ke account ka live summary:\n"
                f"• **Current Balance:** {fmt_pkr(bal)}\n"
                f"• **Avg Monthly Income:** {fmt_pkr(inc)}\n"
                f"• **Avg Monthly Expense:** {fmt_pkr(exp)}\n"
                f"• **Monthly Net {status_word}:** {'+' if net >= 0 else '-'}{fmt_pkr(abs(net))}/month"
                if urdu else
                f"Your live financial summary:\n"
                f"• **Current Balance:** {fmt_pkr(bal)}\n"
                f"• **Avg Monthly Income:** {fmt_pkr(inc)}\n"
                f"• **Avg Monthly Expense:** {fmt_pkr(exp)}\n"
                f"• **Monthly Net {status_word}:** {'+' if net >= 0 else '-'}{fmt_pkr(abs(net))}/month"
            )

        if intent == "check_cash_runway":
            risk = "HIGH RISK (Critical)" if runway <= 30 else ("MODERATE (Needs Attention)" if runway <= 60 else "HEALTHY (Stable)")
            return (
                f"Aap ka **Cash Runway (Survival Timer)**:\n"
                f"• **Remaining Runway:** {runway} days\n"
                f"• **Daily Burn Rate:** {fmt_pkr(p['daily_burn'])}/day\n"
                f"• **Estimated Zero Balance Date:** {p['zero_date']}\n"
                f"• **Liquidity Risk Level:** {risk}"
                if urdu else
                f"Your **Cash Runway (Survival Timer)**:\n"
                f"• **Remaining Runway:** {runway} days\n"
                f"• **Daily Burn Rate:** {fmt_pkr(p['daily_burn'])}/day\n"
                f"• **Estimated Zero Balance Date:** {p['zero_date']}\n"
                f"• **Liquidity Risk Level:** {risk}"
            )

        if intent == "check_forecast":
            trend = "behtar (upward)" if p["forecast_90d"] >= bal else "kam (downward)"
            return (
                f"Aap ka **90-Day AI Cash Flow Forecast**:\n"
                f"• **Aaj:** {fmt_pkr(bal)}\n"
                f"• **30 Din Baad:** {fmt_pkr(p['forecast_30d'])}\n"
                f"• **60 Din Baad:** {fmt_pkr(p['forecast_60d'])}\n"
                f"• **90 Din Baad:** {fmt_pkr(p['forecast_90d'])}\n"
                f"Overall cash flow trend **{trend}** hai."
                if urdu else
                f"Your **90-Day AI Cash Flow Forecast**:\n"
                f"• **Today:** {fmt_pkr(bal)}\n"
                f"• **After 30 Days:** {fmt_pkr(p['forecast_30d'])}\n"
                f"• **After 60 Days:** {fmt_pkr(p['forecast_60d'])}\n"
                f"• **After 90 Days:** {fmt_pkr(p['forecast_90d'])}"
            )

        if intent == "expense_breakdown":
            cats = p.get("top_categories", [])
            lines = "\n".join([f"• **{c['category']}:** {fmt_pkr(c['amount'])} ({c['percent']}%)" for c in cats])
            return (
                f"Aap ke sab se baray expense categories:\n{lines}"
                if urdu else
                f"Your top monthly expense categories:\n{lines}"
            )

        if intent == "remove_employee_simulation":
            used_default = ent["amount"] is None
            per_emp = ent["amount"] if ent["amount"] else 100000.0
            cnt = ent["count"]
            months = ent["months"]
            saved_monthly = per_emp * cnt
            new_exp = max(1000.0, exp - saved_monthly)
            new_net = inc - new_exp
            total_saved = saved_monthly * months
            new_runway = min(365, max(1, int(round(bal / max(new_exp / 30.0, 1.0)))))
            runway_diff = new_runway - runway
            note_ur = "\n*Note:* Aap ne salary mention nahi ki thi, is liye average **PKR 100,000/month** assume kiya gaya hai. Exact calculation ke liye salary likhein (e.g., *'80k wala employee remove karun to?'*)." if used_default else ""
            note_en = "\n*Note:* No salary was specified, so an estimated **PKR 100,000/month** was used. Include the exact salary (e.g., *'remove 1 employee at 80k'*) for exact figures." if used_default else ""
            return (
                f"**Employee Removal / Cost Saving Analysis** ({cnt} employee @ {fmt_pkr(per_emp)}/month, {months} months):\n"
                f"• **Monthly Payroll Saving:** +{fmt_pkr(saved_monthly)}/month ({months}-month total saving: **{fmt_pkr(total_saved)}**)\n"
                f"• **Monthly Expense:** {fmt_pkr(exp)} → **{fmt_pkr(new_exp)}**\n"
                f"• **Monthly Net Profit/Loss:** {'+' if net>=0 else '-'}{fmt_pkr(abs(net))} → **{'+' if new_net>=0 else '-'}{fmt_pkr(abs(new_net))}**\n"
                f"• **Cash Runway Gain:** {runway} days → **{new_runway} days** ({runway_diff:+d} days)\n"
                f"• **Verdict:** Is decision se aap ka monthly profit **{fmt_pkr(saved_monthly)}** barh jayega aur cash runway **{abs(runway_diff)} din** extend hoga.{note_ur}"
                if urdu else
                f"**Employee Removal / Cost Saving Analysis** ({cnt} employee(s) @ {fmt_pkr(per_emp)}/month for {months} months):\n"
                f"• **Monthly Payroll Saving:** +{fmt_pkr(saved_monthly)}/month ({months}-month total saving: **{fmt_pkr(total_saved)}**)\n"
                f"• **Monthly Expense:** {fmt_pkr(exp)} → **{fmt_pkr(new_exp)}**\n"
                f"• **Monthly Net Profit/Loss:** {'+' if net>=0 else '-'}{fmt_pkr(abs(net))} → **{'+' if new_net>=0 else '-'}{fmt_pkr(abs(new_net))}**\n"
                f"• **Cash Runway Gain:** {runway} days → **{new_runway} days** ({runway_diff:+d} days)\n"
                f"• **Recommendation:** Removing this payroll cost improves monthly cash flow by **{fmt_pkr(saved_monthly)}** and extends your runway by **{abs(runway_diff)} days**.{note_en}"
            )

        if intent == "hire_employee_simulation":
            used_default = ent["amount"] is None
            per_emp = ent["amount"] if ent["amount"] else 100000.0
            cnt = ent["count"]
            months = ent["months"]
            added_monthly = per_emp * cnt
            new_exp = exp + added_monthly
            new_net = inc - new_exp
            total_cost = added_monthly * months
            new_runway = min(365, max(1, int(round(bal / max(new_exp / 30.0, 1.0)))))
            runway_diff = new_runway - runway
            note_ur = "\n*Note:* Exact salary mention nahi ki gayi thi, is liye **PKR 100,000/month** assume kiya gaya hai." if used_default else ""
            note_en = "\n*Note:* No salary was specified, so **PKR 100,000/month** was assumed." if used_default else ""
            verdict_ur = (
                f"Aap **monthly PROFIT ({fmt_pkr(new_net)}/month)** mein rahenge — aap yeh hiring afford kar sakte hain."
                if new_net >= 0 else
                f"Aap **monthly LOSS ({fmt_pkr(abs(new_net))}/month)** mein chale jayenge — pehle revenue barhana ya kharcha kam karna behtar hoga."
            )
            verdict_en = (
                f"You remain **profitable ({fmt_pkr(new_net)}/month)** — this hire is affordable."
                if new_net >= 0 else
                f"This puts you into a **monthly LOSS of {fmt_pkr(abs(new_net))}/month** — consider boosting revenue or trimming costs first."
            )
            return (
                f"**Employee Hiring Impact Analysis** ({cnt} employee @ {fmt_pkr(per_emp)}/month, {months} months):\n"
                f"• **Additional Payroll Cost:** +{fmt_pkr(added_monthly)}/month ({months}-month total: {fmt_pkr(total_cost)})\n"
                f"• **Monthly Net Profit/Loss:** {'+' if net>=0 else '-'}{fmt_pkr(abs(net))} → **{'+' if new_net>=0 else '-'}{fmt_pkr(abs(new_net))}**\n"
                f"• **Cash Runway Impact:** {runway} days → **{new_runway} days** ({runway_diff:+d} days)\n"
                f"• **Verdict:** {verdict_ur}{note_ur}"
                if urdu else
                f"**Employee Hiring Impact Analysis** ({cnt} employee(s) @ {fmt_pkr(per_emp)}/month for {months} months):\n"
                f"• **Additional Payroll Cost:** +{fmt_pkr(added_monthly)}/month ({months}-month total: {fmt_pkr(total_cost)})\n"
                f"• **Monthly Net Profit/Loss:** {'+' if net>=0 else '-'}{fmt_pkr(abs(net))} → **{'+' if new_net>=0 else '-'}{fmt_pkr(abs(new_net))}**\n"
                f"• **Cash Runway Impact:** {runway} days → **{new_runway} days** ({runway_diff:+d} days)\n"
                f"• **Recommendation:** {verdict_en}{note_en}"
            )

        if intent == "what_if_expense_simulation":
            words = set(re.findall(r"[a-z]+", raw_msg.lower()))
            is_cut = bool(words.intersection(CUT_WORDS))
            is_rev = bool(words.intersection(REVENUE_WORDS))
            months = ent["months"]

            if is_rev:
                delta = (inc * ent["percent"] / 100.0) if ent["percent"] else (ent["amount"] or 150000.0)
                is_drop = any(w in words for w in {"drop", "drops", "fall", "falls", "decrease", "kam", "down", "less"})
                new_inc = max(0.0, inc - delta) if is_drop else (inc + delta)
                new_net = new_inc - exp
                return (
                    f"**Revenue What-If Result** ({'-' if is_drop else '+'}{fmt_pkr(delta)}/month):\n"
                    f"• **New Monthly Income:** {fmt_pkr(new_inc)}\n"
                    f"• **New Monthly Profit/Loss:** {'+' if new_net>=0 else '-'}{fmt_pkr(abs(new_net))}"
                    if urdu else
                    f"**Revenue Scenario Result** ({'-' if is_drop else '+'}{fmt_pkr(delta)}/month):\n"
                    f"• **Projected Monthly Income:** {fmt_pkr(new_inc)}\n"
                    f"• **Projected Monthly Profit/Loss:** {'+' if new_net>=0 else '-'}{fmt_pkr(abs(new_net))}"
                )

            delta = (exp * ent["percent"] / 100.0) if ent["percent"] else (ent["amount"] or 100000.0)
            new_exp = max(1000.0, exp - delta) if is_cut else (exp + delta)
            new_net = inc - new_exp
            new_runway = min(365, max(1, int(round(bal / max(new_exp / 30.0, 1.0)))))
            runway_diff = new_runway - runway
            sign = "-" if is_cut else "+"
            return (
                f"**What-If Expense Result** ({sign}{fmt_pkr(delta)}/month, {months} months):\n"
                f"• **New Monthly Expense:** {fmt_pkr(new_exp)}\n"
                f"• **New Monthly Profit/Loss:** {'+' if new_net>=0 else '-'}{fmt_pkr(abs(new_net))}\n"
                f"• **Cash Runway:** {runway} days → **{new_runway} days** ({runway_diff:+d} days)"
                if urdu else
                f"**What-If Expense Result** ({sign}{fmt_pkr(delta)}/month for {months} months):\n"
                f"• **Projected Monthly Expense:** {fmt_pkr(new_exp)}\n"
                f"• **Projected Monthly Profit/Loss:** {'+' if new_net>=0 else '-'}{fmt_pkr(abs(new_net))}\n"
                f"• **Cash Runway:** {runway} days → **{new_runway} days** ({runway_diff:+d} days)"
            )

        if intent == "financial_advice":
            top_cat = p["top_categories"][0]["category"] if p.get("top_categories") else "operating costs"
            top_amt = p["top_categories"][0]["amount"] if p.get("top_categories") else exp * 0.25
            save_15 = top_amt * 0.15
            return (
                f"Aap ke live data ke mutabiq **CashPulse Action Plan**:\n"
                f"1. **Top Cost Control:** Sab se bara kharcha **{top_cat}** ({fmt_pkr(top_amt)}) hai — 15% optimization se mahana **{fmt_pkr(save_15)}** bachat hogi.\n"
                f"2. **Runway Reserve:** Abhi runway **{runway} days** hai; safe buffer kam az kam **90 days** rakhein.\n"
                f"3. **Simulate First:** Koi bhi hiring ya bara kharcha karne se pehle mujh se profit/loss calculate karwa lein."
                if urdu else
                f"**Personalized Liquidity Advice** based on your data:\n"
                f"1. **Optimize Top Cost:** Your largest expense is **{top_cat}** ({fmt_pkr(top_amt)}). Trimming it by 15% saves **{fmt_pkr(save_15)}/month**.\n"
                f"2. **Target 90-Day Buffer:** Your current runway is **{runway} days**; aim for at least 90 days.\n"
                f"3. **Test Before Committing:** Simulate any hiring or big purchase here before committing."
            )

        return "How can I assist you with CashPulse today?"
