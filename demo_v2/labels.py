"""Human words for every field. No jargon reaches the page."""

from __future__ import annotations

from typing import Any

DATASETS: dict[str, dict[str, Any]] = {
    "heloc": {"title": "Credit line", "yes": "APPROVED", "no": "REJECTED",
              "ask": "Get me approved", "featured": 84},
    "german": {"title": "Bank loan", "yes": "APPROVED", "no": "REJECTED",
               "ask": "Get me approved", "featured": 42},
    "adult": {"title": "Salary > $50K", "yes": "> $50K", "no": "≤ $50K",
              "ask": "Get me over $50K", "featured": 1},
    "diabetes": {"title": "Diabetes risk", "yes": "LOW RISK", "no": "HIGH RISK",
                 "ask": "Lower my risk", "featured": None},
}

LABELS: dict[str, dict[str, dict[str, Any]]] = {
    "heloc": {
        "ExternalRiskEstimate": {"label": "Credit score", "short": "Credit score", "lock": "computed by bureau"},
        "MSinceOldestTradeOpen": {"label": "Oldest account age", "short": "Oldest acct", "unit": " mo", "max": 400},
        "AverageMInFile": {"label": "Average account age", "short": "Avg acct age", "unit": " mo",
                           "lock": "computed", "max": 250},
        "NumSatisfactoryTrades": {"label": "Accounts in good standing", "short": "Good accts"},
        "PercentTradesNeverDelq": {"label": "Accounts never late", "short": "Never late %", "unit": "%"},
        "MaxDelqEver": {"label": "Worst late payment ever", "short": "Worst late", "lock": "the past"},
        "NumTotalTrades": {"label": "Total accounts", "short": "Total accts"},
        "NumTradesOpeninLast12M": {"label": "New accounts (12 mo)", "short": "New accts"},
        "NumInqLast6M": {"label": "Credit checks (6 mo)", "short": "Credit checks", "max": 25},
        "NetFractionRevolvingBurden": {"label": "Card limit used", "short": "Card use %", "unit": "%", "max": 150},
        "NumRevolvingTradesWBalance": {"label": "Cards carrying a balance", "short": "Cards w/ bal"},
        "PercentTradesWBalance": {"label": "Accounts with a balance", "short": "% w/ balance", "unit": "%",
                                  "lock": "computed"},
    },
    "german": {
        "age": {"label": "Age", "unit": " yrs", "lock": "time"},
        "sex": {"label": "Sex", "lock": "protected"},
        "num_dependents": {"label": "Dependents", "short": "Dependents", "lock": "family"},
        "credit_history": {"label": "Credit history", "short": "History", "lock": "the past"},
        "existing_credits": {"label": "Loans at this bank", "short": "Bank loans"},
        "employment_since": {"label": "Time in current job", "short": "Job tenure"},
        "job": {"label": "Job level", "short": "Job level"},
        "savings_status": {"label": "Savings", "short": "Savings"},
        "checking_status": {"label": "Checking balance", "short": "Checking"},
        "property_magnitude": {"label": "Biggest asset", "short": "Asset"},
        "housing": {"label": "Housing", "short": "Housing"},
        "purpose": {"label": "Loan purpose", "short": "Purpose"},
        "credit_amount": {"label": "Loan amount", "short": "Amount", "unit": " DM", "step": 50},
        "duration": {"label": "Loan length", "short": "Length", "unit": " mo"},
        "installment_rate": {"label": "Instalment burden (1-4)", "short": "Burden"},
    },
    "adult": {
        "age": {"label": "Age", "unit": " yrs", "lock": "time"},
        "education": {"label": "Education", "short": "Education"},
        "occupation": {"label": "Job", "short": "Job"},
        "hours_per_week": {"label": "Hours per week", "short": "Hours", "unit": " h"},
        "marital_status": {"label": "Marital status", "short": "Marital"},
        "gender": {"label": "Gender", "lock": "protected"},
        "workclass": {"label": "Employer type", "short": "Employer"},
        "capital_gain": {"label": "Investment income", "short": "Inv. income", "prefix": "$", "step": 100},
        "capital_loss": {"label": "Investment losses", "short": "Inv. losses", "prefix": "$", "step": 10},
    },
    "diabetes": {
        "Pregnancies": {"label": "Pregnancies", "lock": "history"},
        "Glucose": {"label": "Blood sugar", "short": "Blood sugar", "unit": " mg/dl"},
        "BloodPressure": {"label": "Blood pressure", "short": "Blood press.", "unit": " mmHg"},
        "SkinThickness": {"label": "Skin-fold", "short": "Skin-fold", "unit": " mm", "lock": "body measure"},
        "Insulin": {"label": "Insulin", "lock": "body response", "max": 500},
        "BMI": {"label": "BMI", "step": 0.1},
        "DiabetesPedigreeFunction": {"label": "Family history", "short": "Family hist.", "lock": "genes", "step": 0.01},
        "Age": {"label": "Age", "unit": " yrs", "lock": "time"},
    },
}

_LEVEL_WORDS = {
    "DM": "DM", "none_or_unknown": "none", "no_account": "no account",
    "below_0_DM": "overdrawn", "below_100_DM": "< 100 DM", "100_to_500_DM": "100-500 DM",
    "500_to_1000_DM": "500-1000 DM", "above_1000_DM": "> 1000 DM",
    "0_to_200_DM": "0-200 DM", "above_200_DM": "> 200 DM",
    "below_1_year": "< 1 yr", "1_to_4_years": "1-4 yrs", "4_to_7_years": "4-7 yrs",
    "above_7_years": "7+ yrs", "unemployed_unskilled_nonresident": "unskilled (non-res.)",
    "unskilled_resident": "unskilled", "skilled_employee": "skilled",
    "management_self_employed": "management",
    "critical_other_credits": "critical", "delay_in_past": "late before",
    "existing_paid_duly": "paying on time", "all_paid_this_bank": "all paid here",
    "no_credits_all_paid": "clean",
}


def level_label(s: str) -> str:
    if s in _LEVEL_WORDS:
        return _LEVEL_WORDS[s]
    return s.replace("_", " ").replace("-", " ").strip()


def label_for(ds: str, name: str) -> dict[str, Any]:
    return LABELS.get(ds, {}).get(name, {"label": name})
