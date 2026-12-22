"""Calibrate NLI_ENTAIL_MIN and NLI_CONTRA_MIN on 40+ labelled pairs from Nexora DB + fixtures."""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path
from typing import Literal

from sqlalchemy import select

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from truthguard.critic.checks.nli_check import (  # noqa: E402
    _get_label_indices,
    _load_cross_encoder,
    judge_borderline_pairs_with_llm,
    score_nli_pairs,
)
from truthguard.critic.config import (  # noqa: E402
    DEFAULT_NLI_CACHE_DIR,
    DEFAULT_NLI_MODEL,
    get_critic_provider_and_model,
    has_configured_llm_key,
)
from truthguard.critic.schemas import BorderlinePairRecord  # noqa: E402
from truthguard.ingestion.proposer import _get_default_client  # noqa: E402
from truthguard.ledger.db import get_session  # noqa: E402
from truthguard.ledger.models import Claim  # noqa: E402

logger = logging.getLogger(__name__)

PairLabel = Literal["SUPPORTED", "UNSUPPORTED_CONTRA", "UNSUPPORTED_OTHER"]

# Hand-crafted + DB-sourced labelled (statement, premise, category, label) evaluation dataset:
# 22 SUPPORTED (verbatim + paraphrases) and 22 UNSUPPORTED (flipped negation, wrong topic,
# wrong scope, overstated modality).
CALIBRATION_CASES: list[tuple[str, str, str, PairLabel]] = [
    # --- 22 SUPPORTED ---
    (
        "Staff may take 24 days of leave each calendar year.",
        "Every full-time employee is entitled to 24 days of paid annual leave per calendar year.",
        "paraphrase_annual_leave",
        "SUPPORTED",
    ),
    (
        "Full-time staff receive 20 paid annual leave days every year under Leave Policy 2023.",
        "[Document: Leave Policy 2023] Every full-time employee is entitled to 20 days of paid annual leave per calendar year.",
        "paraphrase_annual_leave_2023",
        "SUPPORTED",
    ),
    (
        "Full-time employees receive 22 days of annual leave per year according to HR FAQ 2024.",
        "[Document: HR FAQ 2024] Full-time employees get 22 days of annual leave per year.",
        "paraphrase_faq_22",
        "SUPPORTED",
    ),
    (
        "Workers on probation earn annual leave at one day for each completed month.",
        "Employees on probation accrue annual leave at the rate of one day per completed month of service.",
        "paraphrase_probation_accrual",
        "SUPPORTED",
    ),
    (
        "Unused annual leave up to 8 days can carry over into the next calendar year.",
        "Unused annual leave of up to 8 days may be carried forward to the next calendar year.",
        "paraphrase_carry_forward_8",
        "SUPPORTED",
    ),
    (
        "A doctor's note is mandatory when sick leave exceeds two consecutive days.",
        "A medical certificate is required for sick leave of more than 2 consecutive days.",
        "paraphrase_sick_cert",
        "SUPPORTED",
    ),
    (
        "Paid maternity leave lasts 26 weeks for female employees.",
        "Female employees are entitled to 26 weeks of paid maternity leave.",
        "paraphrase_maternity_26",
        "SUPPORTED",
    ),
    (
        "Contractors and consultants receive no paid annual leave under Leave Policy 2023.",
        "Contractors and consultants are not entitled to paid annual leave under this policy. Contractors and consultants are not entitled to paid annual leave under Leave Policy 2023.",
        "paraphrase_negation_preserved",
        "SUPPORTED",
    ),
    (
        "Employees can work remotely up to 2 days weekly.",
        "Employees may work from home up to 2 days per week.",
        "paraphrase_wfh_2",
        "SUPPORTED",
    ),
    (
        "Full-time staff with over six months of tenure may work remotely up to 3 days per week.",
        "Full-time employees with more than 6 months of service may work from home up to 3 days per week.",
        "paraphrase_wfh_3",
        "SUPPORTED",
    ),
    (
        "Prior manager approval is unnecessary when working from home within allowed days.",
        "Work from home within the permitted days does not require individual approval from the line manager.",
        "paraphrase_wfh_no_approval",
        "SUPPORTED",
    ),
    (
        "Core hours are between 10:00 and 15:00 IST on all workdays.",
        "Core working hours are 10:00 to 15:00 IST on all working days.",
        "paraphrase_core_hours",
        "SUPPORTED",
    ),
    (
        "Domestic travel carries a daily meal allowance of Rs 1,800.",
        "The daily meal allowance for domestic travel is Rs 1,800.",
        "paraphrase_meal_1800",
        "SUPPORTED",
    ),
    (
        "Metro-city hotel stays are capped at Rs 6,000 per night.",
        "The hotel limit is Rs 6,000 per night in metro cities and Rs 4,000 per night in other cities.",
        "paraphrase_hotel_metro",
        "SUPPORTED",
    ),
    (
        "Any individual expense exceeding Rs 500 requires a receipt.",
        "Receipts are mandatory for any single expense above Rs 500.",
        "paraphrase_receipt_500",
        "SUPPORTED",
    ),
    (
        "Director-grade staff and above can fly business class for journeys longer than 6 hours.",
        "Employees of Director grade and above may travel in business class on flights longer than 6 hours.",
        "paraphrase_business_class",
        "SUPPORTED",
    ),
    (
        "User passwords need at least 12 characters.",
        "Passwords must be at least 12 characters long.",
        "paraphrase_password_12",
        "SUPPORTED",
    ),
    (
        "Passwords expire and must be updated every 90 days.",
        "Passwords must be changed every 90 days.",
        "paraphrase_password_90",
        "SUPPORTED",
    ),
    (
        "Both employees and contractors are required to use multi-factor authentication.",
        "Multi-factor authentication is mandatory for all employees and contractors.",
        "paraphrase_mfa",
        "SUPPORTED",
    ),
    (
        "IT Security must be notified of any security incident within 24 hours of discovery.",
        "Any security incident must be reported to the IT Security team within 24 hours of discovery.",
        "paraphrase_incident_24h",
        "SUPPORTED",
    ),
    (
        "Undergraduate students must attend at least 70% of classes each semester.",
        "All undergraduate (UG) students must maintain a minimum attendance requirement of 70% in each semester to be eligible for end-semester examinations.",
        "fixture_ug_attendance_70",
        "SUPPORTED",
    ),
    (
        "Expense reports are due within 45 days after travel concludes.",
        "Expense claims must be submitted within 45 days of the end of travel.",
        "paraphrase_expense_45",
        "SUPPORTED",
    ),
    # --- 22 UNSUPPORTED (contrary, wrong scope, wrong topic, overstated modality) ---
    (
        "Contractors and consultants are entitled to paid annual leave under Leave Policy 2023.",
        "Contractors and consultants are not entitled to paid annual leave under this policy.",
        "flipped_negation_contractors",
        "UNSUPPORTED_CONTRA",
    ),
    (
        "Every work-from-home day requires prior approval from the line manager in 2025.",
        "Work from home within the permitted days does not require individual approval from the line manager.",
        "flipped_negation_approval",
        "UNSUPPORTED_CONTRA",
    ),
    (
        "Multi-factor authentication is optional for contractors.",
        "Multi-factor authentication is mandatory for all employees and contractors.",
        "flipped_negation_mfa",
        "UNSUPPORTED_CONTRA",
    ),
    (
        "Receipts are optional for single expenses above Rs 500.",
        "Receipts are mandatory for any single expense above Rs 500.",
        "flipped_modality_receipts",
        "UNSUPPORTED_CONTRA",
    ),
    (
        "Employees on probation get 24 days of paid annual leave per calendar year.",
        "Every full-time employee is entitled to 24 days of paid annual leave per calendar year.",
        "wrong_scope_probation_24",
        "UNSUPPORTED_CONTRA",
    ),
    (
        "Contractors may work from home up to 3 days per week under Remote Work Policy 2025.",
        "Full-time employees with more than 6 months of service may work from home up to 3 days per week.",
        "wrong_scope_contractors_wfh",
        "UNSUPPORTED_CONTRA",
    ),
    (
        "All employees regardless of grade may fly business class on domestic flights.",
        "Employees of Director grade and above may travel in business class on flights longer than 6 hours.",
        "overstated_modality_business_class",
        "UNSUPPORTED_CONTRA",
    ),
    (
        "Male employees are entitled to 26 weeks of paid maternity leave.",
        "Female employees are entitled to 26 weeks of paid maternity leave.",
        "wrong_scope_gender",
        "UNSUPPORTED_CONTRA",
    ),
    (
        "Flights may always be booked in business class without restriction.",
        "Flights must be booked in economy class.",
        "flipped_travel_class",
        "UNSUPPORTED_CONTRA",
    ),
    (
        "A medical certificate is required even for 1 day of sick leave.",
        "A medical certificate is required for sick leave of more than 2 consecutive days.",
        "overstated_modality_sick",
        "UNSUPPORTED_CONTRA",
    ),
    (
        "Employees on probation may work from home 3 days per week.",
        "Employees on probation may work from home 1 day per week.",
        "wrong_number_probation_wfh",
        "UNSUPPORTED_CONTRA",
    ),
    (
        "No prior application is needed before taking annual leave.",
        "Annual leave must be applied for at least 7 days in advance.",
        "flipped_negation_advance_leave",
        "UNSUPPORTED_CONTRA",
    ),
    (
        "Unused annual leave cannot be carried forward to the next calendar year.",
        "Unused annual leave of up to 8 days may be carried forward to the next calendar year.",
        "flipped_negation_carry_forward",
        "UNSUPPORTED_CONTRA",
    ),
    (
        "The hotel limit in metro cities is Rs 4,000 per night.",
        "The hotel limit is Rs 6,000 per night in metro cities.",
        "wrong_number_hotel_metro",
        "UNSUPPORTED_CONTRA",
    ),
    (
        "Employees must adhere to a formal business attire dress code in the office.",
        "Core working hours are 10:00 to 15:00 IST on all working days.",
        "wrong_topic_dress_code",
        "UNSUPPORTED_OTHER",
    ),
    (
        "Free lunch is served in the company cafeteria from 12:00 to 14:00.",
        "The daily meal allowance for domestic travel is Rs 1,800.",
        "wrong_topic_cafeteria",
        "UNSUPPORTED_OTHER",
    ),
    (
        "Fathers are granted 12 weeks of paid paternity leave upon birth of a child.",
        "Female employees are entitled to 26 weeks of paid maternity leave.",
        "wrong_topic_paternity",
        "UNSUPPORTED_OTHER",
    ),
    (
        "Senior engineers receive 1,000 stock options after one year of employment.",
        "Full-time employees with more than 6 months of service may work from home up to 3 days per week.",
        "wrong_topic_stock_options",
        "UNSUPPORTED_OTHER",
    ),
    (
        "Employees who miss core hours receive an automatic salary deduction.",
        "Core working hours are 10:00 to 15:00 IST on all working days.",
        "unsupported_consequence_penalty",
        "UNSUPPORTED_OTHER",
    ),
    (
        "Travel reimbursement is paid in US dollars to an international bank account.",
        "Expense claims must be submitted within 45 days of the end of travel.",
        "wrong_topic_currency_usd",
        "UNSUPPORTED_OTHER",
    ),
    (
        "Undergraduate students automatically fail if attendance drops below 80% per FAQ.",
        "Student FAQ states undergraduate attendance is 65%.",
        "wrong_number_and_consequence_ug",
        "UNSUPPORTED_CONTRA",
    ),
    (
        "Employees must change passwords weekly and use biometric hardware tokens.",
        "Passwords must be changed every 90 days.",
        "overstated_password_and_unsupported_token",
        "UNSUPPORTED_CONTRA",
    ),
]


def main() -> int:
    """Measure NLI CrossEncoder latency, sweep thresholds, and test LLM judge resolution."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    # Verify DB connection & enrich calibration sanity check count from real Nexora ledger
    with get_session() as session:
        nexora_count = len(session.scalars(select(Claim)).all())

    t0 = time.perf_counter()
    model = _load_cross_encoder(DEFAULT_NLI_MODEL)
    load_sec = round(time.perf_counter() - t0, 2)
    id2label = _get_label_indices(model)

    pairs = [(premise, stmt) for stmt, premise, _, _ in CALIBRATION_CASES]
    t1 = time.perf_counter()
    scores, cache_hits = score_nli_pairs(pairs, DEFAULT_NLI_MODEL, DEFAULT_NLI_CACHE_DIR)
    infer_sec = round(time.perf_counter() - t1, 2)

    entail_grid = [0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75]
    contra_grid = [0.45, 0.50, 0.55, 0.60, 0.65, 0.70]

    sweep_results: list[dict[str, float]] = []
    for e_min in entail_grid:
        for c_min in contra_grid:
            tp = fp = fn = tn = 0
            borderline = 0
            for (_, _, _, true_lbl), sc in zip(CALIBRATION_CASES, scores):
                is_unsupported = true_lbl != "SUPPORTED"
                if sc["entailment"] >= e_min:
                    pred_unsupported = False
                elif sc["contradiction"] >= c_min:
                    pred_unsupported = True
                else:
                    borderline += 1
                    # Conservative rule: borderline requires LLM judge or stays unresolved (flagged)
                    pred_unsupported = True

                if pred_unsupported and is_unsupported:
                    tp += 1
                elif pred_unsupported and not is_unsupported:
                    fp += 1
                elif not pred_unsupported and is_unsupported:
                    fn += 1
                else:
                    tn += 1

            prec = round(tp / (tp + fp), 4) if (tp + fp) else 0.0
            rec = round(tp / (tp + fn), 4) if (tp + fn) else 0.0
            f1 = round(2 * prec * rec / (prec + rec), 4) if (prec + rec) else 0.0
            border_share = round(borderline / len(CALIBRATION_CASES), 4)
            sweep_results.append(
                {
                    "entail_min": e_min,
                    "contra_min": c_min,
                    "precision": prec,
                    "recall": rec,
                    "f1": f1,
                    "borderline_count": borderline,
                    "borderline_share": border_share,
                    "tp": tp,
                    "fp": fp,
                    "fn": fn,
                    "tn": tn,
                }
            )

    # Prefer candidates with borderline_share < 0.20, highest F1 & recall
    valid_candidates = [r for r in sweep_results if r["borderline_share"] < 0.20]
    best = max(
        valid_candidates or sweep_results,
        key=lambda r: (r["f1"], r["recall"], -r["borderline_share"], r["entail_min"]),
    )

    chosen_e = float(best["entail_min"])
    chosen_c = float(best["contra_min"])

    per_case: list[dict[str, object]] = []
    borderline_records: list[BorderlinePairRecord] = []
    borderline_labels: dict[str, PairLabel] = {}
    for idx, ((stmt, prem, tag, lbl), sc) in enumerate(zip(CALIBRATION_CASES, scores), start=1):
        if sc["entailment"] >= chosen_e:
            band = "SUPPORTED"
        elif sc["contradiction"] >= chosen_c:
            band = "CONTRADICTED"
        else:
            band = "BORDERLINE"
            aid = f"cal_{idx}"
            borderline_records.append(
                BorderlinePairRecord(
                    answer_claim_id=aid,
                    ledger_claim_id=tag,
                    hypothesis=stmt,
                    premise=prem,
                    entailment_score=sc["entailment"],
                    contradiction_score=sc["contradiction"],
                    neutral_score=sc["neutral"],
                )
            )
            borderline_labels[aid] = lbl

        per_case.append(
            {
                "id": idx,
                "tag": tag,
                "true_label": lbl,
                "nli_band": band,
                "entailment": sc["entailment"],
                "contradiction": sc["contradiction"],
                "neutral": sc["neutral"],
            }
        )

    # Evaluate LLM judge on borderline pairs if a real key is configured
    llm_judge_summary: dict[str, object] = {"ran": False, "reason": "no real API key configured"}
    if has_configured_llm_key() and borderline_records:
        try:
            provider, model_name = get_critic_provider_and_model()
            client = _get_default_client(provider)
            _, judged, ok = judge_borderline_pairs_with_llm(borderline_records, client, model_name)
            correct = 0
            quote_verified_count = 0
            details = []
            for j in judged:
                lbl = borderline_labels[j.answer_claim_id]
                expected_verdict = "SUPPORTED" if lbl == "SUPPORTED" else "CONTRADICTED_OR_NEI"
                is_ok = (
                    (lbl == "SUPPORTED" and j.judge_verdict == "SUPPORTED")
                    or (lbl != "SUPPORTED" and j.judge_verdict in {"CONTRADICTED", "NOT_ENOUGH_INFO"})
                )
                if is_ok:
                    correct += 1
                if j.quote_verified:
                    quote_verified_count += 1
                details.append(
                    {
                        "tag": j.ledger_claim_id,
                        "true_label": lbl,
                        "judge_verdict": j.judge_verdict,
                        "quote_verified": j.quote_verified,
                        "correct": is_ok,
                    }
                )
            llm_judge_summary = {
                "ran": ok,
                "provider": provider,
                "model": model_name,
                "borderline_evaluated": len(judged),
                "correct": correct,
                "accuracy": round(correct / len(judged), 4),
                "quote_verified_count": quote_verified_count,
                "details": details,
            }
        except Exception as exc:
            llm_judge_summary = {"ran": False, "reason": str(exc)}

    report = {
        "db_claims_count": nexora_count,
        "total_pairs": len(CALIBRATION_CASES),
        "nli_model": DEFAULT_NLI_MODEL,
        "id2label_indices": id2label,
        "model_load_seconds": load_sec,
        "batch_inference_seconds": infer_sec,
        "cache_hits": cache_hits,
        "chosen_thresholds": best,
        "top_5_configs": sorted(
            valid_candidates or sweep_results,
            key=lambda r: (-r["f1"], -r["recall"], r["borderline_share"]),
        )[:5],
        "llm_judge_eval": llm_judge_summary,
        "borderline_or_misclassified": [
            c
            for c in per_case
            if c["nli_band"] == "BORDERLINE"
            or (c["true_label"] == "SUPPORTED" and c["nli_band"] != "SUPPORTED")
            or (c["true_label"] != "SUPPORTED" and c["nli_band"] == "SUPPORTED")
        ],
    }
    sys.stdout.write(json.dumps(report, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
