from src.config import AB_ALPHA, AB_MAX_BAD_APPROVAL_SHARE_INCREASE, AB_MAX_BAD_RECALL_DROP, AB_MIN_PER_GROUP


def default_policy():
    return {
        "alpha": AB_ALPHA,
        "min_per_group": AB_MIN_PER_GROUP,
        "max_bad_recall_drop": AB_MAX_BAD_RECALL_DROP,
        "max_bad_approval_share_increase": AB_MAX_BAD_APPROVAL_SHARE_INCREASE,
    }


def decide(report):
    policy = report["policy"]
    a, b = (report["groups"][group] for group in ("A", "B"))
    if report["state"] != "complete" or min(a["requests"], b["requests"]) < policy["min_per_group"]:
        return "inconclusive", ["insufficient_observations"]
    if any(group["roc_auc"] is None or group["bad_share_of_approvals"] is None for group in (a, b)):
        return "inconclusive", ["insufficient_class_or_approval_coverage"]

    reasons = []
    if report["technical_errors"]:
        reasons.append("technical_errors")
    if b["f1"] <= a["f1"]:
        reasons.append("f1_not_higher")
    if b["bad_recall"] < a["bad_recall"] - policy["max_bad_recall_drop"]:
        reasons.append("bad_recall_below_guardrail")
    if b["bad_share_of_approvals"] > a["bad_share_of_approvals"] + policy["max_bad_approval_share_increase"]:
        reasons.append("bad_share_of_approvals_above_guardrail")
    p_value = report["accuracy_test"]["p_value"]
    if reasons:
        if p_value is None or p_value >= policy["alpha"] or b["accuracy"] <= a["accuracy"]:
            reasons.append("accuracy_improvement_not_confirmed")
        return "retain", reasons
    if p_value is None or p_value >= policy["alpha"]:
        return "inconclusive", ["accuracy_improvement_not_confirmed"]
    if b["accuracy"] <= a["accuracy"]:
        return "retain", ["accuracy_significantly_lower"]
    return "promote", []
