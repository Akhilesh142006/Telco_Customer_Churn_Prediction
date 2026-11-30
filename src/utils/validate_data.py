
import pandas as pd
from typing import Tuple, List


def validate_telco_data(df) -> Tuple[bool, List[str]]:
    """
    Validate the Telco Customer Churn dataset using pandas.

    Validates:
    - Required columns
    - Required non-null values
    - Business logic constraints
    - Numeric ranges
    - Statistical properties
    - Data consistency

    Missing TotalCharges values are allowed because customers
    with zero tenure may have blank TotalCharges.
    """

    print("🔍 Starting data validation...")

    failed_expectations = []
    total_checks = 0

    def check(name, condition):
        """Record each validation check."""
        nonlocal total_checks

        total_checks += 1

        if not condition:
            failed_expectations.append(name)

    # ==================================================
    # SCHEMA VALIDATION
    # ==================================================
    print("   📋 Validating schema and required columns...")

    required_columns = [
        "customerID",
        "gender",
        "Partner",
        "Dependents",
        "PhoneService",
        "InternetService",
        "Contract",
        "tenure",
        "MonthlyCharges",
        "TotalCharges",
        "Churn",
    ]

    for column in required_columns:
        check(
            f"column_exists_{column}",
            column in df.columns,
        )

    # Stop if required columns are missing
    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        print("❌ Missing required columns:", missing_columns)
        print("❌ Data validation FAILED")

        return False, failed_expectations

    # ==================================================
    # NULL VALIDATION
    # ==================================================
    check(
        "customerID_not_null",
        df["customerID"].notna().all(),
    )

    check(
        "tenure_not_null",
        df["tenure"].notna().all(),
    )

    check(
        "MonthlyCharges_not_null",
        df["MonthlyCharges"].notna().all(),
    )

    # ==================================================
    # BUSINESS LOGIC VALIDATION
    # ==================================================
    print("   💼 Validating business logic constraints...")

    check(
        "gender_valid_values",
        df["gender"].isin(["Male", "Female"]).all(),
    )

    for column in ["Partner", "Dependents", "PhoneService"]:
        check(
            f"{column}_valid_values",
            df[column].isin(["Yes", "No"]).all(),
        )

    check(
        "Contract_valid_values",
        df["Contract"].isin(
            ["Month-to-month", "One year", "Two year"]
        ).all(),
    )

    check(
        "InternetService_valid_values",
        df["InternetService"].isin(
            ["DSL", "Fiber optic", "No"]
        ).all(),
    )

    # ==================================================
    # NUMERIC VALIDATION
    # ==================================================
    print("   📊 Validating numeric ranges...")

    # Convert to numeric without modifying the original DataFrame
    tenure = pd.to_numeric(
        df["tenure"],
        errors="coerce",
    )

    monthly_charges = pd.to_numeric(
        df["MonthlyCharges"],
        errors="coerce",
    )

    total_charges = pd.to_numeric(
        df["TotalCharges"],
        errors="coerce",
    )

    # Tenure must be non-negative
    check(
        "tenure_non_negative",
        tenure.notna().all() and tenure.ge(0).all(),
    )

    # MonthlyCharges must be non-negative
    check(
        "MonthlyCharges_non_negative",
        monthly_charges.notna().all()
        and monthly_charges.ge(0).all(),
    )

    # TotalCharges:
    # Missing values are allowed, but present values
    # must be non-negative.
    valid_total_charges = total_charges.dropna()

    check(
        "TotalCharges_non_negative",
        valid_total_charges.ge(0).all(),
    )

    # ==================================================
    # STATISTICAL VALIDATION
    # ==================================================
    print("   📈 Validating statistical properties...")

    check(
        "tenure_range",
        tenure.between(0, 120).all(),
    )

    check(
        "MonthlyCharges_range",
        monthly_charges.between(0, 200).all(),
    )

    # ==================================================
    # DATA CONSISTENCY
    # ==================================================
    print("   🔗 Validating data consistency...")

    # Compare charges only when both values are available
    valid_charges = (
        total_charges.notna()
        & monthly_charges.notna()
    )

    if valid_charges.any():

        consistency = (
            total_charges[valid_charges]
            >= monthly_charges[valid_charges]
        )

        consistency_rate = consistency.mean()

    else:

        consistency_rate = 0.0

    # Preserve the original 95% consistency requirement
    check(
        "TotalCharges_vs_MonthlyCharges",
        consistency_rate >= 0.95,
    )

    # ==================================================
    # VALIDATION SUMMARY
    # ==================================================
    passed_checks = total_checks - len(failed_expectations)

    if not failed_expectations:

        print(
            f"✅ Data validation PASSED: "
            f"{passed_checks}/{total_checks} checks successful"
        )

    else:

        print(
            f"❌ Data validation FAILED: "
            f"{len(failed_expectations)} checks failed"
        )

        print(
            "Failed expectations:",
            failed_expectations,
        )

    return (
        len(failed_expectations) == 0,
        failed_expectations,
    )
