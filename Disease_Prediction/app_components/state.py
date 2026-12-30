"""Session-state helpers for the Disease Prediction System Streamlit app.

All patient and clinical inputs initialize strictly to empty / ``None`` values.
No synthetic, random, or default medical measurements are ever pre-filled.
"""

from typing import Dict

import streamlit as st

from app_components.config import EXPECTED_FEATURE_NAMES

NAV_PAGES = [
    "Home / Introduction",
    "Patient Information",
    "Disease Assessment",
    "Results Dashboard",
]


def _empty_disease_dict(disease_key: str) -> Dict[str, None]:
    return {name: None for name in EXPECTED_FEATURE_NAMES[disease_key]}


def init_session_state() -> None:
    """Initialize canonical session state dictionaries without default medical values."""
    if "active_page" not in st.session_state:
        st.session_state["active_page"] = NAV_PAGES[0]

    if "patient_info" not in st.session_state:
        st.session_state["patient_info"] = {
            "patient_ref": "",
            "age": None,
            "sex": None,
        }

    if "heart_inputs" not in st.session_state:
        st.session_state["heart_inputs"] = _empty_disease_dict("heart_disease")

    if "diabetes_inputs" not in st.session_state:
        st.session_state["diabetes_inputs"] = _empty_disease_dict("diabetes")

    if "breast_cancer_inputs" not in st.session_state:
        st.session_state["breast_cancer_inputs"] = _empty_disease_dict("breast_cancer")

    if "allow_imputation" not in st.session_state:
        st.session_state["allow_imputation"] = {
            "heart_disease": False,
            "diabetes": False,
            "breast_cancer": False,
        }

    if "latest_result" not in st.session_state:
        st.session_state["latest_result"] = None

    if "form_reset_counter" not in st.session_state:
        st.session_state["form_reset_counter"] = 0

    if "drawer_open" not in st.session_state:
        st.session_state["drawer_open"] = False


def clear_all_inputs() -> None:
    """Clear all entered patient info, clinical inputs, and assessment results."""
    st.session_state["patient_info"] = {
        "patient_ref": "",
        "age": None,
        "sex": None,
    }
    st.session_state["heart_inputs"] = _empty_disease_dict("heart_disease")
    st.session_state["diabetes_inputs"] = _empty_disease_dict("diabetes")
    st.session_state["breast_cancer_inputs"] = _empty_disease_dict("breast_cancer")
    st.session_state["allow_imputation"] = {
        "heart_disease": False,
        "diabetes": False,
        "breast_cancer": False,
    }
    st.session_state["latest_result"] = None
    st.session_state["form_reset_counter"] += 1


def navigate_to(page_name: str) -> None:
    """Set the active page and close the overlay navigation drawer."""
    if page_name in NAV_PAGES:
        st.session_state["active_page"] = page_name
        st.session_state["drawer_open"] = False


def toggle_drawer() -> None:
    """Toggle the touch/click overlay navigation drawer."""
    st.session_state["drawer_open"] = not bool(st.session_state.get("drawer_open", False))
