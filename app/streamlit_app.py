"""Customer churn prediction system. Run with: streamlit run app/streamlit_app.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from churn import config as C
from churn.data import ValidationError
from churn.predict import ChurnPredictor

BLUE, ORANGE, INK, MUTED = "#257DE0", "#F47230", "#191919", "#666666"
RISK_STYLE = {"Low": ("#E6F4EA", "#006C10"), "Medium": ("#FFF4DB", "#7A4F00"), "High": ("#FDE8E8", "#A32020")}
HELP = {
    "Tenure": "Months as a customer", "Usage Frequency": "How often the customer used the service in the last month",
    "Support Calls": "Calls to support in the last month", "Payment Delay": "Days the payment was late in the last month",
    "Total Spend": "Total amount the customer has spent", "Last Interaction": "Days since the customer last interacted",
}
LABELS = {"Tenure": "Tenure (months)", "Payment Delay": "Payment delay (days)", "Last Interaction": "Days since last interaction",
          "Usage Frequency": "Usage frequency", "Support Calls": "Support calls", "Total Spend": "Total spend",
          "Subscription Type": "Subscription", "Contract Length": "Contract"}
DEFAULTS = {"Age": 39, "Tenure": 32, "Usage Frequency": 16, "Support Calls": 3, "Payment Delay": 12, "Total Spend": 660, "Last Interaction": 14}
MAX_BATCH = 200_000

st.set_page_config(page_title="Customer churn prediction", page_icon=":material/person_alert:", layout="wide")
st.markdown("""<style>
.block-container {padding-top: 3.5rem; max-width: 1200px;}
.result {border-radius: 12px; padding: 20px 24px; margin-bottom: 12px;}
.result .label {font-size: 0.95rem; font-weight: 600;}
.result .value {font-size: 2.2rem; font-weight: 700; line-height: 1.25;}
.result .note {font-size: 0.95rem; color: #444;}
</style>""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading the model")
def get_predictor() -> ChurnPredictor:
    return ChurnPredictor()


def impact_chart(explanation: pd.DataFrame) -> go.Figure:
    top = explanation.head(7).iloc[::-1]
    names = [f"{LABELS.get(d, d)}: {v}" for d, v in zip(top["Detail"], top["Value"])]
    fig = go.Figure(go.Bar(
        x=top["Impact"], y=names, orientation="h", width=0.6,
        marker_color=[ORANGE if v > 0 else BLUE for v in top["Impact"]],
        hovertemplate="%{y}<br>Impact: %{x:+.2f}<extra></extra>"))
    fig.update_layout(height=330, margin=dict(l=0, r=10, t=10, b=0), plot_bgcolor="white", font=dict(color=INK, size=13),
                      xaxis=dict(title="Lowers risk  ←  impact  →  raises risk", gridcolor="#E7E7E7", zerolinecolor="#C2C2C2", title_font_color=MUTED))
    return fig


def predict_tab(predictor: ChurnPredictor) -> None:
    with st.form("customer"):
        st.subheader("Customer details")
        columns = st.columns(5)
        record = {}
        for i, (name, (low, high)) in enumerate(C.NUMERIC_RANGES.items()):
            record[name] = columns[i % 5].number_input(LABELS.get(name, name), low, high, DEFAULTS[name], help=HELP.get(name))
        for i, (name, options) in enumerate(C.CATEGORIES.items(), start=len(C.NUMERIC_RANGES)):
            record[name] = columns[i % 5].selectbox(LABELS.get(name, name), options)
        submitted = st.form_submit_button("Predict churn", type="primary")
    if submitted:
        st.session_state["record"] = record
    if "record" not in st.session_state:
        st.caption("Enter the customer's details and select Predict churn.")
        return

    customer = pd.DataFrame([st.session_state["record"]])
    result = predictor.predict(customer).iloc[0]
    explanation = predictor.explain(customer)
    level, probability = result["Risk Level"], result["Churn Probability"]
    background, color = RISK_STYLE[level]
    shown = ">99.9%" if probability > 0.999 else "<0.1%" if probability < 0.001 else f"{probability:.1%}"
    verdict = "Likely to churn" if result["Prediction"] == "Churn" else "Not likely to churn"

    left, right = st.columns([2, 3], gap="large")
    with left:
        st.markdown(f"""<div class="result" style="background:{background}">
            <div class="label" style="color:{color}">{level} risk</div><div class="value" style="color:{color}">{verdict}</div>
            <div class="note">Churn score {shown}. The model predicts churn from {predictor.threshold:.1%} upwards.</div></div>""",
                    unsafe_allow_html=True)
        st.progress(float(probability))
        if level == "Medium":
            st.info(f"This prediction is less certain. Among customers the model had not seen, about {predictor.churn_rate_by_risk['Medium']:.0%} of customers "
                    f"scored between {predictor.threshold:.0%} and {C.HIGH_RISK:.0%} actually churned.")
        actions = predictor.suggest(explanation)
        if actions and level != "Low":
            st.markdown("**Suggested actions**\n\n" + "\n".join(f"- {a}" for a in actions))
        elif level == "Low":
            st.markdown("No retention action needed right now.")
    with right:
        st.markdown("**What drives this prediction**")
        st.plotly_chart(impact_chart(explanation), width="stretch", config={"displayModeBar": False})
        st.caption("Orange raises the predicted risk and blue lowers it. These are patterns the model learned, not proven causes.")


def batch_tab(predictor: ChurnPredictor) -> None:
    st.subheader("Score many customers at once")
    st.write(f"Upload a CSV with the ten customer details for up to {MAX_BATCH:,} customers. Other columns, such as CustomerID, are kept but not used.")
    template = pd.DataFrame([DEFAULTS | {"Gender": "Female", "Subscription Type": "Standard", "Contract Length": "Annual"}])[C.FEATURES]
    st.download_button("Download a template", template.to_csv(index=False), "churn_template.csv", "text/csv")
    upload = st.file_uploader("Customer CSV", type="csv")
    if upload is None:
        return
    try:
        customers = pd.read_csv(upload)
        if len(customers) > MAX_BATCH:
            st.error(f"The file has {len(customers):,} rows. The limit is {MAX_BATCH:,}; please split it.")
            return
        scored = predictor.predict(customers)
    except ValidationError as error:
        st.error(f"This file can't be scored. {error}")
        return
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError):
        st.error("This file can't be read as a CSV. Please check the format and try again.")
        return

    churners = int((scored["Prediction"] == "Churn").sum())
    a, b, c = st.columns(3)
    a.metric("Customers", f"{len(scored):,}")
    b.metric("Predicted to churn", f"{churners:,}")
    c.metric("Predicted churn rate", f"{churners / len(scored):.1%}")
    output = pd.concat([scored, customers.drop(columns=scored.columns, errors="ignore")], axis=1)
    output = output.sort_values("Churn Probability", ascending=False)
    st.dataframe(output.head(1000), width="stretch", hide_index=True,
                 column_config={"Churn Probability": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1)})
    if len(output) > 1000:
        st.caption("Showing the 1,000 highest-risk customers. The download has all of them.")
    st.download_button("Download results", output.to_csv(index=False), "churn_predictions.csv", "text/csv", type="primary")


def main() -> None:
    st.title("Customer churn prediction")
    try:
        predictor = get_predictor()
    except FileNotFoundError as error:
        st.error(str(error))
        st.stop()
    one, many = st.tabs(["Predict one customer", "Score a file"])
    with one:
        predict_tab(predictor)
    with many:
        batch_tab(predictor)


main()
