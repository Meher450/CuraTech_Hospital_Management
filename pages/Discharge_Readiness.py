import streamlit as st
import pandas as pd
from datetime import datetime

# ---------------------------
# ReadinessScorer (same logic)
# ---------------------------
class ReadinessScorer:
    def __init__(self):
        self.weights = {
            'clinical_stability': 0.30,
            'functional_status': 0.20,
            'medication_management': 0.15,
            'social_support': 0.15,
            'education_understanding': 0.10,
            'followup_care': 0.10
        }
        self.thresholds = {'high': 75, 'medium': 50}

    def calculate_score(self, a):
        clinical = self._score_clinical(a)
        functional = self._score_functional(a)
        medication = self._score_medication(a)
        social = self._score_social(a)
        education = self._score_education(a)
        followup = self._score_followup(a)

        total = (
            clinical * self.weights['clinical_stability'] +
            functional * self.weights['functional_status'] +
            medication * self.weights['medication_management'] +
            social * self.weights['social_support'] +
            education * self.weights['education_understanding'] +
            followup * self.weights['followup_care']
        )

        if total >= self.thresholds['high']:
            category, priority = "High Readiness", "Low"
        elif total >= self.thresholds['medium']:
            category, priority = "Medium Readiness", "Medium"
        else:
            category, priority = "Low Readiness", "High"

        return {
            'total_score': round(total, 1),
            'category': category,
            'priority': priority,
            'domains': {
                'clinical_stability': round(clinical, 1),
                'functional_status': round(functional, 1),
                'medication_management': round(medication, 1),
                'social_support': round(social, 1),
                'education_understanding': round(education, 1),
                'followup_care': round(followup, 1)
            }
        }

    def _score_clinical(self, a):
        score = 100
        score -= a['pain_level'] * 8
        if not a['symptoms_controlled']: score -= 25
        if a['infection_present']: score -= 30
        if a['vitals_unstable']: score -= 20
        score -= (a['mortality_penalty'] / 100) * 40
        score -= min(a['complications'] * 15, 30)
        return max(0, min(100, score))

    def _score_functional(self, a):
        mobility = a['mobility_level']
        adl = a['adl_independence']
        score = ((mobility - 1) / 3 * 50) + ((adl - 1) / 3 * 50)
        if a['fall_risk']: score -= 20
        if a['equipment_needed']: score -= 15
        nh = a['nursing_hours_per_day']
        if nh > 20: score -= 40
        elif nh > 15: score -= 25
        elif nh > 10: score -= 15
        if a['bed_type'] == 'ICU': score -= 20
        elif a['bed_type'] == 'Step-down': score -= 10
        return max(0, min(100, score))

    def _score_medication(self, a):
        score = ((a['med_understanding'] - 1) / 3 * 60) + ((a['med_confidence'] - 1) / 4 * 40)
        if a['complex_regimen']: score -= 15
        return max(0, min(100, score))

    def _score_social(self, a):
        score = 100
        if not a['caregiver_available']: score -= 40
        if not a['home_safe']: score -= 25
        if not a['transportation']: score -= 20
        if a['financial_concerns']: score -= 15
        return max(0, min(100, score))

    def _score_education(self, a):
        score = (a['instruction_understanding'] - 1) / 3 * 60
        if a['knows_warning_signs']: score += 20
        if a['questions_answered']: score += 20
        return max(0, min(100, score))

    def _score_followup(self, a):
        score = 100
        if not a['appointments_scheduled']: score -= 30
        if not a['understands_followup']: score -= 20
        if not a['home_services_arranged']: score -= 25
        if not a['emergency_plan']: score -= 25
        return max(0, min(100, score))

    def get_recommendations(self, scores, a):
        recs, d = [], scores['domains']
        if scores['priority'] == 'High':
            recs.append("🔴 HIGH PRIORITY: Delay discharge until critical issues resolved.")
        if d['clinical_stability'] < 60:
            recs.append("⚕️ Clinical: Review for medical stability.")
        if d['functional_status'] < 60:
            recs.append("🧑‍🦽 Functional: PT/OT evaluation for discharge readiness.")
        if d['medication_management'] < 60:
            recs.append("💊 Medication: Provide pharmacy education session.")
        if d['social_support'] < 60:
            recs.append("🏠 Social: Social work consult for discharge planning.")
        if d['education_understanding'] < 60:
            recs.append("📘 Education: Reinforce discharge teaching using teach-back.")
        if d['followup_care'] < 60:
            recs.append("📅 Follow-up: Ensure appointments & home services are confirmed.")
        if not recs:
            recs.append("✅ Patient ready for discharge with standard follow-up.")
        return recs

# ---------------------------
# Page config + CSS (centered + constrained width)
# ---------------------------
st.set_page_config(page_title="Patient Assessment Form", layout="centered")
st.markdown(
    """
    <style>
    /* Constrain central column width and add spacing */
    .block-container{max-width:760px; padding-top:2rem; padding-bottom:4rem;}
    /* Full-width submit button look */
    div.stButton > button { width:100%; height: 42px; font-size: 16px; }
    /* Slightly larger headings */
    .big-title {font-size:28px; font-weight:700;}
    </style>
    """,
    unsafe_allow_html=True
)

# ---------------------------
# App UI - single column form
# ---------------------------
st.markdown('<div class="big-title">🏥 Patient Assessment Form</div>', unsafe_allow_html=True)
st.write("Fill the form below. Inputs are presented line-by-line for clearer data entry.")

scorer = ReadinessScorer()

with st.form("assessment_form"):
    st.header("Clinical Stability")
    pain_level = st.slider("Pain level (0 = no pain, 10 = severe)", 0, 10, 4, key="pain_level")
    symptoms_controlled = st.checkbox("Symptoms controlled", True, key="symptoms_controlled")
    infection_present = st.checkbox("Infection present", False, key="infection_present")
    vitals_unstable = st.checkbox("Vitals unstable", False, key="vitals_unstable")
    mortality_penalty = st.number_input("Mortality risk (%)", min_value=0, max_value=100, value=35, step=1, key="mortality_penalty")
    complications = st.number_input("Number of complications", min_value=0, max_value=10, value=1, step=1, key="complications")
    bed_type = st.selectbox("Bed Type", ["ICU", "Step-down", "Medical-Surgical", "Telemetry"], index=2, key="bed_type")

    st.markdown("---")
    st.header("Functional Status")
    mobility_level = st.selectbox(
        "Mobility Level",
        [1, 2, 3, 4],
        format_func=lambda x: ["Bedbound", "Wheelchair", "Walker", "Independent"][x - 1],
        index=0,
        key="mobility_level"
    )
    adl_independence = st.selectbox(
        "ADL Independence",
        [1, 2, 3, 4],
        format_func=lambda x: ["Full Help", "Some Help", "Minimal Help", "Independent"][x - 1],
        index=0,
        key="adl_independence"
    )
    fall_risk = st.checkbox("High Fall Risk", False, key="fall_risk")
    equipment_needed = st.checkbox("Equipment Needed", True, key="equipment_needed")
    nursing_hours_per_day = st.slider("Nursing Hours/Day", 0, 24, 16, key="nursing_hours_per_day")

    st.markdown("---")
    st.header("Medication Management")
    med_understanding = st.slider("Medication Understanding (1 = poor, 4 = excellent)", 1, 4, 3, key="med_understanding")
    med_confidence = st.slider("Medication Confidence (1-5)", 1, 5, 4, key="med_confidence")
    complex_regimen = st.checkbox("Complex Regimen", False, key="complex_regimen")

    st.markdown("---")
    st.header("Social Support")
    caregiver_available = st.checkbox("Caregiver Available", True, key="caregiver_available")
    home_safe = st.checkbox("Home Safe", False, key="home_safe")
    transportation = st.checkbox("Transportation Available", True, key="transportation")
    financial_concerns = st.checkbox("Financial Concerns", True, key="financial_concerns")

    st.markdown("---")
    st.header("Education & Follow-up")
    instruction_understanding = st.slider("Instruction Understanding (1-4)", 1, 4, 2, key="instruction_understanding")
    knows_warning_signs = st.checkbox("Knows Warning Signs", True, key="knows_warning_signs")
    questions_answered = st.checkbox("Questions Answered", False, key="questions_answered")
    appointments_scheduled = st.checkbox("Appointments Scheduled", True, key="appointments_scheduled")
    understands_followup = st.checkbox("Understands Follow-up", False, key="understands_followup")
    home_services_arranged = st.checkbox("Home Services Arranged", False, key="home_services_arranged")
    emergency_plan = st.checkbox("Emergency Plan in Place", True, key="emergency_plan")

    submitted = st.form_submit_button("💡 Compute Readiness")

# ---------------------------
# Compute & Display
# ---------------------------
if submitted:
    a = {
        'pain_level': pain_level, 'symptoms_controlled': symptoms_controlled, 'infection_present': infection_present,
        'vitals_unstable': vitals_unstable, 'mortality_penalty': mortality_penalty, 'complications': complications,
        'mobility_level': mobility_level, 'adl_independence': adl_independence, 'fall_risk': fall_risk,
        'equipment_needed': equipment_needed, 'nursing_hours_per_day': nursing_hours_per_day, 'bed_type': bed_type,
        'med_understanding': med_understanding, 'med_confidence': med_confidence, 'complex_regimen': complex_regimen,
        'caregiver_available': caregiver_available, 'home_safe': home_safe, 'transportation': transportation,
        'financial_concerns': financial_concerns, 'instruction_understanding': instruction_understanding,
        'knows_warning_signs': knows_warning_signs, 'questions_answered': questions_answered,
        'appointments_scheduled': appointments_scheduled, 'understands_followup': understands_followup,
        'home_services_arranged': home_services_arranged, 'emergency_plan': emergency_plan
    }

    results = scorer.calculate_score(a)
    recs = scorer.get_recommendations(results, a)

    st.header("📊 Readiness Summary")
    st.metric("Total Score", f"{results['total_score']} / 100")
    st.metric("Category", results['category'])
    st.metric("Priority Level", results['priority'])

    st.subheader("Domain Breakdown")
    domain_df = pd.DataFrame(list(results['domains'].items()), columns=["Domain", "Score"])
    st.bar_chart(domain_df.set_index("Domain"))

    st.subheader("🩺 Recommendations")
    for rec in recs:
        st.write("-", rec)

    st.caption(f"Generated on {datetime.now().strftime('%Y-%m-%d %H:%M')}")
else:
    st.info("Fill the assessment form above and click **Compute Readiness**.")

