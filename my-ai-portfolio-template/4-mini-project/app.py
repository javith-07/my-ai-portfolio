import os
import json
import re
from collections import Counter

import pandas as pd
import plotly.express as px
import streamlit as st
from groq import Groq

# ---------------------------------------------------------
# Page configuration
# ---------------------------------------------------------
st.set_page_config(
    page_title="AI Job Posting Skill Extractor",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("🧠 AI Job Posting Skill Extractor")
st.caption("Extract, normalise, analyse, and export job-market skills using Groq AI.")

# ---------------------------------------------------------
# Skill normalisation
# ---------------------------------------------------------
ALIASES = {
    "js": "JavaScript",
    "javascript": "JavaScript",
    "ts": "TypeScript",
    "typescript": "TypeScript",
    "py": "Python",
    "python 3": "Python",
    "ml": "Machine Learning",
    "machine-learning": "Machine Learning",
    "ai": "Artificial Intelligence",
    "artificial intelligence": "Artificial Intelligence",
    "dl": "Deep Learning",
    "nlp": "Natural Language Processing",
    "natural language processing": "Natural Language Processing",
    "react.js": "React",
    "reactjs": "React",
    "node.js": "Node.js",
    "nodejs": "Node.js",
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "mongo": "MongoDB",
    "mongodb": "MongoDB",
    "aws": "Amazon Web Services",
    "amazon web services": "Amazon Web Services",
    "gcp": "Google Cloud Platform",
    "google cloud": "Google Cloud Platform",
    "ms azure": "Microsoft Azure",
    "azure": "Microsoft Azure",
    "k8s": "Kubernetes",
    "kubernetes": "Kubernetes",
    "docker": "Docker",
    "ci/cd": "CI/CD",
    "cicd": "CI/CD",
    "communication skills": "Communication",
    "verbal communication": "Communication",
    "teamwork": "Teamwork",
    "team player": "Teamwork",
    "problem solving": "Problem-Solving",
    "problem-solving": "Problem-Solving",
    "time management": "Time Management",
    "leadership skills": "Leadership",
    "adaptability": "Adaptability",
    "critical thinking": "Critical Thinking",
}


def normalise_skill(skill):
    """Return a consistent display name for a skill."""
    cleaned = re.sub(r"\s+", " ", str(skill)).strip().strip(".,;:")
    if not cleaned:
        return ""
    return ALIASES.get(cleaned.lower(), cleaned)


def clean_skill_list(items):
    """Normalise and de-duplicate a list of skills."""
    if not isinstance(items, list):
        return []
    output = []
    seen = set()
    for item in items:
        skill = normalise_skill(item)
        key = skill.casefold()
        if skill and key not in seen:
            output.append(skill)
            seen.add(key)
    return output


# ---------------------------------------------------------
# Data loading
# ---------------------------------------------------------
REQUIRED_COLUMNS = {
    "job_id", "company", "role", "location", "experience", "description"
}


def load_dataset(uploaded_file):
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
    elif os.path.exists("job_postings.csv"):
        df = pd.read_csv("job_postings.csv")
    else:
        return None

    df.columns = [str(c).strip().lower() for c in df.columns]
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(sorted(missing)))

    df = df.copy()
    for col in REQUIRED_COLUMNS:
        if col != "experience":
            df[col] = df[col].fillna("").astype(str)
    df["experience"] = pd.to_numeric(df["experience"], errors="coerce")
    df["description"] = df["description"].str.strip()
    df = df[df["description"].ne("")].reset_index(drop=True)
    return df


# ---------------------------------------------------------
# Groq extraction and summary
# ---------------------------------------------------------
def get_groq_client(api_key):
    return Groq(api_key=api_key)


def extract_skills(client, model, description):
    prompt = f"""
You are an expert recruitment and skills-taxonomy analyst.
Extract skills explicitly stated or clearly required in the job description.
Separate technical skills from soft skills. Do not invent skills.
Return ONLY valid JSON in this exact structure:
{{
  "technical_skills": ["Python", "SQL"],
  "soft_skills": ["Communication", "Problem-Solving"]
}}

Rules:
- Values must be arrays of concise skill names.
- Do not include job titles, qualifications, degrees, duties, or generic phrases.
- Avoid duplicates.
- Include programming languages, frameworks, tools, platforms, methods,
  technical domains and relevant professional tools as technical skills.
- Include communication, collaboration, leadership, adaptability,
  critical thinking and time management as soft skills.
- If a category has no skills, return an empty array.

JOB DESCRIPTION:
{description}
"""
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "Return only valid JSON. No markdown fences."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.1,
        response_format={"type": "json_object"},
    )
    raw = response.choices[0].message.content
    data = json.loads(raw)
    return {
        "technical_skills": clean_skill_list(data.get("technical_skills", [])),
        "soft_skills": clean_skill_list(data.get("soft_skills", [])),
    }


def generate_role_summary(client, model, role, role_data):
    technical = Counter()
    soft = Counter()
    for _, row in role_data.iterrows():
        technical.update(row.get("technical_skills", []))
        soft.update(row.get("soft_skills", []))

    prompt = f"""
Write a concise, useful skill-demand summary for this job role: {role}.
The analysis is based on {len(role_data)} job postings.
Most requested technical skills (skill: posting count):
{technical.most_common(15)}
Most requested soft skills (skill: posting count):
{soft.most_common(10)}

Explain:
1. The most in-demand technical skills.
2. The most common soft skills.
3. What a candidate should prioritise learning.
Do not invent statistics or skills. Mention that the analysis reflects this dataset.
Use clear headings and concise paragraphs.
"""
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "You are a practical career and labour-market analyst."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.4,
    )
    return response.choices[0].message.content.strip()


# ---------------------------------------------------------
# Sidebar: configuration
# ---------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Configuration")
    api_key = st.text_input(
        "Groq API Key",
        type="password",
        value=os.getenv("GROQ_API_KEY", ""),
        help="Your key is used for this session. You can also set GROQ_API_KEY as an environment variable.",
    )
    model = st.selectbox(
        "Groq model",
        options=[
            "llama-3.3-70b-versatile",
            "llama-3.1-8b-instant",
        ],
        index=0,
    )
    st.divider()
    st.markdown("**Dataset**")
    uploaded_file = st.file_uploader("Upload job_postings.csv", type=["csv"])
    st.caption("If no file is uploaded, the app looks for job_postings.csv in the project folder.")

# ---------------------------------------------------------
# Main workflow
# ---------------------------------------------------------
try:
    df = load_dataset(uploaded_file)
except Exception as exc:
    st.error(f"Could not read dataset: {exc}")
    st.stop()

if df is None:
    st.info(
        "Upload your **job_postings.csv** file using the sidebar, or place it "
        "in the same folder as app.py."
    )
    st.markdown(
        """
        **Required CSV columns**

        `job_id`, `company`, `role`, `location`, `experience`, `description`
        """
    )
    st.stop()

if df.empty:
    st.warning("The dataset contains no rows with a usable job description.")
    st.stop()

# Keep extraction results in Streamlit session state.
if "extracted_df" not in st.session_state:
    st.session_state.extracted_df = None
if "source_signature" not in st.session_state:
    st.session_state.source_signature = None

signature = (
    len(df),
    tuple(df["job_id"].astype(str).tolist()),
    tuple(df["description"].astype(str).tolist()),
)
if st.session_state.source_signature != signature:
    st.session_state.extracted_df = None
    st.session_state.source_signature = signature

# Dataset overview
c1, c2, c3, c4 = st.columns(4)
c1.metric("Job postings", f"{len(df):,}")
c2.metric("Unique roles", f"{df['role'].nunique():,}")
c3.metric("Companies", f"{df['company'].nunique():,}")
c4.metric("Locations", f"{df['location'].nunique():,}")

with st.expander("Preview job-posting dataset"):
    st.dataframe(df, use_container_width=True, hide_index=True)

st.divider()
st.subheader("1. Extract skills with Groq AI")
st.write(
    "The AI processes each job description and returns separate technical "
    "and soft-skill JSON arrays. Extracted names are normalised and de-duplicated."
)

left, right = st.columns([3, 1])
with left:
    st.caption(f"{len(df)} job descriptions are ready for processing.")
with right:
    run_extraction = st.button(
        "🚀 Extract skills",
        type="primary",
        use_container_width=True,
        disabled=not bool(api_key),
    )

if not api_key:
    st.warning("Enter your Groq API key in the sidebar to enable AI extraction.")

if run_extraction:
    try:
        client = get_groq_client(api_key)
        results = []
        progress = st.progress(0, text="Starting extraction...")
        status = st.empty()

        for index, row in df.iterrows():
            status.write(f"Processing {index + 1} of {len(df)}: {row['role']}")
            try:
                skills = extract_skills(client, model, row["description"])
                results.append({
                    **row.to_dict(),
                    "technical_skills": skills["technical_skills"],
                    "soft_skills": skills["soft_skills"],
                    "extraction_status": "Success",
                    "extraction_error": "",
                })
            except Exception as exc:
                results.append({
                    **row.to_dict(),
                    "technical_skills": [],
                    "soft_skills": [],
                    "extraction_status": "Failed",
                    "extraction_error": str(exc)[:300],
                })
            progress.progress(
                (index + 1) / len(df),
                text=f"Processed {index + 1}/{len(df)} job postings",
            )

        st.session_state.extracted_df = pd.DataFrame(results)
        status.empty()
        progress.empty()
        success_count = sum(r["extraction_status"] == "Success" for r in results)
        st.success(
            f"Extraction completed: {success_count} successful, "
            f"{len(results) - success_count} failed."
        )
    except Exception as exc:
        st.error(f"Groq API error: {exc}")

results_df = st.session_state.extracted_df

if results_df is None:
    st.info("Click **Extract skills** to analyse the job descriptions.")
    st.stop()

successful_df = results_df[results_df["extraction_status"] == "Success"].copy()
if successful_df.empty:
    st.error("No postings were successfully processed. Check your API key and try again.")
    st.stop()

# ---------------------------------------------------------
# Role selection and demand charts
# ---------------------------------------------------------
st.divider()
st.subheader("2. Skill demand by job role")

roles = sorted(successful_df["role"].dropna().astype(str).unique().tolist())
selected_role = st.selectbox("Select a role", roles)
role_df = successful_df[successful_df["role"] == selected_role].copy()

tech_counts = Counter()
soft_counts = Counter()
for _, row in role_df.iterrows():
    tech_counts.update(row["technical_skills"])
    soft_counts.update(row["soft_skills"])


def chart_for_counter(counter, title):
    top = counter.most_common(10)
    if not top:
        st.info(f"No {title.lower()} were found for this role.")
        return
    chart_df = pd.DataFrame(top, columns=["Skill", "Job postings"])
    chart_df = chart_df.sort_values("Job postings", ascending=True)
    fig = px.bar(
        chart_df,
        x="Job postings",
        y="Skill",
        orientation="h",
        text="Job postings",
        title=title,
    )
    fig.update_layout(
        height=420,
        yaxis_title="",
        xaxis_title="Number of job postings",
        margin=dict(l=10, r=20, t=55, b=10),
    )
    fig.update_traces(textposition="outside", cliponaxis=False)
    st.plotly_chart(fig, use_container_width=True)


chart1, chart2 = st.columns(2)
with chart1:
    chart_for_counter(tech_counts, f"Top 10 Technical Skills — {selected_role}")
with chart2:
    chart_for_counter(soft_counts, f"Top 10 Soft Skills — {selected_role}")

# ---------------------------------------------------------
# AI role summary
# ---------------------------------------------------------
st.divider()
st.subheader("3. AI skill-demand summary")
if st.button("✨ Generate role summary", disabled=not bool(api_key)):
    try:
        with st.spinner("Generating role-demand summary with Groq..."):
            client = get_groq_client(api_key)
            summary = generate_role_summary(client, model, selected_role, role_df)
        st.session_state["role_summary"] = {
            "role": selected_role,
            "text": summary,
        }
    except Exception as exc:
        st.error(f"Could not generate summary: {exc}")

saved_summary = st.session_state.get("role_summary")
if saved_summary and saved_summary.get("role") == selected_role:
    st.markdown(saved_summary["text"])
else:
    st.caption("Generate a summary to get an AI-written overview of the selected role.")

# ---------------------------------------------------------
# Extracted-skills table
# ---------------------------------------------------------
st.divider()
st.subheader("4. Extracted-skills table")

table_df = successful_df[
    ["job_id", "company", "role", "location", "experience",
     "technical_skills", "soft_skills"]
].copy()

table_df["technical_skills"] = table_df["technical_skills"].apply(
    lambda x: ", ".join(x)
)
table_df["soft_skills"] = table_df["soft_skills"].apply(
    lambda x: ", ".join(x)
)

table_filter = st.radio(
    "Table view",
    ["Selected role", "All roles"],
    horizontal=True,
)
display_df = table_df[table_df["role"] == selected_role] if table_filter == "Selected role" else table_df
st.dataframe(display_df, use_container_width=True, hide_index=True)

# ---------------------------------------------------------
# CSV export
# ---------------------------------------------------------
st.divider()
st.subheader("5. Download extracted skills")

csv_data = table_df.to_csv(index=False).encode("utf-8-sig")
st.download_button(
    label="⬇️ Download extracted skills CSV",
    data=csv_data,
    file_name="extracted_job_skills.csv",
    mime="text/csv",
    type="primary",
)

# JSON array export for audit / integration
json_records = successful_df[
    ["job_id", "role", "technical_skills", "soft_skills"]
].to_dict(orient="records")
st.download_button(
    label="Download skills as JSON",
    data=json.dumps(json_records, indent=2, ensure_ascii=False),
    file_name="extracted_job_skills.json",
    mime="application/json",
)

with st.expander("Extraction status and errors"):
    status_df = results_df[["job_id", "role", "extraction_status", "extraction_error"]]
    st.dataframe(status_df, use_container_width=True, hide_index=True)

st.caption("Skill counts represent the number of job postings containing each skill, not the total number of mentions.")
