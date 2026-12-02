import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Student Performance Dashboard", page_icon="🎓", layout="wide")

REQUIRED_COLS = ["Student_ID", "Name", "Class", "Subject", "Marks", "Attendance"]


# ---------- Data ----------
@st.cache_data
def make_sample_data(n_students: int = 120, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    subjects = ["Maths", "Science", "English", "History", "Computer"]
    classes = ["8A", "8B", "9A", "9B", "10A"]
    rows = []
    for i in range(1, n_students + 1):
        cls = rng.choice(classes)
        attendance = float(np.clip(rng.normal(82, 12), 40, 100))
        ability = rng.normal(0, 8)
        for sub in subjects:
            base = 35 + 0.45 * attendance + ability + rng.normal(0, 9)
            rows.append([f"S{i:03d}", f"Student {i}", cls, sub,
                         int(np.clip(base, 0, 100)), round(attendance, 1)])
    return pd.DataFrame(rows, columns=REQUIRED_COLS)


def validate(df: pd.DataFrame):
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        return None, f"Missing columns: {', '.join(missing)}"
    df["Marks"] = pd.to_numeric(df["Marks"], errors="coerce")
    df["Attendance"] = pd.to_numeric(df["Attendance"], errors="coerce")
    df = df.dropna(subset=["Marks", "Attendance"])
    if df.empty:
        return None, "No valid rows after cleaning."
    return df[REQUIRED_COLS], None


def band(marks: float, pass_mark: int) -> str:
    if marks >= 75:
        return "Excellent"
    if marks >= 60:
        return "Good"
    if marks >= pass_mark:
        return "Average"
    return "Needs Improvement"


BAND_ORDER = ["Excellent", "Good", "Average", "Needs Improvement"]
BAND_COLORS = {"Excellent": "#2ca02c", "Good": "#1f77b4",
               "Average": "#ff7f0e", "Needs Improvement": "#d62728"}

# ---------- Sidebar ----------
st.sidebar.title("🎓 Controls")
uploaded = st.sidebar.file_uploader("Upload CSV", type="csv")
st.sidebar.download_button(
    "Download sample CSV",
    make_sample_data().to_csv(index=False).encode(),
    "sample_students.csv", "text/csv",
)
st.sidebar.caption("Columns: " + ", ".join(REQUIRED_COLS))

if uploaded is not None:
    try:
        data, err = validate(pd.read_csv(uploaded))
    except Exception as e:
        data, err = None, f"Could not read file: {e}"
    if err:
        st.sidebar.error(err)
        st.stop()
    st.sidebar.success(f"Loaded {uploaded.name}")
else:
    data = make_sample_data()
    st.sidebar.info("Using built-in sample data.")

pass_mark = st.sidebar.slider("Pass mark", 0, 100, 40)
data["Performance"] = data["Marks"].apply(lambda m: band(m, pass_mark))
data["Result"] = np.where(data["Marks"] >= pass_mark, "Pass", "Fail")

st.sidebar.subheader("Filters")
subjects = st.sidebar.multiselect("Subject", sorted(data["Subject"].unique()),
                                  default=sorted(data["Subject"].unique()))
classes = st.sidebar.multiselect("Class", sorted(data["Class"].unique()),
                                 default=sorted(data["Class"].unique()))
perf = st.sidebar.multiselect("Performance", BAND_ORDER, default=BAND_ORDER)

df = data[data["Subject"].isin(subjects) & data["Class"].isin(classes)
          & data["Performance"].isin(perf)]

# ---------- Header + KPIs ----------
st.title("📊 Student Performance Dashboard")
if df.empty:
    st.warning("No records match the current filters.")
    st.stop()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Total students", df["Student_ID"].nunique())
c2.metric("Average marks", f"{df['Marks'].mean():.1f}")
c3.metric("Pass percentage", f"{(df['Marks'] >= pass_mark).mean() * 100:.1f}%")
c4.metric("Avg attendance", f"{df.drop_duplicates('Student_ID')['Attendance'].mean():.1f}%")
st.caption("Pass percentage is calculated over subject results (each student × subject row).")

tab1, tab2, tab3, tab4 = st.tabs(["Subjects", "Attendance", "Students", "Data"])

# ---------- Subjects ----------
with tab1:
    left, right = st.columns(2)
    by_sub = df.groupby("Subject").agg(Average=("Marks", "mean"),
                                       PassRate=("Result", lambda s: (s == "Pass").mean() * 100)
                                       ).reset_index()
    fig = px.bar(by_sub.sort_values("Average", ascending=False), x="Subject", y="Average",
                 color="Average", color_continuous_scale="Blues", text_auto=".1f",
                 title="Average marks by subject")
    fig.update_layout(coloraxis_showscale=False, yaxis_range=[0, 100])
    left.plotly_chart(fig, use_container_width=True)

    fig = px.bar(by_sub, x="Subject", y="PassRate", text_auto=".1f",
                 title="Pass rate by subject (%)", color_discrete_sequence=["#2ca02c"])
    fig.update_layout(yaxis_range=[0, 100])
    right.plotly_chart(fig, use_container_width=True)

    left, right = st.columns(2)
    fig = px.box(df, x="Subject", y="Marks", color="Subject", points="outliers",
                 title="Marks distribution")
    fig.update_layout(showlegend=False)
    left.plotly_chart(fig, use_container_width=True)

    pc = df["Performance"].value_counts().reindex(BAND_ORDER).dropna().reset_index()
    pc.columns = ["Performance", "Count"]
    fig = px.pie(pc, names="Performance", values="Count", hole=0.45,
                 color="Performance", color_discrete_map=BAND_COLORS,
                 title="Performance bands")
    right.plotly_chart(fig, use_container_width=True)

    by_class = df.groupby("Class")["Marks"].mean().reset_index()
    fig = px.bar(by_class, x="Class", y="Marks", text_auto=".1f",
                 title="Average marks by class", color_discrete_sequence=["#9467bd"])
    st.plotly_chart(fig, use_container_width=True)

    pivot = df.pivot_table(index="Class", columns="Subject", values="Marks", aggfunc="mean")
    fig = px.imshow(pivot, text_auto=".1f", color_continuous_scale="RdYlGn", aspect="auto",
                    title="Class × Subject heatmap (avg marks)")
    st.plotly_chart(fig, use_container_width=True)

# ---------- Attendance ----------
with tab2:
    stu = df.groupby(["Student_ID", "Name", "Class"]).agg(
        Attendance=("Attendance", "mean"), Marks=("Marks", "mean")).reset_index()

    if len(stu) > 2 and stu["Attendance"].nunique() > 1:
        corr = stu["Attendance"].corr(stu["Marks"])
        slope, intercept = np.polyfit(stu["Attendance"], stu["Marks"], 1)
    else:
        corr, slope, intercept = np.nan, None, None

    m1, m2 = st.columns(2)
    m1.metric("Correlation (attendance vs marks)", "n/a" if np.isnan(corr) else f"{corr:.2f}")
    if not np.isnan(corr):
        strength = "strong" if abs(corr) >= 0.6 else "moderate" if abs(corr) >= 0.3 else "weak"
        direction = "positive" if corr > 0 else "negative"
        m2.info(f"There is a **{strength} {direction}** relationship between attendance and marks.")

    fig = px.scatter(stu, x="Attendance", y="Marks", color="Class",
                     hover_data=["Name"], title="Attendance vs average marks")
    if slope is not None:
        xs = np.array([stu["Attendance"].min(), stu["Attendance"].max()])
        fig.add_trace(go.Scatter(x=xs, y=slope * xs + intercept, mode="lines",
                                 name="Trend", line=dict(color="black", dash="dash")))
    st.plotly_chart(fig, use_container_width=True)

    stu["Attendance band"] = pd.cut(stu["Attendance"], [0, 60, 75, 90, 100],
                                    labels=["<60%", "60–75%", "75–90%", "90–100%"])
    band_avg = stu.groupby("Attendance band", observed=True)["Marks"].mean().reset_index()
    fig = px.bar(band_avg, x="Attendance band", y="Marks", text_auto=".1f",
                 title="Average marks by attendance band",
                 color_discrete_sequence=["#17becf"])
    st.plotly_chart(fig, use_container_width=True)

    low = stu[stu["Attendance"] < 75].sort_values("Attendance")
    st.subheader(f"⚠️ Low attendance students (<75%): {len(low)}")
    st.dataframe(low[["Student_ID", "Name", "Class", "Attendance", "Marks"]].round(1),
                 use_container_width=True, hide_index=True)

# ---------- Students ----------
with tab3:
    stu_perf = df.groupby(["Student_ID", "Name", "Class"])["Marks"].mean().round(1).reset_index()
    stu_perf = stu_perf.sort_values("Marks", ascending=False)
    a, b = st.columns(2)
    a.subheader("🏆 Top 10")
    a.dataframe(stu_perf.head(10), use_container_width=True, hide_index=True)
    b.subheader("📉 Bottom 10")
    b.dataframe(stu_perf.tail(10).sort_values("Marks"), use_container_width=True, hide_index=True)

    fig = px.histogram(stu_perf, x="Marks", nbins=20, title="Distribution of student averages")
    fig.add_vline(x=pass_mark, line_dash="dash", line_color="red",
                  annotation_text="Pass mark")
    st.plotly_chart(fig, use_container_width=True)

# ---------- Data ----------
with tab4:
    st.write(f"Showing **{len(df):,}** records")
    st.dataframe(df, use_container_width=True, hide_index=True)
    st.download_button("Download filtered data", df.to_csv(index=False).encode(),
                       "filtered_students.csv", "text/csv")
