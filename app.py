import streamlit as st

#todo
#-Upload button to add
#-deleting streams button 
#-settings modification => detection threshold (minimum confidence required)


def multi_stream_tabs(total):
    tabs = st.tabs([f"Video {index + 1}" for index in range(total)])
    for tab in tabs:
        with tab:
            render_dashboard()


def render_dashboard(frame=None, entered=None, exited=None, total=None):
    st.subheader("Dashboard")
    metric_columns = st.columns(3)
    metrics = (
        ("Total", total),
        ("Entered", entered),
        ("Exited", exited),
    )

    for column, (label, value) in zip(metric_columns, metrics):
        with column:
            st.metric(label, value if value is not None else "N/A")

    st.subheader("Video")
    if frame is None:
        st.info("Video preview placeholder")
    else:
        st.image(frame, channels="BGR", use_container_width=True)

#settings
def render_sidebar():
    st.sidebar.subheader("Settings")
    st.sidebar.caption("Configuration controls")


def main():
    st.set_page_config(
        page_title="VisionTrack",
        layout="wide"
    )
    st.title("VisionTrack")
    render_sidebar()
    multi_stream_tabs(total=3)


if __name__ == "__main__":
    main()