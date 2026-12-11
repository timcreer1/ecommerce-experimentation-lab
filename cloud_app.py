#------------------------------------------------------------------------------
# Streamlit Community Cloud deployment entry point
#------------------------------------------------------------------------------
from pathlib import Path
import subprocess
import sys

import streamlit as st

PROJECT_DIR = Path(__file__).resolve().parent


#------------------------------------------------------------------------------
# Initialise analytical outputs once per application process
#------------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def initialise_pipeline():

    subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.run_analysis",
            "--download"
        ],
        cwd=PROJECT_DIR,
        check=True,
        timeout=180
    )

    return True


#------------------------------------------------------------------------------
# Prepare analytical outputs and launch dashboard
#------------------------------------------------------------------------------
try:
    with st.spinner("Initialising experiment analytics..."):
        initialise_pipeline()

except (subprocess.SubprocessError, OSError):
    st.error(
        "The analytical pipeline could not be initialised. "
        "Please contact the application maintainer."
    )
    st.stop()


page = st.Page(
    "app/streamlit_app.py",
    title="Ecommerce Experimentation Lab",
    default=True
)

st.navigation([page], position="hidden").run()
