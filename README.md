# Breast Cancer Detection — Streamlit

1. Extract this ZIP. Copy the entire original `comparison/final_model/` folder from Final_Model_Comparison_Deliverables.zip into this directory as `final_model/`. Copy `comparison/figures/` as `figures/` if available.
2. Use Python matching the version in `final_model/environment.json`. Create a virtual environment (`python -m venv .venv`) and activate it (`.venv\Scripts\activate` on Windows Command Prompt, `source .venv/bin/activate` on macOS/Linux).
3. Run `python -m pip install -r final_model/requirements.txt streamlit`.
4. Run `python -m streamlit run app.py`.
5. Verify both example buttons, manual editing, predictions, and model performance page. Never use this application for clinical decisions. Do not enter identifiable patient data.

The existing fitted model is required; this package does not retrain it or provide a substitute. Only load your own trusted Joblib file. For hosted deployment, copy the exact pinned dependencies from final_model/requirements.txt into a root requirements.txt and append the installed Streamlit version (`python -m pip show streamlit`).
