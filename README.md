# Nanoparticle hysteresis simulator

Enter the material (Ms and K), particles, sample and field. The app draws the magnetisation loop an AC magnetometer or a VSM
would record (low-field ellipse, high-field hysteresis loop), plus Hc, Mr, saturation reached, energy per cycle and SAR.
One magnetic phase. Enter your measured Mr (optional) to see how far the model's remanence is off.
Moments are shown in emu/g of the whole sample by default, which is what the VSM software reports.

## Files
| File | Job |
|---|---|
| `engine.py` | All the physics. No Streamlit in here. |
| `app.py` | The interface. Reads widgets, calls the engine, plots. |
| `materials.json` | Material placeholders (magnetite, iron, cobalt, nickel): Ms, K, density. Replace with your own. |
| `test_engine.py` | Physics checks (ellipse, area ∝ H², equilibrium limit, blocked limit, trends, Hc→K solver, VSM grid convergence). Run `python test_engine.py`. |
| `requirements.txt`, `.streamlit/config.toml` | Dependencies and theme. |

## Run locally
    pip install -r requirements.txt
    streamlit run app.py

## Put it online (Streamlit Community Cloud)
1. In your GitHub repository, replace `app.py`, `engine.py`, `materials.json`, `test_engine.py` and `README.md` with these, and delete `preview_two_phase.png` (keep the `.streamlit` folder).
2. Go to share.streamlit.io, sign in with GitHub, choose New app.
3. Pick the repository and branch, set the main file to `app.py`, and press Deploy.
Every later commit to GitHub updates the app automatically.
