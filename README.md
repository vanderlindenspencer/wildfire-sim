# Interactive Wildfire Simulator

## Run locally

1. Install Python 3.
2. Open a terminal in this folder.
3. Install the required packages:

   ```bash
   pip install -r requirements.txt
   ```

4. Start the webpage:

   ```bash
   streamlit run app.py
   ```

5. Streamlit will open the simulator in your browser.

## Deploy online for a PDF hyperlink

1. Create a GitHub repository and upload `app.py`, `fire_model.py`, and `requirements.txt`.
2. Go to https://share.streamlit.io/ and sign in with GitHub.
3. Choose **Create app**, select your repository, branch, and `app.py`.
4. Deploy the app.
5. Copy the resulting `.streamlit.app` URL into your PDF report.

## Model notes

The simulator uses the supplied cellular-state and heat-equation model. The environmental inputs are density, moisture, wind speed, and wind direction. Wind direction is the direction the wind travels towards: 0° east, 90° north, 180° west, and 270° south.

The displayed fire footprint counts cells that are burning or burned. Each cell represents 10 m × 10 m (0.01 ha).
