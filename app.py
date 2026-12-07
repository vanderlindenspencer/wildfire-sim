import base64
import io
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from matplotlib.colors import ListedColormap
from PIL import Image

from fire_model import (
    BURNING, BURNED, UNBURNED, EMPTY, T_AMBIENT, DX,
    make_forest, run_fire_env
)


st.set_page_config(
    page_title="Interactive Wildfire Simulator",
    page_icon="🔥",
    layout="wide"
)

st.title("Interactive Wildfire Propagation Simulator")
st.write(
    "Change the forest and weather conditions, then run the model "
    "to see how the fire spreads."
)

# Input controls
st.sidebar.header("Simulation settings")

density = st.sidebar.slider(
    "Forest density", min_value=0.0, max_value=1.0,
    value=0.8, step=0.05,
    help="Fraction of grid cells containing trees."
)

moisture = st.sidebar.slider(
    "Vegetation moisture", min_value=0.0, max_value=1.0,
    value=0.2, step=0.05,
    help="0 represents dry vegetation; 1 represents the wettest model setting."
)

wind_speed = st.sidebar.slider(
    "Wind speed (m/s)", min_value=0.0, max_value=15.0,
    value=5.0, step=0.5
)

wind_dir = st.sidebar.slider(
    "Wind direction (degrees)", min_value=0, max_value=359,
    value=0, step=1,
    help="Direction the wind blows towards: 0° east, 90° north, 180° west, 270° south."
)

grid_size = st.sidebar.select_slider(
    "Grid size",
    options=[61, 81, 101, 121, 141],
    value=101,
    help="Larger grids take longer to simulate."
)

max_time = st.sidebar.slider(
    "Maximum simulation time (minutes)",
    min_value=20, max_value=300, value=100, step=10
)

frame_step = st.sidebar.select_slider(
    "Animation detail (minutes per frame)",
    options=[1, 2, 5],
    value=1,
    help="Larger values produce a smaller, faster animation."
)

seed = st.sidebar.number_input(
    "Random seed", min_value=0, max_value=999999,
    value=42, step=1
)

run_button = st.sidebar.button(
    "Run wildfire simulation",
    type="primary",
    use_container_width=True
)

st.caption(
    "Model grid spacing: 10 m per cell. Wind direction describes the "
    "direction the wind travels towards."
)

if run_button:
    if density <= 0:
        st.warning("Choose a density above zero so there is vegetation to burn.")
    else:
        with st.spinner("Running the wildfire simulation..."):
            random.seed(int(seed))
            np.random.seed(int(seed))

            grid = make_forest(grid_size, grid_size, density)
            centre = grid_size // 2
            grid[centre, centre] = BURNING

            snapshots, history = run_fire_env(
                grid,
                moisture=moisture,
                wind_speed=wind_speed,
                wind_dir=float(wind_dir),
                max_time=float(max_time),
                keep_snapshots=True
            )

        # Keep every requested number of minutes, and always include the last frame.
        selected = snapshots[::frame_step]
        if selected[-1][0] != snapshots[-1][0]:
            selected.append(snapshots[-1])

        colours = ["tan", "forestgreen", "orangered", "black"]
        cmap = ListedColormap(colours)

        # Build an animated GIF in memory.
        gif_frames = []
        fig, ax = plt.subplots(figsize=(5.5, 5.5), dpi=90)
        image = ax.imshow(
            selected[0][1], cmap=cmap, vmin=0, vmax=3,
            interpolation="nearest"
        )
        ax.axis("off")

        for t, frame_grid, temperature in selected:
            image.set_data(frame_grid)
            ax.set_title(f"Wildfire propagation — {t:.0f} min")
            fig.canvas.draw()

            rgba = np.asarray(fig.canvas.buffer_rgba())
            gif_frames.append(Image.fromarray(rgba[:, :, :3].copy()))

        plt.close(fig)

        gif_buffer = io.BytesIO()
        gif_frames[0].save(
            gif_buffer,
            format="GIF",
            save_all=True,
            append_images=gif_frames[1:],
            duration=120,
            loop=0,
            optimize=True
        )
        gif_data = gif_buffer.getvalue()

        # Summary values
        final_time, final_grid, final_temperature = snapshots[-1]
        footprint_cells = np.count_nonzero(final_grid >= BURNING)
        burned_area = footprint_cells * DX**2 / 10000.0
        burned_out = not np.any(final_grid == BURNING)

        st.subheader("Simulation results")

        col1, col2, col3 = st.columns(3)
        col1.metric("Simulation time", f"{final_time:.0f} min")
        col2.metric("Burned area / fire footprint", f"{burned_area:.2f} ha")
        col3.metric(
            "Fire status",
            "Burned out" if burned_out else "Time limit reached"
        )

        st.subheader("Wildfire animation")
        st.markdown(
            f'<img src="data:image/gif;base64,{base64.b64encode(gif_data).decode()}" '
            'style="width:100%; max-width:650px; height:auto;" />',
            unsafe_allow_html=True
        )

        st.caption(
            f"Density: {density:.2f} | Moisture: {moisture:.2f} | "
            f"Wind: {wind_speed:.1f} m/s towards {wind_dir}° | "
            f"Grid: {grid_size} × {grid_size} | Seed: {int(seed)}"
        )

        st.download_button(
            "Download animation (GIF)",
            data=gif_data,
            file_name="wildfire_simulation.gif",
            mime="image/gif"
        )

        st.info(
            "The burned-area value counts cells that are currently burning "
            "or have burned. It represents the total fire footprint."
        )
else:
    st.info(
        "Choose your environmental conditions in the left panel, "
        "then select **Run wildfire simulation**."
    )
