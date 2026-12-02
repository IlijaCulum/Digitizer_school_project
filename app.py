# ============================================================
# IMPORTS
# ============================================================

# Built-in modules used to create the downloadable CSV file.
import csv
import io

# Third-party packages used by the application.
import numpy as np
import streamlit as st

# Pillow opens graph images and draws markers over them.
from PIL import Image, ImageDraw

# Displays a clickable image and returns pixel coordinates.
from streamlit_image_coordinates import streamlit_image_coordinates


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Graph Digitizer",
    page_icon="📈",
    layout="wide",
)


# ============================================================
# SESSION-STATE INITIALIZATION
# ============================================================

# Store the most recent position clicked on the image.
if "latest_click" not in st.session_state:
    st.session_state.latest_click = None

# Store the three calibration points.
if "calibration_points" not in st.session_state:
    st.session_state.calibration_points = {
        "Axis intersection": None,
        "X-axis reference": None,
        "Y-axis reference": None,
    }

# Store all datasets and their points.
if "datasets" not in st.session_state:
    st.session_state.datasets = {}

# Store the name of the currently selected dataset.
if "active_dataset" not in st.session_state:
    st.session_state.active_dataset = None

# Store the name of the uploaded image.
if "uploaded_image_name" not in st.session_state:
    st.session_state.uploaded_image_name = None


# ============================================================
# CONSTANTS
# ============================================================

# Colours are assigned to newly created datasets in this order.
DATASET_COLOURS = [
    "#e6194b",  # Red
    "#3cb44b",  # Green
    "#4363d8",  # Blue
    "#f58231",  # Orange
    "#911eb4",  # Purple
    "#42d4f4",  # Cyan
    "#f032e6",  # Magenta
    "#808000",  # Olive
]


# ============================================================
# COORDINATE-CONVERSION FUNCTION
# ============================================================

def pixel_to_graph(
    pixel_x,
    pixel_y,
    calibration_points,
    x_axis_scale,
    y_axis_scale,
):
    """
    Convert a clicked pixel position into graph coordinates.

    The three calibration points define two vectors representing
    the graph's x-axis and y-axis. This allows slightly rotated
    graphs to be digitized.
    """

    # Retrieve the three saved calibration points.
    origin = calibration_points["Axis intersection"]
    x_reference = calibration_points["X-axis reference"]
    y_reference = calibration_points["Y-axis reference"]

    # Pixel position of the graph-axis intersection.
    origin_pixel = np.array(
        [origin["pixel_x"], origin["pixel_y"]],
        dtype=float,
    )

    # Vector from the origin along the graph's x-axis.
    x_axis_vector = np.array(
        [
            x_reference["pixel_x"] - origin["pixel_x"],
            x_reference["pixel_y"] - origin["pixel_y"],
        ],
        dtype=float,
    )

    # Vector from the origin along the graph's y-axis.
    y_axis_vector = np.array(
        [
            y_reference["pixel_x"] - origin["pixel_x"],
            y_reference["pixel_y"] - origin["pixel_y"],
        ],
        dtype=float,
    )

    # Store the selected pixel position as a vector.
    clicked_pixel = np.array(
        [pixel_x, pixel_y],
        dtype=float,
    )

    # Find the selected point's displacement from the origin.
    clicked_displacement = clicked_pixel - origin_pixel

    # Make a matrix whose columns are the two graph-axis vectors.
    axis_matrix = np.column_stack(
        (x_axis_vector, y_axis_vector)
    )

    # Calculate the fractional distance along each graph axis.
    x_fraction, y_fraction = np.linalg.solve(
        axis_matrix,
        clicked_displacement,
    )

    # Known graph values at the axis intersection.
    origin_x_value = origin["known_x"]
    origin_y_value = origin["known_y"]

    # Known graph values at the reference points.
    x_reference_value = x_reference["known_x"]
    y_reference_value = y_reference["known_y"]

    # Convert the x-axis fraction into a graph value.
    if x_axis_scale == "Linear":
        graph_x = origin_x_value + x_fraction * (
            x_reference_value - origin_x_value
        )

    else:
        # Logarithmic calibration values must be positive.
        if origin_x_value <= 0 or x_reference_value <= 0:
            raise ValueError(
                "X-axis calibration values must be positive "
                "when the x-axis is logarithmic."
            )

        log_x = np.log10(origin_x_value) + x_fraction * (
            np.log10(x_reference_value)
            - np.log10(origin_x_value)
        )

        graph_x = 10 ** log_x

    # Convert the y-axis fraction into a graph value.
    if y_axis_scale == "Linear":
        graph_y = origin_y_value + y_fraction * (
            y_reference_value - origin_y_value
        )

    else:
        # Logarithmic calibration values must be positive.
        if origin_y_value <= 0 or y_reference_value <= 0:
            raise ValueError(
                "Y-axis calibration values must be positive "
                "when the y-axis is logarithmic."
            )

        log_y = np.log10(origin_y_value) + y_fraction * (
            np.log10(y_reference_value)
            - np.log10(origin_y_value)
        )

        graph_y = 10 ** log_y

    return graph_x, graph_y


# ============================================================
# IMAGE-MARKER FUNCTION
# ============================================================

def draw_saved_points(image, datasets):
    """
    Return a copy of the graph image with coloured markers.

    Each dataset uses its assigned colour.
    """

    # Convert the image to RGB so colour can be drawn on greyscale images.
    marked_image = image.convert("RGB").copy()

    # Create a Pillow drawing tool.
    drawing = ImageDraw.Draw(marked_image)

    # Draw every saved point in every dataset.
    for dataset in datasets.values():

        colour = dataset["colour"]

        for point in dataset["points"]:
            x = point["pixel_x"]
            y = point["pixel_y"]

            # Radius of the marker in image pixels.
            radius = 6

            # Draw a coloured circle with a white outline.
            drawing.ellipse(
                (
                    x - radius,
                    y - radius,
                    x + radius,
                    y + radius,
                ),
                fill=colour,
                outline="white",
                width=2,
            )

    return marked_image


# ============================================================
# CSV-CREATION FUNCTION
# ============================================================

def create_csv(datasets, x_axis_name, y_axis_name):
    """
    Create CSV text containing all saved datasets.

    Each dataset receives two columns:
    - One column for x-values
    - One column for y-values

    Datasets with fewer points are padded with empty cells.
    """

    # Create an in-memory text file.
    csv_buffer = io.StringIO()

    # Create a CSV writer connected to the in-memory file.
    csv_writer = csv.writer(csv_buffer)

    # Create the CSV column headings.
    #
    # Example:
    # Dataset A - Time (s), Dataset A - Temperature (C),
    # Dataset B - Time (s), Dataset B - Temperature (C)
    header_row = []

    for dataset_name in datasets:
        header_row.append(
            f"{dataset_name} - {x_axis_name}"
        )

        header_row.append(
            f"{dataset_name} - {y_axis_name}"
        )

    csv_writer.writerow(header_row)

    # Find the largest number of points in any dataset.
    maximum_points = max(
        len(dataset["points"])
        for dataset in datasets.values()
    )

    # Create one CSV row for each point position.
    for point_index in range(maximum_points):

        csv_row = []

        for dataset in datasets.values():

            # Add the point if this dataset has one at this position.
            if point_index < len(dataset["points"]):
                point = dataset["points"][point_index]

                csv_row.append(point["graph_x"])
                csv_row.append(point["graph_y"])

            else:
                # Add blank cells when a dataset has fewer points.
                csv_row.append("")
                csv_row.append("")

        csv_writer.writerow(csv_row)

    # Return the complete CSV file as text.
    return csv_buffer.getvalue()


# ============================================================
# RESET FUNCTION
# ============================================================

def reset_graph_data():
    """Remove calibration information and all saved datasets."""

    st.session_state.latest_click = None

    st.session_state.calibration_points = {
        "Axis intersection": None,
        "X-axis reference": None,
        "Y-axis reference": None,
    }

    st.session_state.datasets = {}
    st.session_state.active_dataset = None


# ============================================================
# MAIN PAGE
# ============================================================

st.title("Graph Digitizer")

st.write(
    "Upload a graph image, calibrate its axes, create datasets, "
    "collect points, and download the extracted data."
)


# ============================================================
# IMAGE UPLOAD
# ============================================================

uploaded_file = st.file_uploader(
    label="Upload a graph image",
    type=["png", "jpg", "jpeg", "gif", "tif", "tiff"],
    help="Accepted formats: PNG, JPG, JPEG, GIF, TIF, and TIFF.",
)


if uploaded_file is not None:

    # Reset the saved information when a different image is uploaded.
    if st.session_state.uploaded_image_name != uploaded_file.name:
        reset_graph_data()
        st.session_state.uploaded_image_name = uploaded_file.name

    # Open the uploaded image.
    graph_image = Image.open(uploaded_file)

    # Draw previously saved points over the graph.
    displayed_image = draw_saved_points(
        graph_image,
        st.session_state.datasets,
    )

    st.subheader("Uploaded graph")

    st.write(
        "Click the graph to select a calibration point or data point."
    )

    # Display the clickable graph image.
    click_position = streamlit_image_coordinates(
        displayed_image,
        key="graph_image",
        cursor="crosshair",
    )

    # Store the most recent image click.
    if click_position is not None:
        pixel_x = click_position["x"]
        pixel_y = click_position["y"]

        st.session_state.latest_click = {
            "pixel_x": pixel_x,
            "pixel_y": pixel_y,
        }

        st.success(
            f"Selected pixel: x = {pixel_x}, y = {pixel_y}"
        )

    else:
        st.info("Click a position on the graph.")

    st.write(f"**File name:** {uploaded_file.name}")
    st.write(f"**File type:** {uploaded_file.type}")


    # ========================================================
    # 1. GRAPH INFORMATION
    # ========================================================

    st.divider()
    st.subheader("1. Graph information")

    graph_title = st.text_input(
        label="Graph title",
        placeholder="Example: Pressure versus Temperature",
    )

    x_column, y_column = st.columns(2)

    with x_column:
        x_axis_name = st.text_input(
            label="X-axis name",
            placeholder="Example: Temperature (°C)",
        )

        x_axis_scale = st.selectbox(
            label="X-axis scale",
            options=["Linear", "Logarithmic"],
        )

    with y_column:
        y_axis_name = st.text_input(
            label="Y-axis name",
            placeholder="Example: Pressure (kPa)",
        )

        y_axis_scale = st.selectbox(
            label="Y-axis scale",
            options=["Linear", "Logarithmic"],
        )

    graph_information_complete = bool(
        x_axis_name and y_axis_name
    )

    if graph_information_complete:
        st.success("The graph information is complete.")

        if graph_title:
            st.write(f"**Graph title:** {graph_title}")

        st.write(
            f"**X-axis:** {x_axis_name} "
            f"({x_axis_scale.lower()} scale)"
        )

        st.write(
            f"**Y-axis:** {y_axis_name} "
            f"({y_axis_scale.lower()} scale)"
        )

    else:
        st.warning("Enter a name for both axes.")


    # ========================================================
    # 2. AXIS CALIBRATION
    # ========================================================

    st.divider()
    st.subheader("2. Axis calibration")

    st.write(
        "Select a reference point, click its location on the graph, "
        "enter its known coordinates, and save it."
    )

    calibration_name = st.selectbox(
        label="Reference point to record",
        options=[
            "Axis intersection",
            "X-axis reference",
            "Y-axis reference",
        ],
    )

    calibration_x_column, calibration_y_column = st.columns(2)

    with calibration_x_column:
        known_x = st.number_input(
            label="Known x-value",
            value=0.0,
            format="%.6f",
            key="known_x",
        )

    with calibration_y_column:
        known_y = st.number_input(
            label="Known y-value",
            value=0.0,
            format="%.6f",
            key="known_y",
        )

    if st.session_state.latest_click is not None:
        latest_x = st.session_state.latest_click["pixel_x"]
        latest_y = st.session_state.latest_click["pixel_y"]

        st.write(
            f"**Most recent click:** "
            f"pixel x = {latest_x}, pixel y = {latest_y}"
        )

        if st.button("Save calibration point"):
            st.session_state.calibration_points[calibration_name] = {
                "pixel_x": latest_x,
                "pixel_y": latest_y,
                "known_x": known_x,
                "known_y": known_y,
            }

            st.success(f"{calibration_name} saved.")

    else:
        st.warning(
            "Click the graph before saving a calibration point."
        )

    st.write("#### Saved calibration points")

    for point_name, point_data in (
        st.session_state.calibration_points.items()
    ):
        if point_data is None:
            st.write(f"- **{point_name}:** Not recorded")

        else:
            st.write(
                f"- **{point_name}:** "
                f"pixel ({point_data['pixel_x']}, "
                f"{point_data['pixel_y']}); "
                f"graph ({point_data['known_x']}, "
                f"{point_data['known_y']})"
            )

    calibration_complete = all(
        point is not None
        for point in st.session_state.calibration_points.values()
    )

    if calibration_complete:
        st.success("Axis calibration is complete.")

    else:
        st.info("Record all three calibration points.")


    # ========================================================
    # 3. DATASETS
    # ========================================================

    st.divider()
    st.subheader("3. Datasets")

    if not calibration_complete:
        st.info(
            "Complete the axis calibration before creating data points."
        )

    else:
        st.write(
            "Create a dataset, click a point on the graph, and then "
            "save the selected point."
        )

        # ----------------------------------------------------
        # CREATE A DATASET
        # ----------------------------------------------------

        new_dataset_name = st.text_input(
            label="New dataset name",
            placeholder="Example: Experimental data",
        )

        if st.button("Create dataset"):

            # Remove spaces from the beginning and end of the name.
            cleaned_name = new_dataset_name.strip()

            if not cleaned_name:
                st.error("Enter a dataset name.")

            elif cleaned_name in st.session_state.datasets:
                st.error("A dataset with that name already exists.")

            else:
                # Select the next available colour.
                colour_index = (
                    len(st.session_state.datasets)
                    % len(DATASET_COLOURS)
                )

                dataset_colour = DATASET_COLOURS[colour_index]

                # Create the dataset with no points initially.
                st.session_state.datasets[cleaned_name] = {
                    "colour": dataset_colour,
                    "points": [],
                }

                # Make the new dataset active.
                st.session_state.active_dataset = cleaned_name

                st.rerun()

        # ----------------------------------------------------
        # SELECT AND USE A DATASET
        # ----------------------------------------------------

        if st.session_state.datasets:

            dataset_names = list(st.session_state.datasets.keys())

            # Ensure that the active dataset still exists.
            if (
                st.session_state.active_dataset
                not in st.session_state.datasets
            ):
                st.session_state.active_dataset = dataset_names[0]

            active_index = dataset_names.index(
                st.session_state.active_dataset
            )

            selected_dataset = st.selectbox(
                label="Active dataset",
                options=dataset_names,
                index=active_index,
            )

            st.session_state.active_dataset = selected_dataset

            active_data = st.session_state.datasets[selected_dataset]
            active_colour = active_data["colour"]

            # Display the active dataset's marker colour.
            st.markdown(
                f"Active dataset colour: "
                f"<span style='color:{active_colour}; "
                f"font-size:24px;'>●</span> "
                f"**{active_colour}**",
                unsafe_allow_html=True,
            )

            # ------------------------------------------------
            # CONVERT AND SAVE THE SELECTED POINT
            # ------------------------------------------------

            if st.session_state.latest_click is not None:

                latest_x = st.session_state.latest_click["pixel_x"]
                latest_y = st.session_state.latest_click["pixel_y"]

                try:
                    converted_x, converted_y = pixel_to_graph(
                        pixel_x=latest_x,
                        pixel_y=latest_y,
                        calibration_points=(
                            st.session_state.calibration_points
                        ),
                        x_axis_scale=x_axis_scale,
                        y_axis_scale=y_axis_scale,
                    )

                    st.write(
                        f"**Selected graph coordinate:** "
                        f"x = {converted_x:.6g}, "
                        f"y = {converted_y:.6g}"
                    )

                    if st.button("Add selected point"):

                        active_data["points"].append(
                            {
                                "pixel_x": latest_x,
                                "pixel_y": latest_y,
                                "graph_x": float(converted_x),
                                "graph_y": float(converted_y),
                            }
                        )

                        st.rerun()

                except np.linalg.LinAlgError:
                    st.error(
                        "The calibration points do not define two "
                        "distinct axes. Clear and redo the calibration."
                    )

                except ValueError as error:
                    st.error(str(error))

            else:
                st.info(
                    "Click a point on the graph before adding it."
                )

            # ------------------------------------------------
            # DATASET CONTROLS
            # ------------------------------------------------

            undo_column, delete_column = st.columns(2)

            with undo_column:

                if st.button("Undo last point"):

                    if active_data["points"]:
                        active_data["points"].pop()
                        st.rerun()

                    else:
                        st.warning(
                            "This dataset does not contain any points."
                        )

            with delete_column:

                if st.button("Delete active dataset"):

                    del st.session_state.datasets[selected_dataset]

                    remaining_names = list(
                        st.session_state.datasets.keys()
                    )

                    if remaining_names:
                        st.session_state.active_dataset = (
                            remaining_names[0]
                        )
                    else:
                        st.session_state.active_dataset = None

                    st.rerun()

            # ------------------------------------------------
            # DISPLAY SAVED POINTS
            # ------------------------------------------------

            st.write("#### Saved points")

            if active_data["points"]:

                point_rows = []

                for point_number, point in enumerate(
                    active_data["points"],
                    start=1,
                ):
                    point_rows.append(
                        {
                            "Point": point_number,
                            x_axis_name or "x": point["graph_x"],
                            y_axis_name or "y": point["graph_y"],
                            "Pixel x": point["pixel_x"],
                            "Pixel y": point["pixel_y"],
                        }
                    )

                st.dataframe(
                    point_rows,
                    use_container_width=True,
                    hide_index=True,
                )

            else:
                st.info(
                    "The active dataset does not contain any points."
                )

            # Display a summary of every dataset.
            st.write("#### Dataset summary")

            for dataset_name, dataset in (
                st.session_state.datasets.items()
            ):
                st.write(
                    f"- **{dataset_name}:** "
                    f"{len(dataset['points'])} point(s), "
                    f"colour {dataset['colour']}"
                )

        else:
            st.info("Create your first dataset to begin.")


    # ========================================================
    # 4. CSV EXPORT
    # ========================================================

    st.divider()
    st.subheader("4. Export data")

    # Check whether at least one dataset contains points.
    datasets_have_points = any(
        len(dataset["points"]) > 0
        for dataset in st.session_state.datasets.values()
    )

    if not graph_information_complete:
        st.info(
            "Enter both axis names before exporting the data."
        )

    elif not st.session_state.datasets:
        st.info(
            "Create at least one dataset before exporting."
        )

    elif not datasets_have_points:
        st.info(
            "Add at least one point before exporting."
        )

    else:
        # Create the CSV text from all the saved datasets.
        csv_data = create_csv(
            datasets=st.session_state.datasets,
            x_axis_name=x_axis_name,
            y_axis_name=y_axis_name,
        )

        st.write(
            "The CSV contains two columns for each dataset: one for "
            "the x-values and one for the y-values."
        )

        # Show the text that will appear in the exported CSV.
        with st.expander("Preview CSV"):
            st.code(csv_data, language="text")

        # Use the graph title to make a suitable filename.
        if graph_title.strip():
            # Keep only letters, digits, spaces, underscores, and hyphens.
            safe_title = "".join(
                character
                for character in graph_title.strip()
                if character.isalnum()
                or character in (" ", "_", "-")
            )

            # Replace spaces with underscores.
            safe_title = safe_title.replace(" ", "_")

            csv_filename = f"{safe_title}_digitized_data.csv"

        else:
            csv_filename = "digitized_graph_data.csv"

        # Create the browser download button.
        st.download_button(
            label="Download data as CSV",
            data=csv_data,
            file_name=csv_filename,
            mime="text/csv",
        )


    # ========================================================
    # CLEAR PROJECT DATA
    # ========================================================

    st.divider()

    if st.button("Clear calibration and datasets"):
        reset_graph_data()
        st.rerun()


# This appears before an image is uploaded.
else:
    st.info("Upload a graph image to begin.")