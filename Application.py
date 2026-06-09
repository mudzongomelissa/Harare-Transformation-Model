import numpy as np
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium
import folium
import io

# ==============================================================================
# 1. REFERENCE ELLIPSOID CONSTANTS & COORDINATE SYSTEM PROJECTIONS
# ==============================================================================
a_wgs84 = 6378137.0
f_wgs84 = 1.0 / 298.257223563
e2_wgs84 = 2.0 * f_wgs84 - f_wgs84 * f_wgs84

def geographic_to_ecef(lat_deg, lon_deg, h_meters):
    """Transforms geographic coordinates to ECEF Cartesian XYZ space."""
    lat_rad = np.radians(lat_deg)
    lon_rad = np.radians(lon_deg)
    sin_lat = np.sin(lat_rad)
    cos_lat = np.cos(lat_rad)
    N = a_wgs84 / np.sqrt(1.0 - e2_wgs84 * sin_lat**2)
    x = (N + h_meters) * cos_lat * np.cos(lon_rad)
    y = (N + h_meters) * cos_lat * np.sin(lon_rad)
    z = (N * (1.0 - e2_wgs84) + h_meters) * sin_lat
    return x, y, z

def ecef_to_geographic(x, y, z):
    """Converts Earth-Centered, Earth-Fixed Cartesian coordinates to WGS84 Lat/Lon."""
    p = np.sqrt(x**2 + y**2)
    if p < 1e-6:
        lat = np.pi/2.0 if z > 0 else -np.pi/2.0
        return np.degrees(lat), 0.0, abs(z) - a_wgs84 * (1.0 - f_wgs84)
    
    lon = np.arctan2(y, x)
    lat = np.arctan2(z, p * (1.0 - e2_wgs84))
    
    for _ in range(5):
        sin_lat = np.sin(lat)
        N = a_wgs84 / np.sqrt(1.0 - e2_wgs84 * sin_lat**2)
        h = p / np.cos(lat) - N
        lat = np.arctan2(z, p * (1.0 - e2_wgs84 * (N / (N + h))))
        
    return np.degrees(lat), np.degrees(lon), h

# ==============================================================================
# 2. APP CONFIGURATION & MATRIX COMPONENT PARAMETERS
# ==============================================================================
st.set_page_config(page_title="Coordinate Transformation Model", layout="wide")
st.title("🌐 Coordinate Transformation Model")
st.markdown("### Continuous Datum Transformation Suite (Arc1950 ➔ WGS84)")
st.write("---")

arcsec_to_rad = np.pi / (180.0 * 3600.0)

# Matrix Model A: Harare Core (4-Point Parameters)
Tx_4, Ty_4, Tz_4 = 100.7660, 61.7360, 302.1454
s_4 = -5.4230 * 1e-6
rx_4, ry_4, rz_4 = 5.4230 * arcsec_to_rad, 2.8590 * arcsec_to_rad, -1.1040 * arcsec_to_rad
R_4 = (1.0 + s_4) * np.array([
    [1.0, rz_4, -ry_4], [-rz_4, 1.0, rx_4], [ry_4, -rx_4, 1.0]
])

# Matrix Model B: Outside Harare / Regional (16-Point Clean Parameters)
Tx_16, Ty_16, Tz_16 = -147.6280, -179.7394, -440.9727
s_16 = -0.2809 * 1e-6
rx_16, ry_16, rz_16 = 1.8021 * arcsec_to_rad, 0.3569 * arcsec_to_rad, -3.0463 * arcsec_to_rad
R_16 = (1.0 + s_16) * np.array([
    [1.0, rz_16, -ry_16], [-rz_16, 1.0, rx_16], [ry_16, -rx_16, 1.0]
])

# ==============================================================================
# 3. CONTROL PANEL UI (SIDEBAR CONFIGURATIONS)
# ==============================================================================
st.sidebar.header("🕹️ Processing Environment Controls")

data_mode = st.sidebar.radio("Data Input Scheme:", ("Single Coordinate Entry", "Bulk CSV Batch Processing"))
coord_type = st.sidebar.selectbox("Input Frame Format Geometry:", ("Cartesian (X, Y, Z)", "Geographic (Lat, Lon, H)"))

region_choice = st.sidebar.selectbox(
    "Select Target Survey Location Area:",
    ("Inside Harare Urban Core (4-Point Model)", "Outside Harare / Regional Districts (16-Point Model)")
)

if "Inside Harare" in region_choice:
    current_model_name = "Harare Core (4-Point Model)"
    Tx, Ty, Tz, R_matrix = Tx_4, Ty_4, Tz_4, R_4
    apply_surface = False
else:
    current_model_name = "Regional Districts (16-Point Model)"
    Tx, Ty, Tz, R_matrix = Tx_16, Ty_16, Tz_16, R_16
    st.sidebar.write("---")
    apply_surface = st.sidebar.checkbox("Apply Localized Surface Distortion Grid Correction", value=False)

def process_single_row(val1, val2, val3, c_type, r_mat, tx_v, ty_v, tz_v, do_surface):
    if c_type == "Geographic (Lat, Lon, H)":
        x_arc, y_arc, z_arc = geographic_to_ecef(val1, val2, val3)
    else:
        x_arc, y_arc, z_arc = val1, val2, val3

    p_arc = np.array([x_arc, y_arc, z_arc])
    transformed_xyz = np.array([tx_v, ty_v, tz_v]) + r_mat.dot(p_arc)
    
    # Fixed explicitly to pull single values from the array indices
    fx = float(transformed_xyz[0])
    fy = float(transformed_xyz[1])
    fz = float(transformed_xyz[2])

    v_surf = 0.0
    if do_surface:
        v_surf = -0.154  
        fz += v_surf

    flat, flon, fh = ecef_to_geographic(fx, fy, fz)
    return fx, fy, fz, flat, flon, fh, v_surf

# ==============================================================================
# 4. SINGLE POINT PROCESSING PIPELINE
# ==============================================================================
if data_mode == "Single Coordinate Entry":
    st.sidebar.write("---")
    st.sidebar.markdown("**Manual Input Geometry Fields:**")
    
    point_name = st.sidebar.text_input("Point Identifier Name:", value="Station_01")
    
    if coord_type == "Cartesian (X, Y, Z)":
        v1 = st.sidebar.number_input("Arc1950 X Coordinate (m):", value=5200650.727, format="%.3f")
        v2 = st.sidebar.number_input("Arc1950 Y Coordinate (m):", value=3145726.581, format="%.3f")
        v3 = st.sidebar.number_input("Arc1950 Z Coordinate (m):", value=-1932322.193, format="%.3f")
    else:
        v1 = st.sidebar.number_input("Arc1950 Latitude (Decimal Degrees - S):", value=-17.752445, format="%.7f")
        v2 = st.sidebar.number_input("Arc1950 Longitude (Decimal Degrees - E):", value=31.168521, format="%.7f")
        v3 = st.sidebar.number_input("Arc1950 Height (m):", value=1551.530, format="%.3f")

    cx, cy, cz, clat, clon, ch, v_applied = process_single_row(v1, v2, v3, coord_type, R_matrix, Tx, Ty, Tz, apply_surface)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown(f"### 📊 Output Form: {point_name}")
        st.info(f"**Parameters Utilized:** {current_model_name}")
        
        st.metric(label="Final WGS84 Cartesian X (meters)", value=f"{cx:.3f}")
        st.metric(label="Final WGS84 Cartesian Y (meters)", value=f"{cy:.3f}")
        st.metric(label="Final WGS84 Cartesian Z (meters)", value=f"{cz:.3f}")
        
        st.markdown("#### Geographic Transformation Breakdown")
        st.success(f"**Calculated Latitude :** {clat:.7f}° S")
        st.success(f"**Calculated Longitude:** {clon:.7f}° E")
        st.success(f"**Ellipsoidal Height  :** {ch:.3f} m")
        st.write(f"Local Surface Shift Vector Applied: **{v_applied:.3f} m**")

    with col2:
        st.markdown("### 🗺️ Dynamic Satellite Locator Window")
        try:
            m = folium.Map(location=[clat, clon], zoom_start=15, control_scale=True)
            folium.Marker([clat, clon], popup=f"Station: {point_name}", tooltip=point_name).add_to(m)
            st_folium(m, width=600, height=420, returned_objects=[])
            st.caption("🌐 Online Status: Map synchronised. Functions fully offline as coordinate generator engine.")
        except Exception as e:
            st.error("⚠️ Offline Mode Active: Base map tracking visual layer hidden.")

# ==============================================================================
# 5. BULK BATCH CSV UPLOAD PROCESSING PIPELINE
# ==============================================================================
else:
    st.markdown("### 📂 Bulk Processing Dashboard")
    st.write("Upload a CSV file containing your batch data rows to process transformations instantly.")
    
    with st.expander("ℹ️ Required CSV Format Guide"):
        st.write("Ensure your uploaded file columns match this header criteria exactly:")
        if coord_type == "Cartesian (X, Y, Z)":
            st.code("PointID,X,Y,Z\nStation_A,5200650.727,3145726.581,-1932322.193")
        else:
            st.code("PointID,Latitude,Longitude,Height\nStation_A,-17.752445,31.168521,1551.530")

    uploaded_file = st.file_uploader("Choose a CSV file to process:", type=["csv"])
    
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            st.write("#### Original Uploaded File Data Preview:")
            st.dataframe(df.head(5))

            out_x, out_y, out_z, out_lat, out_lon, out_h = [], [], [], [], [], []

            for idx, row in df.iterrows():
                if coord_type == "Cartesian (X, Y, Z)":
                    r_v1, r_v2, r_v3 = float(row['X']), float(row['Y']), float(row['Z'])
                else:
                    r_v1, r_v2, r_v3 = float(row['Latitude']), float(row['Longitude']), float(row['Height'])
                
                rx, ry, rz, rlat, rlon, rh, _ = process_single_row(r_v1, r_v2, r_v3, coord_type, R_matrix, Tx, Ty, Tz, apply_surface)
                
                out_x.append(rx)
                out_y.append(ry)
                out_z.append(rz)
                out_lat.append(rlat)
                out_lon.append(rlon)
                out_h.append(rh)

            df['WGS84_X(m)'] = out_x
            df['WGS84_Y(m)'] = out_y
            df['WGS84_Z(m)'] = out_z
            df['WGS84_Latitude'] = out_lat
            df['WGS84_Longitude'] = out_lon
            df['WGS84_Height(m)'] = out_h

            st.write("---")
            st.markdown("### ✅ Processing Complete: Output Form View")
            st.dataframe(df)

            csv_buffer = io.BytesIO()
            df.to_csv(csv_buffer, index=False)
            csv_bytes = csv_buffer.getvalue()

            st.download_button(
                label="📥 Download Transformed Dataset CSV",
                data=csv_bytes,
                file_name="transformed_wgs84_results.csv",
                mime="text/csv"
            )
        except Exception as e:
            st.error(f"⚠️ Column Parsing Error: Please verify your header text mappings match exactly. Error details: {e}")
