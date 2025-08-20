import streamlit as st
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np
from scipy.optimize import minimize
import pandas as pd

st.title("Kompaktní skládání kružnic do obalové kružnice")

st.write("Zadejte průměry a počty kružnic:")

st.markdown("**Tabulka průměrů kabelů FLRY**")

# Zobrazení tabulky jako DataFrame
df = pd.DataFrame({
    "FLRY [mm²]": [0.14, 0.22, 0.35, 0.5, 0.75, 1.0, 1.5, 2.5, 4.0, 6.0],
    "max. cable diameter [mm]": [1.1, 1.2, 1.4, 1.6, 1.9, 2.1, 2.4, 3.0, 3.7, 4.3]
})
st.table(df)

# Vstup od uživatele
diameters = []
counts = []

if 'rows' not in st.session_state:
    st.session_state['rows'] = 1

for i in range(st.session_state['rows']):
    cols = st.columns(2)
    with cols[0]:
        count = st.number_input(f"Počet kružnic {i+1}", min_value=1, value=1, key=f"count_{i}")
    with cols[1]:
        diameter = st.number_input(f"Průměr kružnice {i+1}", min_value=0.01, value=1.0, key=f"diameter_{i}")
    counts.append(count)
    diameters.append(diameter)

if st.button("Přidat další typ kružnice"):
    st.session_state['rows'] += 1
    st.rerun()

circles = []
for count, diameter in zip(counts, diameters):
    circles.extend([diameter] * count)
circles = sorted(circles, reverse=True)

def circles_overlap(x1, y1, r1, x2, y2, r2):
    return np.hypot(x1 - x2, y1 - y2) < (r1 + r2 - 1e-8)

def place_next_circle(placed, r):
    for i, (x0, y0, r0) in enumerate(placed):
        for j, (x1, y1, r1) in enumerate(placed):
            if i >= j:
                continue
            d = np.hypot(x1 - x0, y1 - y0)
            if d > r0 + r1 + 2*r or d < abs(r0 - r1):
                continue
            a = (r0 + r + r1 + r) / 2
            val = (r0 + r) / a
            val = np.clip(val, -1, 1)
            for sign in [1, -1]:
                angle = np.arctan2(y1 - y0, x1 - x0) + sign * np.arccos(val)
                x = x0 + (r0 + r) * np.cos(angle)
                y = y0 + (r0 + r) * np.sin(angle)
                if all(not circles_overlap(x, y, r, x2, y2, r2) for k, (x2, y2, r2) in enumerate(placed)):
                    return (x, y, r)
    for i, (x0, y0, r0) in enumerate(placed):
        for angle in np.linspace(0, 2*np.pi, 360, endpoint=False):
            x = x0 + (r0 + r) * np.cos(angle)
            y = y0 + (r0 + r) * np.sin(angle)
            if all(not circles_overlap(x, y, r, x2, y2, r2) for k, (x2, y2, r2) in enumerate(placed)):
                return (x, y, r)
    return None

def min_enclosing_circle(centers, radii):
    centers = np.array(centers)
    radii = np.array(radii)
    def objective(c):
        xc, yc, R = c
        return R
    def constraint(c):
        xc, yc, R = c
        return R - (np.hypot(centers[:,0] - xc, centers[:,1] - yc) + radii)
    xc0, yc0 = np.mean(centers[:,0]), np.mean(centers[:,1])
    R0 = max(np.hypot(centers[:,0] - xc0, centers[:,1] - yc0) + radii)
    res = minimize(objective, [xc0, yc0, R0], constraints={'type':'ineq', 'fun':constraint})
    if not res.success:
        raise RuntimeError("Optimalizace selhala")
    xc, yc, R = res.x
    return (xc, yc), R

def pack_circles(circles):
    if not circles:
        return [], 0, (0, 0)
    placed = [(0, 0, circles[0]/2)]
    for d in circles[1:]:
        r = d / 2
        new_circle = place_next_circle(placed, r)
        if new_circle is not None:
            placed.append(new_circle)
        else:
            st.warning("Nelze umístit všechny kružnice bez překrytí.")
            break
    centers = [(x, y) for x, y, r in placed]
    radii = [r for x, y, r in placed]
    center, min_radius = min_enclosing_circle(centers, radii)
    min_diameter = 2 * min_radius
    return placed, min_diameter, center

if st.button("Vypočítat a zobrazit"):
    positions, min_diameter, center = pack_circles(circles)
    st.write(f"Minimální průměr obalové kružnice: {min_diameter:.4f}")
    fig, ax = plt.subplots()
    for x, y, r in positions:
        circle = Circle((x, y), r, fill=True, alpha=0.5, edgecolor='black')
        ax.add_patch(circle)
    outer = Circle(center, min_diameter/2, fill=False, edgecolor='red', linewidth=2, linestyle='--')
    ax.add_patch(outer)
    ax.set_aspect('equal')
    ax.set_xlim(center[0] - min_diameter/2 - 1, center[0] + min_diameter/2 + 1)
    ax.set_ylim(center[1] - min_diameter/2 - 1, center[1] + min_diameter/2 + 1)
    plt.title(f"Minimální průměr obalové kružnice: {min_diameter:.4f}")
    st.pyplot(fig)