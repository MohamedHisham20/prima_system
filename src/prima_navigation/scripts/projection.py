import cv2
import numpy as np

# Global variables to store our 3D point
# Initial position: 0m left/right, 0m up/down, 4m away
point_3d = {'x': 0.0, 'y': 0.0, 'z': 4.0}

def mouse_callback(event, x, y, flags, param):
    global point_3d
    # We only care about mouse movement when left button is down or clicked
    if event == cv2.EVENT_LBUTTONDOWN or (event == cv2.EVENT_MOUSEMOVE and flags == cv2.EVENT_FLAG_LBUTTON):
        # Map Radar Window (400x400) back to 3D Meters
        # Radar X: 200 is center (0m). Scale is 50px/m.
        point_3d['x'] = (x - 200) / 50.0
        
        # Radar Y: 400 is bottom (0m). 0 is top (8m).
        # We ensure Z doesn't go to 0 or negative to avoid division by zero
        new_z = (400 - y) / 50.0
        point_3d['z'] = max(0.1, new_z) 

def main():
    # Camera constants
    fx, fy = 500.0, 500.0
    cx, cy = 320.0, 240.0
    
    # Create windows and bind the mouse callback to the Radar window
    cv2.namedWindow("2. 3D Radar View (Drag Mouse Here)")
    cv2.setMouseCallback("2. 3D Radar View (Drag Mouse Here)", mouse_callback)

    print("Interactive Sim: DRAG your mouse in the RADAR window to move the point.")
    print("Press 'w' to move point UP, 's' to move point DOWN. Press 'q' to quit.")

    while True:
        # 1. Create canvases
        cam_view = np.zeros((480, 640), dtype=np.uint8)
        radar_view = np.zeros((400, 400, 3), dtype=np.uint8)

        X, Y, Z = point_3d['x'], point_3d['y'], point_3d['z']

        # 2. 2D PROJECTION MATH
        # u = (X * fx / Z) + cx
        # v = (Y * fy / Z) + cy
        u = int((X * fx / Z) + cx)
        v = int((Y * fy / Z) + cy)

        # 3. DRAWING - Radar View (Top-Down)
        scale = 50 
        rx = int(200 + (X * scale))
        rz = int(400 - (Z * scale))

        # Draw distance grid (meters)
        for i in range(1, 9):
            cv2.line(radar_view, (0, 400 - i*scale), (400, 400 - i*scale), (40, 40, 40), 1)
        
        # Draw Camera and 3D Point
        cv2.rectangle(radar_view, (190, 390), (210, 400), (150, 150, 150), -1)
        cv2.circle(radar_view, (rx, rz), 10, (0, 255, 0), -1) 
        
        # 4. DRAWING - Bionic View (2D)
        if 0 <= u < 640 and 0 <= v < 480:
            cv2.circle(cam_view, (u, v), 20, 255, -1)

        # UI Text
        cv2.putText(cam_view, f"Bionic Eye Projection (Z={Z:.2f}m)", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, 255, 2)
        cv2.putText(radar_view, "DRAG TO MOVE POINT", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        # 5. Show Windows
        cv2.imshow("1. Bionic Eye View", cam_view)
        cv2.imshow("2. 3D Radar View (Drag Mouse Here)", radar_view)

        # Keyboard controls for Y (Height)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'): break
        elif key == ord('w'): point_3d['y'] -= 0.1 # Move Up
        elif key == ord('s'): point_3d['y'] += 0.1 # Move Down

    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()