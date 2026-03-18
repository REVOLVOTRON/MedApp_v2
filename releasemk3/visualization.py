import cv2
import numpy as np
import base64

def draw_overlay(img, kps, diagnostics):
    vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    for x, y in kps.astype(int):
        cv2.circle(vis, (x, y), 5, (0,0,255), -1)

    # Линии и углы
    if 'left' in diagnostics:
        c, lat, med = kps[0], kps[1], kps[2]
        cv2.line(vis, tuple(c.astype(int)), tuple(lat.astype(int)), (0,255,0), 2)
        cv2.line(vis, tuple(lat.astype(int)), tuple(med.astype(int)), (255,0,0), 2)
        cv2.putText(vis, f"CE:{diagnostics['left']['ce']:.1f}", (10,30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255),2)
        cv2.putText(vis, f"AC:{diagnostics['left']['ac']:.1f}", (10,60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255),2)
    if 'right' in diagnostics:
        c, lat, med = kps[4], kps[5], kps[6]
        cv2.line(vis, tuple(c.astype(int)), tuple(lat.astype(int)), (0,255,0), 2)
        cv2.line(vis, tuple(lat.astype(int)), tuple(med.astype(int)), (255,0,0), 2)
        cv2.putText(vis, f"CE:{diagnostics['right']['ce']:.1f}", (img.shape[1]-120,30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255),2)
        cv2.putText(vis, f"AC:{diagnostics['right']['ac']:.1f}", (img.shape[1]-120,60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255),2)

    _, buffer = cv2.imencode('.png', vis)
    return base64.b64encode(buffer).decode('utf-8')