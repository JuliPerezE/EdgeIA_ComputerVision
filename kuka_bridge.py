import socket
import numpy as np


def rotacion_kuka_zyx(a_deg: float, b_deg: float, c_deg: float) -> np.ndarray:
    """Convención de ángulos de Euler de KUKA: R = Rz(A) @ Ry(B) @ Rx(C)."""
    a, b, c = np.radians([a_deg, b_deg, c_deg])
    rz = np.array([
        [np.cos(a), -np.sin(a), 0.0],
        [np.sin(a),  np.cos(a), 0.0],
        [0.0,        0.0,       1.0],
    ])
    ry = np.array([
        [ np.cos(b), 0.0, np.sin(b)],
        [ 0.0,       1.0, 0.0],
        [-np.sin(b), 0.0, np.cos(b)],
    ])
    rx = np.array([
        [1.0, 0.0,        0.0],
        [0.0, np.cos(c), -np.sin(c)],
        [0.0, np.sin(c),  np.cos(c)],
    ])
    return rz @ ry @ rx


# 1. Calibración Eye-in-Hand (T_flange_cam) desde tu JSON
R_fc = np.array([
    [ 0.013664420773029325,  0.8947054892011554,  0.44644750105500536],
    [-0.9999047535840107,    0.013093453850374207, 0.004364083680137465],
    [-0.0019409701277263713, -0.44646461120629655, 0.8947991861727269],
])
t_fc = np.array([194.0199889422579, 54.40390263808484, 15.346790615810013])

T_flange_cam = np.eye(4)
T_flange_cam[:3, :3] = R_fc
T_flange_cam[:3, 3] = t_fc

# 2. Pose fija del robot al momento de sacar las fotos (T_base_flange)
POSE_CAPTURA = {
    "X": 907.890015,
    "Y": -480.179993,
    "Z": 900.409973,
    "A": 1.350000,
    "B": 25.180000,
    "C": -179.270004,
}

T_base_flange = np.eye(4)
T_base_flange[:3, :3] = rotacion_kuka_zyx(
    POSE_CAPTURA["A"], POSE_CAPTURA["B"], POSE_CAPTURA["C"]
)
T_base_flange[:3, 3] = [POSE_CAPTURA["X"], POSE_CAPTURA["Y"], POSE_CAPTURA["Z"]]

# Matriz total: Cámara -> Base del Robot
T_base_cam = T_base_flange @ T_flange_cam


def pixel_a_base_kuka(
    u: float,
    v: float,
    angulo_img_deg: float,
    img_w: int = 2024,
    img_h: int = 2662,
    z_pieza_base: float = 100.0,
    fx: float | None = None,
    fy: float | None = None,
    cx: float | None = None,
    cy: float | None = None,
) -> dict:
    """Proyecta (u, v) de imagen a coordenadas reales (X, Y, Z, A, B, C) en BASE KUKA."""
    if fx is None:
        fx = img_w * (700.0 / 762.0)
    if fy is None:
        fy = img_h * (700.0 / 556.0)
    if cx is None:
        cx = img_w / 2.0
    if cy is None:
        cy = img_h / 2.0

    # Rayo unitario en sistema de cámara
    rayo_cam = np.array([(u - cx) / fx, (v - cy) / fy, 1.0])
    rayo_cam /= np.linalg.norm(rayo_cam)

    # Llevar origen de cámara y dirección del rayo al sistema BASE
    origen_base = T_base_cam[:3, 3]
    rayo_base = T_base_cam[:3, :3] @ rayo_cam

    # Intersección del rayo con el plano horizontal Z = z_pieza_base
    s = (z_pieza_base - origen_base[2]) / rayo_base[2]
    punto_base = origen_base + s * rayo_base

    # Dirección de orientación de la pieza en la imagen -> vector en BASE
    rad = np.radians(angulo_img_deg)
    dir_cam = np.array([np.cos(rad), np.sin(rad), 0.0])
    dir_base = T_base_cam[:3, :3] @ dir_cam
    angulo_a_base = np.degrees(np.arctan2(dir_base[1], dir_base[0]))

    return {
        "X": round(float(punto_base[0]), 2),
        "Y": round(float(punto_base[1]), 2),
        "Z": round(float(punto_base[2]), 2),
        "A": round(float(angulo_a_base), 2),
        "B": 0.0,
        "C": 180.0,
    }


def formatear_trama_eki(pose: dict) -> str:
    """Trama ASCII compatible con KUKA EthernetKRL (EOS='13,10' -> \\r\\n)."""
    return f"{pose['X']},{pose['Y']},{pose['Z']},{pose['A']},{pose['B']},{pose['C']}\r\n"


def enviar_a_kuka(trama: str, ip: str = "127.0.0.1", puerto: int = 54601) -> str:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(3.0)
        s.connect((ip, puerto))
        s.sendall(trama.encode("ascii"))
        return s.recv(1024).decode("ascii", errors="ignore").strip()


if __name__ == "__main__":
    pose = pixel_a_base_kuka(
        u=1012, v=1331, angulo_img_deg=45.0, z_pieza_base=100.0
    )
    trama = formatear_trama_eki(pose)
    print("Pose en BASE:", pose)
    print("Enviando:", repr(trama))
    resp = enviar_a_kuka(trama)
    print("Respuesta del robot:", resp)