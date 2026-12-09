import socket

HOST = "127.0.0.1"
PORT = 54601

with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
  server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
  server.bind((HOST, PORT))
  server.listen(1)
  print(f"🤖 Simulador KUKA EKI escuchando en {HOST}:{PORT} ...")

  while True:
    conn, addr = server.accept()
    with conn:
      print(f"\n🔌 Conexión recibida desde {addr}")
      data = conn.recv(1024)
      if not data:
        continue

      # Validar que venga con el terminador EOS="13,10" (\r\n)
      if not data.endswith(b"\r\n"):
        print("⚠️ Error: falta terminador CR+LF (\\r\\n)")
        conn.sendall(b"ERR_EOS\r\n")
        continue

      trama = data.decode("ascii").strip()
      partes = trama.split(",")

      if len(partes) == 6:
        x, y, z, a, b, c = partes
        print(
            f"📥 Pose E6POS recibida -> X={x} | Y={y} | Z={z} | A={a} | B={b} |"
            f" C={c}"
        )
        conn.sendall(b"ACK_OK\r\n")
      else:
        print(f"⚠️ Trama inesperada: {trama}")
        conn.sendall(b"ERR_FORMAT\r\n")