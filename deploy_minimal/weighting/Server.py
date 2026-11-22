import socket
import struct
import threading
if __package__:
    from .WeightingControl import handle_client
else:
    from WeightingControl import handle_client
HOST = "0.0.0.0"
PORT = 8000
MAX_MESSAGE_SIZE = 10 * 1024 * 1024  # 最大允许10MB，防止异常长度
# Both clients would share the same robot, scales and output files. Never run
# two collectors concurrently; this does not change the existing wire protocol.
COLLECTION_LOCK = threading.Lock()


def handle_one_client(client_socket, client_address):
    if not COLLECTION_LOCK.acquire(blocking=False):
        print(f"[采集忙碌，拒绝并行连接] {client_address}")
        client_socket.close()
        return
    try:
        handle_client(client_socket, client_address)
    finally:
        COLLECTION_LOCK.release()

def recv_exact(sock, n):
    """
    精确接收 n 个字节。
    如果连接断开，返回 None。
    """
    data = b""

    while len(data) < n:
        packet = sock.recv(n - len(data))

        if not packet:
            return None

        data += packet

    return data


def send_message(sock, message):
    """
    发送一条完整消息：
    4字节长度头 + UTF-8编码后的正文
    """
    body = message.encode("utf-8")
    header = struct.pack("!I", len(body))  # !I 表示网络字节序的4字节无符号整数

    sock.sendall(header + body)


def recv_message(sock):
    """
    接收一条完整消息。
    返回字符串；如果连接断开，返回 None。
    """
    header = recv_exact(sock, 4)

    if header is None:
        return None

    message_length = struct.unpack("!I", header)[0]

    if message_length > MAX_MESSAGE_SIZE:
        raise ValueError(f"消息过大：{message_length} bytes")

    body = recv_exact(sock, message_length)

    if body is None:
        return None

    return body.decode("utf-8")


def start_server():
    server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)

    server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)

    server_socket.bind((HOST, PORT))
    server_socket.listen(5)

    print(f"[A端启动] 监听 {HOST}:{PORT}")

    try:
        while True:
            client_socket, client_address = server_socket.accept()
            print(client_address)
            thread = threading.Thread(
                target=handle_one_client,
                args=(client_socket, client_address),
                daemon=True
            )

            thread.start()

    except KeyboardInterrupt:
        print("\n[A端关闭]")

    finally:
        server_socket.close()


if __name__ == "__main__":
    start_server()
