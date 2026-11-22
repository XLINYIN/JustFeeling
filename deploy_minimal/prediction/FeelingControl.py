import struct
import math
from pathlib import Path


MAX_MESSAGE_SIZE = 10 * 1024 * 1024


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


def rad(x):
    return math.radians(x)


import os
import json

def read_High():
    # Offline file inference/tests must not require a serial device or driver.
    if __package__:
        from .series import read_High as read
    else:
        from series import read_High as read
    return read()


def read_Low():
    if __package__:
        from .series import read_Low as read
    else:
        from series import read_Low as read
    return read()


def MM2M(x):
    return x / 1000



import numpy as np
import torch
if __package__:
    from .powder_agents import PerceptionAgent
else:
    from powder_agents import PerceptionAgent

ROOT = Path(__file__).resolve().parent
RESULT_PATH = ROOT / "FeelingResult.json"
perception = PerceptionAgent(checkpoint=ROOT / "models" / "perception.pt",device="cpu")


class Feeling:
    def __init__(
        self,
        client_socket,
    ):
        self.client_socket = client_socket
        self.feeling = []

    def load_sample(self, filename):
        with open(filename, "r", encoding="utf-8") as f:
            data = json.load(f)
            for i in data:
                self.feeling.append(i)

    def Incline(self, theta_r, V):
        send_message(self.client_socket, "Incline " + "World " + str(-1 * rad(theta_r)) + " " + str(V))  # In world mode, Client let the spoon rotate to downside when get negative rad value
        rev = recv_message(self.client_socket)
        if (rev != "Successful"):
            raise Exception("World Incline Error")

    def Roll(self, theta_r, V):
        send_message(self.client_socket, "Incline " + "Self " + str(rad(theta_r)) + " " + str(V))
        rev = recv_message(self.client_socket)
        if (rev != "Successful"):
            raise Exception("Self Incline Error")

    def Shake(self, amplitude, V):
        send_message(self.client_socket, "Shake " + "Y " + str(MM2M(amplitude)) + " " + str(V))
        rev = recv_message(self.client_socket)
        if (rev != "Successful"):
            raise Exception("Shake Error")

    def Initial_Pos(self):
        send_message(self.client_socket, "MIPos")
        rev = recv_message(self.client_socket)
        if (rev != "Successful"):
            raise Exception("MIPos Error")

    def Get_Powder(self):
        send_message(self.client_socket, "Get")
        rev = recv_message(self.client_socket)
        if (rev != "Successful"):
            raise Exception("Get Error")

    def Weighting(self):
        send_message(self.client_socket, "Weighting")
        rev = recv_message(self.client_socket)
        if (rev != "Successful"):
            raise Exception("Weighting Error")

    def Clean(self):
        send_message(self.client_socket, "Clean")
        rev = recv_message(self.client_socket)
        if (rev != "Successful"):
            raise Exception("Clean Error")
    def WeightingShake(self,shake_amplitude, shake_V,shake_incline,roll_amplitude):
        send_message(self.client_socket, "WeightingShake "+str(MM2M(shake_amplitude))+" "+str(shake_V)+" "+str(-1*rad(shake_incline))+" "+str(rad(roll_amplitude)))
        rev = recv_message(self.client_socket)
        if (rev != "Successful"):
            raise Exception("WeightingShake Error")

    def test(self, distance,arc,v):
        self.Initial_Pos()
        self.Clean()
        Bottle_Before = read_Low()
        self.Get_Powder()
        Bottle_After = read_Low()
        On_Spoon = Bottle_Before - Bottle_After
        print(f"On Spoon:{On_Spoon}")
        if not math.isfinite(float(On_Spoon)) or float(On_Spoon) <= 0.0:
            raise RuntimeError("invalid powder mass on spoon")
        self.Initial_Pos()
        self.Weighting()
        Weight_Before = read_High()
        self.WeightingShake(distance,v,arc,0)
        self.Weighting()
        Weight_After = read_High()
        Down = Weight_After - Weight_Before
        print(f"Down:{Down}")
        Remind = 1 - (Down / On_Spoon)
        Remind = float(Remind)
        Remind=max(Remind, 0.0)
        return min(Remind, 1.0)

    def run(self):
        self.history = []
        # Same five probes as the frozen encoder: new refill before each probe.
        for v, angle in ((0.1, 0), (0.1, 5), (0.1, 10), (0.15, 5), (0.15, 10)):
            self.history.append([angle/30, 6/14, (v-0.1)/0.15, self.test(8, angle, v)])
        result = perception.predict(self.history)
        result["history"] = self.history
        print("潜变量：", result["latent"])
        print(f"预测 AoR：{result['predicted_aor']:.3f}°")
        print(f"粉末动摩擦：{result['powder_dynamic_friction']:.4f}，勺面动摩擦：{result['spoon_dynamic_friction']:.4f}")
        with open(RESULT_PATH, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=4, allow_nan=False)


def handle_client(client_socket, client_address):
    print(f"[已连接] {client_address}")
    controller = Feeling(client_socket)
    try:
        controller.run()

    except ConnectionResetError:
        print(f"[异常断开] {client_address}")

    except Exception as e:
        print(f"[错误] {client_address}: {e}")

    finally:
        client_socket.close()
        print(f"[连接关闭] {client_address}")

