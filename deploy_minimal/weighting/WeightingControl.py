import socket
import struct
import threading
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
    return x * np.pi / 180.0


import argparse
import importlib
import os
import sys

import numpy as np
import torch
import json
if __package__:
    from .powder_agents import WeighingAgent, load_latent_file, build_observation
else:
    from powder_agents import WeighingAgent, load_latent_file, build_observation


def read_High():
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

def Action_Trans(speed_mode, angle_fraction):
    # Hybrid action -> metres, speed factor, signed pitch radians, roll radians.
    if speed_mode not in (0, 1) or not math.isfinite(angle_fraction) or not 0 <= angle_fraction <= 1:
        raise ValueError("Action must be [mode=0/1, angle_fraction in [0,1]]")
    angle = 15.0 * angle_fraction if speed_mode == 0 else 10.0 * angle_fraction
    return 0.008, (0.1 if speed_mode == 0 else 0.15), -rad(angle), rad(5.0)

class Weighting:
    def __init__(self, client_socket, LatentFile=None):
        self.client_socket = client_socket
        self.latent=None
        self.LatentFile=(Path(__file__).resolve().parent.parent / "prediction" / "FeelingResult.json"
                         if LatentFile is None else LatentFile)

    def load_latent(self, filename):
        self.latent=load_latent_file(filename)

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
        # 客户端须固定Incline/回正/Roll速度为0.15；Successful表示全部动作及稳定结束。
        send_message(self.client_socket, "WeightingShake "+str(shake_amplitude)+" "+str(shake_V)+" "+str(shake_incline)+" "+str(roll_amplitude))
        rev = recv_message(self.client_socket)
        if (rev != "Successful"):
            raise Exception("WeightingShake Error")

    def Run(self,target):
        # 保留原接口：target 是希望投放到接料秤的质量，单位 g。
        policy = WeighingAgent(
            checkpoint=Path(__file__).resolve().parent / "models" / "weighing_actor.pt",
            device="cpu",
        ).act
        self.load_latent(self.LatentFile)
        self.Initial_Pos()
        self.Clean()
        Lowbefore=read_Low()
        self.Get_Powder()
        Lowafter=read_Low()
        On_Spoon=Lowbefore-Lowafter
        if not math.isfinite(On_Spoon) or not math.isfinite(target) or not 0 < target < On_Spoon:
            raise ValueError("目标投放质量必须大于0且小于实际装填质量（单位g）")
        print(f"On Spoon:{On_Spoon}")
        print(f"TargetRatio:{target/On_Spoon}")
        Target_Remind=1-(target/On_Spoon)
        if not 0.1 - 1e-7 <= Target_Remind <= 0.6 + 1e-7:
            raise ValueError("目标剩余质量必须为本次装填质量的10%-60%（即投放40%-90%）")
        print(f"Target On_Spoon Ratio:{Target_Remind}")
        self.Initial_Pos()
        HighInitial = read_High()
        Current=HighInitial
        self.Weighting()
        if not math.isfinite(HighInitial):
            raise ValueError("接料秤读数必须为有限数值")
        Action = None
        Now_Drop = 0.0
        for action_index in range(1, 11):
            observation = build_observation(
                current_mass_ratio=1 - (Current - HighInitial) / On_Spoon,
                target_mass_ratio=Target_Remind,
                last_mass_change_ratio=Now_Drop / On_Spoon,
                last_action=Action, latent=self.latent,
                requested_action_index=action_index,
            )
            Action = policy(observation, deterministic=True)
            print(f"Action {action_index}/10:{Action.tolist()}")
            self.WeightingShake(*Action_Trans(*Action))
            Now_Drop = read_High() - Current
            Current = Now_Drop + Current
            if not math.isfinite(Current):
                raise ValueError("接料秤读数必须为有限数值")
            print(f"Now_Drop:{Now_Drop}")  # 新掉落的粉末
            print(f"Current Powder:{Current - HighInitial}")  # 秤上的粉末重量
            print(f"Current On_Spoon ratio:{1 - (Current - HighInitial) / On_Spoon}")  # 勺子上粉末比例
            # 完整动作稳定后判断；成功优先，其次过冲，最多执行10次。
            signed_error = (target - (Current - HighInitial)) / On_Spoon
            if abs(signed_error) < 0.02 or signed_error < 0:
                break

        error_ratio=abs((Current-HighInitial-target)/On_Spoon)
        status = ("Weighting Successful" if error_ratio < 0.02 else
                  "Weighting Overshoot" if Current - HighInitial > target else
                  "Weighting Action Limit (10)")
        print(status)
        print(f"Powder mass:{Current-HighInitial}")
        print(f"Target{target}")
        print(f"error_ratio_M0:{error_ratio}")
        self.Initial_Pos()



def handle_client(client_socket, client_address):
    print(f"[已连接] {client_address}")
    controller = Weighting(client_socket)
    try:
        target=float(input("目标投放重量(g，例如20mg输入0.020): "))
        controller.Run(target)

    except ConnectionResetError:
        print(f"[异常断开] {client_address}")

    except Exception as e:
        print(f"[错误] {client_address}: {e}")

    finally:
        client_socket.close()
        print(f"[连接关闭] {client_address}")

