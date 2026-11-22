#Basic RS232 to USB communication
import serial
import time
BAUD = 9600

def read_single_weight_High():
    """读取一条当前读数"""
    ser = serial.Serial("/dev/ttyUSB0", BAUD, timeout=0.5)
    ser.reset_input_buffer()

    deadline = time.time() + 2
    while time.time() < deadline:
        if ser.in_waiting:
            line = ser.readline()
            clean = bytes(b for b in line if 32 <= b < 127 or b in (10, 13))
            text = clean.decode().strip()
            if text:
                print(text)
                text=text[:-2]
                tag= 1 if text[2]=='+' else -1
                text=text[3:]
                try:
                    val = float(text)
                    val*=tag
                    #print(f"当前读数: {val:.4f}")
                    ser.close()
                    return val
                except ValueError:
                    print(f"收到: {text}")
    ser.close()
    raise Exception("Weighting Error")
    
    
def read_single_weight_Low():
    """读取一条当前读数"""
    ser = serial.Serial("/dev/ttyUSB1", BAUD, timeout=0.5)
    ser.reset_input_buffer()

    deadline = time.time() + 2
    while time.time() < deadline:
        if ser.in_waiting:
            line = ser.readline()
            clean = bytes(b for b in line if 32 <= b < 127 or b in (10, 13))
            text = clean.decode().strip()
            if text:
                print(text)
                try:
                    val = float(text)
                    #print(f"当前读数: {val:.4f}")
                    ser.close()
                    return val
                except ValueError:
                    print(f"收到: {text}")
    ser.close()
    raise Exception("Weighting Error")

def read_High():
    total=0.0
    V=[]
    for i in range(0,20):
    	V.append(read_single_weight_High())
    while(1):
        #print(V[len(V)-1])
        Current=V[len(V)-20:len(V)]
        #print(Current)
        if(max(Current)-min(Current)<=0.001):
            total=sum(Current)
            return total/20
        else:
            V.append(read_single_weight_High())

def read_Low():
    sum=0.0
    cnt=0
    front=read_single_weight_Low()
    while(cnt<10):
        now=read_single_weight_Low()
        if(abs(now-front)<=0.001):
            cnt+=1
            sum+=now
        else:
            cnt=0
            sum=0.0
        front=now
    return sum/cnt 
